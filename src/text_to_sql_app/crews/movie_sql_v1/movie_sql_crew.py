from __future__ import annotations

from datetime import datetime
from decimal import Decimal
import json
import re
from typing import Any, Dict, List, Literal, Optional, TypedDict

from text_to_sql_app.db import TABLE_DESCRIPTIONS, TABLES, create_connection, load_entity_catalog
from text_to_sql_app.llm_client import LLMError, get_llm_client
from text_to_sql_app.llm_schema import (
    MovieAnswerResponse,
    MovieIntentResponse,
    MovieSQLResponse,
    movie_answer_response_schema_text,
    movie_intent_response_schema_text,
    movie_sql_response_schema_text,
)
from text_to_sql_app.intent_loader import render_intents_context
from text_to_sql_app.logging_config import get_logger
from text_to_sql_app.prompt_loader import render_prompt
from text_to_sql_app.schema_semantics import (
    all_aliases,
    alternation_for,
    has_semantic_terms,
)
from text_to_sql_app.skill_loader import render_skills_context, retrieve_skills_for_question


logger = get_logger(__name__)


def _preview(value: str, limit: int = 180) -> str:
    compact = " ".join(value.split())
    if len(compact) <= limit:
        return compact
    return f"{compact[:limit]}..."


class WorkflowState(TypedDict, total=False):
    action: Literal["query", "feedback"]
    question: str
    intent: str
    intent_source: str
    sql: str
    sql_source: str
    params: List[Any]
    columns: List[str]
    rows: List[Dict[str, Any]]
    answer: str
    answer_highlights: List[str]
    is_answer_sufficient: bool
    clarification_question: str
    follow_up_suggestions: List[str]
    answer_source: str
    error: str
    preferred_limit: int
    query_history: List[Dict[str, Any]]
    feedback_history: List[Dict[str, Any]]
    feedback_score: int
    feedback_text: str
    feedback_target_question: str
    feedback_target_sql: str
    skills_context: str


class RatingRange(TypedDict):
    min_rating: Optional[float]
    max_rating: Optional[float]
    min_operator: str
    max_operator: str


class NumericFilter(TypedDict):
    value: Optional[float]
    operator: str


class YearFilter(TypedDict):
    start_year: Optional[int]
    end_year: Optional[int]
    exact_year: Optional[int]
    operator: str


def route_action(state: WorkflowState) -> WorkflowState:
    action = state.get("action", "query")
    if action not in {"query", "feedback"}:
        action = "query"
    logger.info("crew node=route_action action=%s", action)
    return {"action": action}


def select_action_path(state: WorkflowState) -> str:
    return "ingest_feedback" if state.get("action") == "feedback" else "validate_input"


def validate_input(state: WorkflowState) -> WorkflowState:
    question = state.get("question", "").strip()
    if not question:
        logger.warning("crew node=validate_input status=failed reason=blank_question")
        return {"question": question, "error": "Please enter a question about movies."}
    if len(question) < 3:
        logger.warning("crew node=validate_input status=failed reason=too_short question=%s", _preview(question))
        return {
            "question": question,
            "error": "Your question is too short. Try a full sentence like 'Show top rated movies'.",
        }
    logger.info("crew node=validate_input status=passed question=%s", _preview(question))
    return {"question": question}


def should_continue_after_validation(state: WorkflowState) -> str:
    return "craft_answer" if state.get("error") else "validate_domain"


def should_continue_after_domain_validation(state: WorkflowState) -> str:
    return "craft_answer" if state.get("error") else "ingest_feedback"


def validate_domain(state: WorkflowState) -> WorkflowState:
    question = state["question"]
    lower_q = question.lower()
    catalog = _catalog()

    strong_domain_terms = [
        "movie",
        "movies",
        "actor",
        "actors",
        "cast",
        "director",
        "directed",
        "studio",
        "studios",
        "genre",
        "film",
        "films",
        "starring",
        "acted",
        "language",
        "country",
        "budget",
        "duration",
        "runtime",
        "reviews",
        "review",
        "content rating",
        "certificate",
        "facebook likes",
        "fb likes",
    ]
    weak_metric_terms = all_aliases()
    known_entities = (
        catalog["directors"]
        + catalog["actors"]
        + catalog["movies"]
        + catalog["studios"]
        + catalog["genres"]
        + catalog["countries"]
    )

    has_known_entity = any(_contains_known_entity(lower_q, entity) for entity in known_entities)
    has_strong_domain_term = any(term in lower_q for term in strong_domain_terms)
    has_weak_metric_term = any(term in lower_q for term in weak_metric_terms)
    has_personal_reference = bool(re.search(r"\b(i|me|my|you|your)\b", lower_q))
    has_movie_data_shape = bool(re.search(r"\b(19|20)\d{2}\b", lower_q)) or bool(
        re.search(r"\b\d+(?:\.\d+)?\b", lower_q)
    )
    has_successful_movie_context = any(
        item.get("sql") and not item.get("error") for item in state.get("query_history", [])
    )

    if _has_follow_up_reference(question) and has_successful_movie_context:
        logger.info(
            "crew node=validate_domain status=accepted reason=followup_with_movie_context question=%s",
            _preview(question),
        )
        return {}

    if (
        re.search(r"\b(?:my|your)\s+(?:name|birth\s+year|birthday|age)\b", lower_q)
        and not has_strong_domain_term
    ):
        logger.warning(
            "crew node=validate_domain status=rejected reason=ambiguous_personal_profile_request question=%s",
            _preview(question),
        )
        return {
            "error": (
                "I can only generate SQL for the movie database. Try asking about movies, "
                "actors, studios, genres, ratings, release years, or box office."
            )
        }

    if has_personal_reference and not has_strong_domain_term and not has_known_entity:
        logger.warning(
            "crew node=validate_domain status=rejected reason=personal_reference_without_movie_context "
            "question=%s",
            _preview(question),
        )
        return {
            "error": (
                "I can only generate SQL for the movie database. Try asking about movies, "
                "actors, studios, genres, ratings, release years, or box office."
            )
        }

    is_movie_domain = has_known_entity or has_strong_domain_term or (
        has_weak_metric_term and has_movie_data_shape and not has_personal_reference
    )

    if not is_movie_domain:
        logger.warning(
            "crew node=validate_domain status=rejected known_entity=%s strong_term=%s weak_metric=%s "
            "movie_shape=%s personal_reference=%s question=%s",
            has_known_entity,
            has_strong_domain_term,
            has_weak_metric_term,
            has_movie_data_shape,
            has_personal_reference,
            _preview(question),
        )
        return {
            "error": (
                "I can only generate SQL for the movie database. Try asking about movies, "
                "actors, studios, genres, ratings, release years, or box office."
            )
        }

    logger.info(
        "crew node=validate_domain status=accepted known_entity=%s strong_term=%s weak_metric=%s question=%s",
        has_known_entity,
        has_strong_domain_term,
        has_weak_metric_term,
        _preview(question),
    )
    return {}


def _contains_known_entity(text: str, entity: str) -> bool:
    normalized = entity.lower().strip()
    if len(normalized) < 3:
        return False
    return re.search(rf"(?<!\w){re.escape(normalized)}(?!\w)", text) is not None


def _derive_preferred_limit(feedback_history: List[Dict[str, Any]], baseline: int = 5) -> int:
    preferred = baseline
    recent_feedback = feedback_history[-5:]

    for item in recent_feedback:
        text = str(item.get("text", "")).lower()
        score = item.get("score")

        wants_more = any(token in text for token in ["more", "increase", "too few"])
        wants_less = any(token in text for token in ["fewer", "less", "too many"])

        if wants_more:
            preferred = min(10, preferred + 2)
        if wants_less:
            preferred = max(1, preferred - 2)
        if score is not None and int(score) <= 2 and "top" in text:
            preferred = min(10, preferred + 1)

    return preferred


def ingest_feedback(state: WorkflowState) -> WorkflowState:
    feedback_text = (state.get("feedback_text") or "").strip()
    feedback_score = state.get("feedback_score")
    action = state.get("action", "query")

    existing_feedback = list(state.get("feedback_history", []))

    if action != "feedback":
        preferred_limit = _derive_preferred_limit(existing_feedback, baseline=5)
        logger.info(
            "crew node=ingest_feedback action=query feedback_count=%s preferred_limit=%s",
            len(existing_feedback),
            preferred_limit,
        )
        return {"preferred_limit": preferred_limit}

    if action == "feedback" and not feedback_text and feedback_score is None:
        logger.warning("crew node=ingest_feedback action=feedback status=failed reason=empty_feedback")
        return {"error": "Please provide feedback text or a score before saving."}

    if feedback_text or feedback_score is not None:
        existing_feedback.append(
            {
                "ts": datetime.utcnow().isoformat(timespec="seconds"),
                "score": feedback_score,
                "text": feedback_text,
                "target_question": state.get("feedback_target_question", ""),
                "target_sql": state.get("feedback_target_sql", ""),
            }
        )

    preferred_limit = _derive_preferred_limit(existing_feedback, baseline=5)
    logger.info(
        "crew node=ingest_feedback action=feedback status=saved feedback_count=%s preferred_limit=%s score=%s",
        len(existing_feedback),
        preferred_limit,
        feedback_score,
    )

    return {
        "feedback_history": existing_feedback,
        "preferred_limit": preferred_limit,
    }


def next_after_feedback(state: WorkflowState) -> str:
    if state.get("error"):
        return "craft_answer"
    if state.get("action") == "feedback":
        return "craft_answer"
    return "detect_intent"


def retrieve_skills(state: WorkflowState) -> WorkflowState:
    question = state["question"]
    skills = retrieve_skills_for_question(question, always_include=["movie_identity"])
    skills_context = render_skills_context(skills)
    logger.info("crew node=retrieve_skills skills=%s question=%s", [skill["name"] for skill in skills], _preview(question))
    return {"skills_context": skills_context}


def _extract_limit(question: str, default: int = 5) -> int:
    match = re.search(r"\btop\s+(\d+)\b", question)
    if match:
        return int(match.group(1))
    return default


def _match_entity(question: str, candidates: List[str]) -> Optional[str]:
    lower_q = question.lower()
    for candidate in candidates:
        candidate_lower = candidate.lower()
        if len(candidate_lower) <= 2:
            if re.search(rf"\b{re.escape(candidate_lower)}\b", lower_q):
                return candidate
            continue
        if candidate_lower in lower_q:
            return candidate
    return None


def _catalog() -> Dict[str, List[str]]:
    return load_entity_catalog()


def _has_actor_terms(question: str) -> bool:
    return has_semantic_terms(question, "actor_name")


def _has_box_office_terms(question: str) -> bool:
    return has_semantic_terms(question, "movie_box_office")


def _has_count_terms(question: str) -> bool:
    return bool(re.search(r"\b(count|how many|total(?: number)?|number of)\b", question.lower()))


def _has_follow_up_reference(question: str) -> bool:
    return bool(
        re.search(
            r"\b(those|them|that group|same set|out of those|from those|that actor|those actors|that person|their names?)\b",
            question.lower(),
        )
    )


def _is_actor_name_follow_up(question: str) -> bool:
    lower_q = question.lower()
    asks_for_name = bool(re.search(r"\b(name|names|who)\b", lower_q))
    references_actor = bool(re.search(r"\b(that actor|those actors|actor|actors|that person)\b", lower_q))
    return asks_for_name and references_actor and _has_follow_up_reference(question)


def _clean_text_param(value: Any) -> str:
    return str(value).strip().strip("%").lower()


def _current_movie_filter_clauses(question: str, catalog: Dict[str, List[str]]) -> tuple[List[str], List[Any]]:
    lower_q = question.lower()
    clauses: List[str] = []
    params: List[Any] = []

    genre = next((g for g in catalog["genres"] if re.search(rf"\b{re.escape(g)}\b", lower_q)), None)
    if genre:
        clauses.append("lower(genre) = %s")
        params.append(genre)

    if re.search(r"\b(black and white|black-and-white|b&w)\b", lower_q):
        clauses.append("lower(color_bw) = %s")
        params.append("black and white")
    elif re.search(r"\b(colou?r|colored|coloured)\b", lower_q):
        clauses.append("lower(color_bw) = %s")
        params.append("color")

    country = _match_entity(question, catalog["countries"])
    if country and re.search(r"\b(from|country|usa|united states|korean|south korea)\b", lower_q):
        clauses.append("lower(country) = %s")
        params.append(country.lower())

    language = _extract_language(question)
    if language:
        clauses.append("lower(language) = %s")
        params.append(language)

    content_rating = _extract_content_rating(question)
    if content_rating:
        clauses.append("lower(content_rating) = %s")
        params.append(content_rating.lower())

    return clauses, params


def _previous_movie_filter_clauses(state: WorkflowState) -> tuple[List[str], List[Any]]:
    if not _has_follow_up_reference(state.get("question", "")):
        return [], []

    for item in reversed(state.get("query_history", [])):
        if item.get("error"):
            continue

        sql = str(item.get("sql", ""))
        params = list(item.get("params", []))
        lower_sql = sql.lower()
        if not re.search(r"\bfrom\s+movies\b", lower_sql) or not re.search(r"\bwhere\b", lower_sql):
            continue

        clauses: List[str] = []
        carried_params: List[Any] = []
        param_index = 0

        if re.search(r"(?:lower\(\s*)?(?:movies\.)?genre\s*\)?\s*(?:=|ilike)\s*%s", lower_sql) and param_index < len(params):
            clauses.append("lower(genre) = %s")
            carried_params.append(_clean_text_param(params[param_index]))
            param_index += 1

        for column in ["color_bw", "country", "language", "content_rating"]:
            if (
                re.search(rf"(?:lower\(\s*)?(?:movies\.)?{column}\s*\)?\s*(?:=|ilike)\s*%s", lower_sql)
                and param_index < len(params)
            ):
                clauses.append(f"lower({column}) = %s")
                carried_params.append(_clean_text_param(params[param_index]))
                param_index += 1

        if clauses:
            logger.info(
                "crew node=build_sql followup_context carried_clauses=%s from_question=%s",
                clauses,
                _preview(str(item.get("question", ""))),
            )
            return clauses, carried_params

    return [], []


def _actor_name_query_from_previous_count(state: WorkflowState) -> Optional[WorkflowState]:
    if not _is_actor_name_follow_up(state.get("question", "")):
        return None

    for item in reversed(state.get("query_history", [])):
        if item.get("error"):
            continue

        sql = str(item.get("sql", "")).strip()
        lower_sql = sql.lower()
        if "count" not in lower_sql or "actors" not in lower_sql:
            continue

        from_match = re.search(r"\bfrom\b\s+.+", sql, flags=re.IGNORECASE | re.DOTALL)
        if not from_match:
            continue

        from_clause = from_match.group(0).strip()
        from_clause = re.split(r"\border\s+by\b|\blimit\b", from_clause, maxsplit=1, flags=re.IGNORECASE)[0].strip()
        if "actors" not in from_clause.lower():
            continue

        logger.info(
            "crew node=build_sql followup_context actor_name_from_previous_count from_question=%s",
            _preview(str(item.get("question", ""))),
        )
        return {
            "sql": (
                "SELECT DISTINCT actors.name AS actor, actors.birth_year\n"
                f"{from_clause}\n"
                "ORDER BY actors.name ASC"
            ),
            "params": list(item.get("params", [])),
            "intent": "actors_by_birth_year",
        }

    return None


def _dedupe_clauses(clauses: List[str], params: List[Any]) -> tuple[List[str], List[Any]]:
    seen = set()
    deduped_clauses: List[str] = []
    deduped_params: List[Any] = []
    for clause, param in zip(clauses, params):
        key = clause.lower()
        if key in seen:
            continue
        seen.add(key)
        deduped_clauses.append(clause)
        deduped_params.append(param)
    return deduped_clauses, deduped_params


def _extract_rating_range(question: str) -> RatingRange:
    lower_q = question.lower()
    min_rating: Optional[float] = None
    max_rating: Optional[float] = None
    min_operator = ">"
    max_operator = "<="
    empty_range: RatingRange = {
        "min_rating": None,
        "max_rating": None,
        "min_operator": min_operator,
        "max_operator": max_operator,
    }

    if not has_semantic_terms(question, "movie_rating"):
        return empty_range

    between_match = re.search(
        r"(?:between|from)\s+(\d(?:\.\d)?)\s+(?:and|to|-)\s+(\d(?:\.\d)?)",
        lower_q,
    )
    if between_match:
        return {
            "min_rating": float(between_match.group(1)),
            "max_rating": float(between_match.group(2)),
            "min_operator": ">=",
            "max_operator": "<=",
        }

    min_patterns = [
        r"(?:above|greater than|over)\s+(\d(?:\.\d)?)",
        r"(?:at least|min(?:imum)?)\s+(\d(?:\.\d)?)",
    ]
    max_patterns = [
        r"(?:not more than|up to|at most|max(?:imum)?|below|less than|under)\s+(\d(?:\.\d)?)",
    ]

    for pattern in min_patterns:
        match = re.search(pattern, lower_q)
        if match:
            min_rating = float(match.group(1))
            break

    for pattern in max_patterns:
        match = re.search(pattern, lower_q)
        if match:
            max_rating = float(match.group(1))
            break

    if any(phrase in lower_q for phrase in ["at least", "minimum", "min "]):
        min_operator = ">="
    if any(phrase in lower_q for phrase in ["below", "less than", "under"]):
        max_operator = "<"

    return {
        "min_rating": min_rating,
        "max_rating": max_rating,
        "min_operator": min_operator,
        "max_operator": max_operator,
    }


def _extract_year_filter(question: str) -> YearFilter:
    lower_q = question.lower()

    between_match = re.search(
        r"(?:between|from)\s+((?:19|20)\d{2})\s+(?:and|to|-)\s+((?:19|20)\d{2})",
        lower_q,
    )
    if between_match:
        return {
            "start_year": int(between_match.group(1)),
            "end_year": int(between_match.group(2)),
            "exact_year": None,
            "operator": "between",
        }

    exact_match = re.search(r"(?:released in|from year|in)\s+((?:19|20)\d{2})", lower_q)
    if exact_match:
        return {
            "start_year": None,
            "end_year": None,
            "exact_year": int(exact_match.group(1)),
            "operator": "=",
        }

    year_match = re.search(r"\b(19|20)\d{2}\b", lower_q)
    if year_match and "before" in lower_q:
        return {
            "start_year": None,
            "end_year": None,
            "exact_year": int(year_match.group(0)),
            "operator": "<",
        }
    if year_match and "after" in lower_q:
        return {
            "start_year": None,
            "end_year": None,
            "exact_year": int(year_match.group(0)),
            "operator": ">",
        }

    return {"start_year": None, "end_year": None, "exact_year": None, "operator": "="}


def _extract_box_office_filter(question: str) -> NumericFilter:
    lower_q = question.lower()
    if not _has_box_office_terms(question):
        return {"value": None, "operator": ">"}

    metric = alternation_for("movie_box_office")
    unit = r"(?:\s*(billion|billions|bn|b|million|millions|m\s*usd|m))?"
    patterns = [
        (rf"{metric}\s+(?:is\s+)?(?:more than|above|greater than|over)\s+(\d+(?:\.\d+)?){unit}\b", ">"),
        (rf"{metric}\s+(?:is\s+)?(?:at least|minimum|min)\s+(\d+(?:\.\d+)?){unit}\b", ">="),
        (rf"{metric}\s+(?:is\s+)?(?:less than|below|under)\s+(\d+(?:\.\d+)?){unit}\b", "<"),
        (rf"{metric}\s+(?:is\s+)?(?:not more than|up to|at most|maximum|max)\s+(\d+(?:\.\d+)?){unit}\b", "<="),
        (rf"{metric}\s+(\d+(?:\.\d+)?){unit}\b", ">="),
    ]

    for pattern, operator in patterns:
        match = re.search(pattern, lower_q)
        if match:
            value = float(match.group(1))
            unit_value = (match.group(2) or "").replace(" ", "")
            if unit_value in {"billion", "billions", "bn", "b"}:
                value *= 1000
            return {"value": value, "operator": operator}

    return {"value": None, "operator": ">"}


def _extract_unit_number(question: str, metric_pattern: str) -> Optional[float]:
    unit = r"(?:\s*(billion|billions|bn|b|million|millions|m\s*usd|m|usd|dollars))?"
    lower_q = question.lower()
    match = re.search(rf"{metric_pattern}.*?(\d+(?:\.\d+)?){unit}\b", lower_q)
    if not match:
        match = re.search(rf"(\d+(?:\.\d+)?){unit}\s+{metric_pattern}", lower_q)
    if not match:
        return None
    value = float(match.group(1))
    unit_value = (match.group(2) or "").replace(" ", "")
    if unit_value in {"billion", "billions", "bn", "b"}:
        value *= 1_000_000_000
    elif unit_value in {"million", "millions", "musd", "m"}:
        value *= 1_000_000
    return value


def _extract_threshold_filter(question: str, metric_pattern: str) -> NumericFilter:
    lower_q = question.lower()
    value = _extract_unit_number(question, metric_pattern)
    if value is None:
        return {"value": None, "operator": ">"}
    if any(phrase in lower_q for phrase in ["less than", "below", "under", "shorter than"]):
        return {"value": value, "operator": "<"}
    if any(phrase in lower_q for phrase in ["at most", "up to", "maximum", "max"]):
        return {"value": value, "operator": "<="}
    if any(phrase in lower_q for phrase in ["at least", "minimum", "min"]):
        return {"value": value, "operator": ">="}
    return {"value": value, "operator": ">"}


def _extract_language(question: str) -> Optional[str]:
    lower_q = question.lower()
    for language in ["english", "french", "spanish", "hindi", "korean", "mandarin", "german", "italian", "japanese"]:
        if re.search(rf"\b{language}\b", lower_q):
            return language
    return None


def _extract_content_rating(question: str) -> Optional[str]:
    lower_q = question.lower()
    if re.search(r"\bpg[- ]?13\b", lower_q):
        return "PG-13"
    if re.search(r"\bpg\b", lower_q):
        return "PG"
    if re.search(r"\br[- ]?rated\b|\br\b", lower_q):
        return "R"
    if "not rated" in lower_q:
        return "Not Rated"
    if "unrated" in lower_q:
        return "Unrated"
    if "approved" in lower_q:
        return "Approved"
    return None


def _detect_intent_rule_based(question: str) -> str:
    lower_q = question.lower()
    catalog = _catalog()

    has_count_terms = _has_count_terms(question)

    if has_count_terms and "actor" in lower_q:
        intent = "count_actors"
    elif has_count_terms and "studio" in lower_q:
        intent = "count_studios"
    elif (
        has_count_terms
        and "movie" in lower_q
    ):
        intent = "count_movies"
    elif (
        _has_actor_terms(question)
        and any(token in lower_q for token in ["born", "birth"])
        and "movie" in lower_q
        and _has_box_office_terms(question)
    ):
        intent = "actors_by_birth_year_and_movie_filters"
    elif _has_actor_terms(question) and any(token in lower_q for token in ["born", "birth"]):
        intent = "actors_by_birth_year"
    elif "studio" in lower_q and not "movie" in lower_q:
        intent = "list_studios"
    elif any(phrase in lower_q for phrase in ["top rated", "highest rated", "best movies"]) or (
        "top" in lower_q and "rating" in lower_q
    ):
        intent = "top_rated"
    elif "actor" in lower_q and "studio" in lower_q and "movie" in lower_q:
        intent = "movies_actors_and_studios"
    elif (
        ("rating" in lower_q or _has_box_office_terms(question))
        and "movie" in lower_q
        and _has_actor_terms(question)
    ):
        intent = "movies_and_actors_by_rating"
    elif _has_box_office_terms(question) and "movie" in lower_q:
        intent = "movies_by_box_office"
    elif "rating" in lower_q and "movie" in lower_q:
        intent = "movies_by_rating"
    elif any(term in lower_q for term in ["budget", "expensive", "cost", "costliest"]):
        intent = "movies_by_budget"
    elif any(term in lower_q for term in ["duration", "runtime", "longest", "shortest"]):
        intent = "movies_by_duration"
    elif "review" in lower_q:
        intent = "movies_by_reviews"
    elif _extract_content_rating(question):
        intent = "movies_by_content_rating"
    elif _extract_language(question):
        intent = "movies_by_language"
    elif re.search(r"\b(black and white|black-and-white|b&w|colou?r|colored|coloured)\b", lower_q):
        intent = "movies_by_color"
    elif "country" in lower_q or any(country.lower() in lower_q for country in catalog["countries"]):
        intent = "movies_by_country"
    elif (
        any(phrase in lower_q for phrase in ["starring", "actor", "acted in"])
        and any(phrase in lower_q for phrase in ["director", "directed by"])
    ):
        intent = "movies_by_actor_and_director"
    elif any(phrase in lower_q for phrase in ["cast of", "cast in", "actors in", "who is in", "who acted in", "movie cast"]):
        intent = "cast_for_movie"
    elif "studio" in lower_q or any(studio.lower() in lower_q for studio in catalog["studios"]):
        intent = "movies_by_studio"
    elif (
        "movie" in lower_q
        and any(token in lower_q for token in ["after", "before", "released in", "between", "from"])
        and re.search(r"\b(19|20)\d{2}\b", lower_q)
    ):
        intent = "movies_by_year"
    elif "genre" in lower_q or any(genre in lower_q for genre in catalog["genres"]):
        intent = "movies_by_genre"
    elif "director" in lower_q or "directed by" in lower_q:
        intent = "movies_by_director"
    elif _has_actor_terms(question) or re.search(r"\b(?:act|acts|acted)\s+in\b", lower_q):
        intent = "movies_by_actor"
    else:
        intent = "search_title"

    return intent


def _build_llm_intent_prompt(state: WorkflowState, rule_hint: str) -> tuple[str, str]:
    question = state["question"].strip()
    system_prompt = render_prompt(
        "intent",
        "system",
        intent_schema=movie_intent_response_schema_text(),
        intents_context=render_intents_context(),
    )
    user_prompt = render_prompt(
        "intent",
        "user",
        question=question,
        rule_hint=rule_hint,
        query_history_json=_recent_query_history_json(state),
        schema_context=_schema_prompt(),
    )
    return system_prompt, user_prompt


def _coerce_llm_intent_payload(payload: Dict[str, Any]) -> MovieIntentResponse:
    try:
        return MovieIntentResponse.model_validate(payload)
    except Exception as exc:
        logger.error("crew node=detect_intent intent_source=llm status=failed reason=pydantic_validation error=%s", exc)
        raise LLMError(f"LLM intent response did not match the required JSON schema: {exc}") from exc


def detect_intent(state: WorkflowState) -> WorkflowState:
    question = state["question"].strip()
    rule_hint = _detect_intent_rule_based(question)

    try:
        client = get_llm_client()
        logger.info(
            "crew task=intent_classification strategy=llm provider=%s model=%s rule_hint=%s",
            getattr(client, "provider", "unknown"),
            getattr(client, "model", "unknown"),
            rule_hint,
        )
        system_prompt, user_prompt = _build_llm_intent_prompt(state, rule_hint)
        response = _coerce_llm_intent_payload(client.complete_json(system_prompt=system_prompt, user_prompt=user_prompt))
        logger.info(
            "crew task=intent_classification intent_source=llm intent=%s confidence=%s question=%s",
            response.intent,
            response.confidence,
            _preview(question),
        )
        return {"intent": response.intent, "intent_source": "llm"}
    except Exception as exc:
        logger.warning(
            "crew node=detect_intent strategy=rule_fallback reason=%s intent=%s question=%s",
            exc,
            rule_hint,
            _preview(question),
        )
        return {"intent": rule_hint, "intent_source": "rule_fallback"}


def _schema_prompt() -> str:
    table_descriptions = "\n".join(f"- {table}: {TABLE_DESCRIPTIONS[table]}" for table in TABLES)
    return f"""
Available PostgreSQL tables:
{table_descriptions}

Columns:
- movies(id, title, release_date, release_year, color_bw, genre, language, country, content_rating, rating, director, box_office_million_usd, budget_usd, duration_min, total_reviews, lead_actor_fb_likes, cast_fb_likes, director_fb_likes, movie_fb_likes)
- actors(id, name, birth_year, fb_likes)
- movie_cast(movie_id, actor_id, role)
- studios(id, name, hq_country)
- movie_studios(movie_id, studio_id, production_role)

Relationships:
- movie_cast.movie_id -> movies.id
- movie_cast.actor_id -> actors.id
- movie_studios.movie_id -> movies.id
- movie_studios.studio_id -> studios.id

""".strip()


def _build_llm_sql_prompt(state: WorkflowState) -> tuple[str, str]:
    question = state["question"]
    system_prompt = render_prompt("sql", "system", sql_schema=movie_sql_response_schema_text())
    user_prompt = render_prompt(
        "sql",
        "user",
        question=question,
        intent=state["intent"],
        preferred_limit=state.get("preferred_limit", 5),
        query_history_json=_recent_query_history_json(state),
        schema_context=_schema_prompt(),
        skills_context=state.get("skills_context", ""),
    )
    return system_prompt, user_prompt


def _normalize_llm_sql(sql: str, params: List[Any], question: str) -> tuple[str, List[Any]]:
    sql, params = _normalize_llm_genre_filter(sql, params)

    box_office_filter = _extract_box_office_filter(question)
    if box_office_filter["value"] is None:
        return sql, params

    lower_q = question.lower()
    user_requested_exact = any(phrase in lower_q for phrase in ["exactly", "equal to", "equals", "equaling"])
    if user_requested_exact:
        return sql, params

    replacement = f"box_office_million_usd {box_office_filter['operator']} %s"
    normalized_sql, replacements = re.subn(
        r"box_office_million_usd\s*=\s*%s",
        replacement,
        sql,
        count=1,
        flags=re.IGNORECASE,
    )
    if replacements:
        logger.warning(
            "crew node=build_sql sql_source=llm normalized_box_office_operator from== to=%s question=%s",
            box_office_filter["operator"],
            _preview(question),
        )
    return normalized_sql, params


def _normalize_llm_genre_filter(sql: str, params: List[Any]) -> tuple[str, List[Any]]:
    if not params or "genre" not in sql.lower():
        return sql, params

    normalized_sql, replacements = re.subn(
        r"\b((?:movies\.)?genre)\s*=\s*%s",
        r"lower(\1) = %s",
        sql,
        flags=re.IGNORECASE,
    )
    if not replacements:
        return sql, params

    normalized_params = [param.lower() if isinstance(param, str) else param for param in params]
    logger.warning(
        "crew node=build_sql sql_source=llm normalized_genre_filter replacements=%s sql=%s",
        replacements,
        _preview(normalized_sql),
    )
    return normalized_sql, normalized_params


def _coerce_llm_sql_payload(payload: Dict[str, Any], question: str) -> WorkflowState:
    try:
        response = MovieSQLResponse.model_validate(payload)
    except Exception as exc:
        logger.error("crew node=build_sql sql_source=llm status=failed reason=pydantic_validation error=%s", exc)
        raise LLMError(f"LLM response did not match the required JSON schema: {exc}") from exc

    sql = response.sql
    if not sql:
        logger.error("crew node=build_sql sql_source=llm status=failed reason=missing_sql payload_keys=%s", sorted(payload.keys()))
        raise LLMError("LLM response did not include SQL.")
    if not sql.lower().startswith("select"):
        logger.error("crew node=build_sql sql_source=llm status=failed reason=non_select sql=%s", _preview(sql))
        raise LLMError("LLM response was not a SELECT query.")

    params = response.params

    sql, params = _normalize_llm_sql(sql, params, question)

    result: WorkflowState = {"sql": sql, "params": params, "sql_source": "llm"}
    result["intent"] = response.intent
    logger.info(
        "crew node=build_sql sql_source=llm status=accepted intent=%s params_count=%s sql=%s",
        result.get("intent", ""),
        len(params),
        _preview(sql),
    )
    return result


def build_sql(state: WorkflowState) -> WorkflowState:
    question = state["question"]
    intent = state["intent"]
    preferred_limit = state.get("preferred_limit", 5)

    try:
        client = get_llm_client()
        logger.info(
            "crew task=sql_generation strategy=llm provider=%s model=%s intent=%s preferred_limit=%s",
            getattr(client, "provider", "unknown"),
            getattr(client, "model", "unknown"),
            intent,
            preferred_limit,
        )
        system_prompt, user_prompt = _build_llm_sql_prompt(state)
        return _coerce_llm_sql_payload(client.complete_json(system_prompt=system_prompt, user_prompt=user_prompt), question)
    except Exception as exc:
        # Local development and tests should keep working without an API key or optional LLM packages.
        logger.warning(
            "crew node=build_sql strategy=local_fallback reason=%s intent=%s question=%s",
            exc,
            intent,
            _preview(question),
        )
        deterministic_follow_up = _actor_name_query_from_previous_count(state)
        if deterministic_follow_up:
            deterministic_follow_up["sql_source"] = "local_fallback"
            logger.info("crew node=build_sql strategy=local_fallback reason=actor_name_followup")
            return deterministic_follow_up
        fallback = _build_sql_rule_based(state)
        fallback["sql_source"] = "local_fallback"
        logger.info(
            "crew node=build_sql sql_source=local_fallback intent=%s params_count=%s sql=%s",
            intent,
            len(fallback.get("params", [])),
            _preview(str(fallback.get("sql", ""))),
        )
        return fallback


def _build_sql_rule_based(state: WorkflowState) -> WorkflowState:
    question = state["question"]
    lower_q = question.lower()
    intent = state["intent"]
    catalog = _catalog()

    actor_name_follow_up = _actor_name_query_from_previous_count(state)
    if actor_name_follow_up:
        return actor_name_follow_up

    if intent == "top_rated":
        default_limit = state.get("preferred_limit", 5)
        limit = _extract_limit(lower_q, default=default_limit)
        return {
            "sql": (
                "SELECT title, release_year, rating\n"
                "FROM movies\n"
                "ORDER BY rating DESC\n"
                "LIMIT %s"
            ),
            "params": [limit],
        }

    if intent == "count_movies":
        previous_clauses, previous_params = _previous_movie_filter_clauses(state)
        current_clauses, current_params = _current_movie_filter_clauses(question, catalog)
        clauses, params = _dedupe_clauses(previous_clauses + current_clauses, previous_params + current_params)
        if clauses:
            return {
                "sql": "SELECT COUNT(*) AS total_movies\nFROM movies\nWHERE " + " AND ".join(clauses),
                "params": params,
            }
        return {"sql": "SELECT COUNT(*) AS total_movies\nFROM movies", "params": []}

    if intent == "count_actors":
        previous_movie_clauses, previous_movie_params = _previous_movie_filter_clauses(state)
        current_movie_clauses, current_movie_params = _current_movie_filter_clauses(question, catalog)
        movie_clauses, movie_params = _dedupe_clauses(
            previous_movie_clauses + current_movie_clauses,
            previous_movie_params + current_movie_params,
        )
        year_filter = _extract_year_filter(question)
        actor_clauses: List[str] = []
        actor_params: List[Any] = []
        if year_filter["operator"] == "between":
            actor_clauses.append("actors.birth_year BETWEEN %s AND %s")
            actor_params.extend([year_filter["start_year"], year_filter["end_year"]])
        elif year_filter["exact_year"] is not None:
            actor_clauses.append(f"actors.birth_year {year_filter['operator']} %s")
            actor_params.append(year_filter["exact_year"])

        if movie_clauses:
            qualified_movie_clauses = [
                re.sub(r"(?<!\.)\b(genre|color_bw|country|language|content_rating)\b", r"movies.\1", clause)
                for clause in movie_clauses
            ]
            return {
                "sql": (
                    "SELECT COUNT(DISTINCT actors.id) AS total_actors\n"
                    "FROM actors\n"
                    "JOIN movie_cast ON actors.id = movie_cast.actor_id\n"
                    "JOIN movies ON movies.id = movie_cast.movie_id\n"
                    "WHERE " + " AND ".join(qualified_movie_clauses + actor_clauses)
                ),
                "params": movie_params + actor_params,
            }
        if actor_clauses:
            return {
                "sql": "SELECT COUNT(*) AS total_actors\nFROM actors\nWHERE " + " AND ".join(actor_clauses),
                "params": actor_params,
            }
        return {"sql": "SELECT COUNT(*) AS total_actors\nFROM actors", "params": []}

    if intent == "count_studios":
        return {"sql": "SELECT COUNT(*) AS total_studios\nFROM studios", "params": []}

    if intent == "actors_by_birth_year":
        year_filter = _extract_year_filter(question)
        sql = "SELECT name, birth_year\nFROM actors\n"
        params: List[Any] = []
        if year_filter["operator"] == "between":
            sql += "WHERE birth_year BETWEEN %s AND %s\n"
            params.extend([year_filter["start_year"], year_filter["end_year"]])
        elif year_filter["exact_year"] is not None:
            sql += f"WHERE birth_year {year_filter['operator']} %s\n"
            params.append(year_filter["exact_year"])
        sql += "ORDER BY birth_year ASC, name ASC"
        return {"sql": sql, "params": params}

    if intent == "actors_by_birth_year_and_movie_filters":
        year_filter = _extract_year_filter(question)
        box_office_filter = _extract_box_office_filter(question)
        sql = (
            "SELECT actors.name AS actor, actors.birth_year, movies.title AS movie, "
            "movies.box_office_million_usd, movie_cast.role\n"
            "FROM actors\n"
            "JOIN movie_cast ON actors.id = movie_cast.actor_id\n"
            "JOIN movies ON movies.id = movie_cast.movie_id\n"
        )
        clauses = []
        params: List[Any] = []

        if year_filter["operator"] == "between":
            clauses.append("actors.birth_year BETWEEN %s AND %s")
            params.extend([year_filter["start_year"], year_filter["end_year"]])
        elif year_filter["exact_year"] is not None:
            clauses.append(f"actors.birth_year {year_filter['operator']} %s")
            params.append(year_filter["exact_year"])
        if box_office_filter["value"] is not None:
            clauses.append(f"movies.box_office_million_usd {box_office_filter['operator']} %s")
            params.append(box_office_filter["value"])

        if clauses:
            sql += "WHERE " + " AND ".join(clauses) + "\n"
        sql += "ORDER BY actors.birth_year ASC, movies.box_office_million_usd DESC, actors.name ASC"
        return {"sql": sql, "params": params}

    if intent == "list_studios":
        country = _match_entity(question, catalog["countries"])
        sql = "SELECT name, hq_country\nFROM studios\n"
        params: List[Any] = []
        if country:
            sql += "WHERE hq_country = %s\n"
            params.append(country)
        sql += "ORDER BY name ASC"
        return {"sql": sql, "params": params}

    if intent == "movies_actors_and_studios":
        return {
            "sql": (
                "SELECT movies.title AS movie, actors.name AS actor, movie_cast.role, "
                "studios.name AS studio, movie_studios.production_role\n"
                "FROM movies\n"
                "JOIN movie_cast ON movies.id = movie_cast.movie_id\n"
                "JOIN actors ON actors.id = movie_cast.actor_id\n"
                "JOIN movie_studios ON movies.id = movie_studios.movie_id\n"
                "JOIN studios ON studios.id = movie_studios.studio_id\n"
                "ORDER BY movies.title ASC, actors.name ASC, studios.name ASC\n"
                "LIMIT 25"
            ),
            "params": [],
        }

    if intent == "movies_and_actors_by_rating":
        rating_range = _extract_rating_range(question)
        min_rating = rating_range["min_rating"]
        max_rating = rating_range["max_rating"]
        min_operator = rating_range["min_operator"]
        max_operator = rating_range["max_operator"]
        box_office_filter = _extract_box_office_filter(question)
        include_box_office = _has_box_office_terms(question)

        select_columns = [
            "movies.title AS movie",
            "movies.rating",
        ]
        if include_box_office:
            select_columns.append("movies.box_office_million_usd")
        select_columns.extend(["actors.name AS actor", "movie_cast.role"])

        sql = (
            f"SELECT {', '.join(select_columns)}\n"
            "FROM movies\n"
            "JOIN movie_cast ON movies.id = movie_cast.movie_id\n"
            "JOIN actors ON actors.id = movie_cast.actor_id\n"
        )
        clauses = []
        params: List[Any] = []

        if min_rating is not None:
            clauses.append(f"movies.rating {min_operator} %s")
            params.append(min_rating)
        if max_rating is not None:
            clauses.append(f"movies.rating {max_operator} %s")
            params.append(max_rating)
        if box_office_filter["value"] is not None:
            clauses.append(f"movies.box_office_million_usd {box_office_filter['operator']} %s")
            params.append(box_office_filter["value"])

        if clauses:
            sql += "WHERE " + " AND ".join(clauses) + "\n"

        sql += "ORDER BY movies.rating DESC, movies.box_office_million_usd DESC, movies.title ASC, actors.name ASC"
        return {"sql": sql, "params": params}

    if intent == "movies_by_box_office":
        box_office_filter = _extract_box_office_filter(question)
        limit = _extract_limit(lower_q, default=0)
        sql = (
            "SELECT title, release_year, genre, rating, box_office_million_usd\n"
            "FROM movies\n"
        )
        params: List[Any] = []
        if box_office_filter["value"] is not None:
            sql += f"WHERE box_office_million_usd {box_office_filter['operator']} %s\n"
            params.append(box_office_filter["value"])
        sql += "ORDER BY box_office_million_usd DESC, rating DESC"
        if limit:
            sql += "\nLIMIT %s"
            params.append(limit)
        return {"sql": sql, "params": params}

    if intent == "movies_by_rating":
        rating_range = _extract_rating_range(question)
        limit = _extract_limit(lower_q, default=0)
        sql = (
            "SELECT title, release_year, genre, rating, box_office_million_usd\n"
            "FROM movies\n"
        )
        clauses = []
        params: List[Any] = []
        if rating_range["min_rating"] is not None:
            clauses.append(f"rating {rating_range['min_operator']} %s")
            params.append(rating_range["min_rating"])
        if rating_range["max_rating"] is not None:
            clauses.append(f"rating {rating_range['max_operator']} %s")
            params.append(rating_range["max_rating"])
        if clauses:
            sql += "WHERE " + " AND ".join(clauses) + "\n"
        sql += "ORDER BY rating DESC, title ASC"
        if limit:
            sql += "\nLIMIT %s"
            params.append(limit)
        return {"sql": sql, "params": params}

    if intent == "movies_by_year":
        year_filter = _extract_year_filter(question)
        sql = (
            "SELECT title, release_year, genre, rating\n"
            "FROM movies\n"
        )
        params: List[Any] = []
        if year_filter["operator"] == "between":
            sql += "WHERE release_year BETWEEN %s AND %s\n"
            params.extend([year_filter["start_year"], year_filter["end_year"]])
        elif year_filter["exact_year"] is not None:
            sql += f"WHERE release_year {year_filter['operator']} %s\n"
            params.append(year_filter["exact_year"])
        sql += "ORDER BY release_year ASC, rating DESC"
        return {
            "sql": sql,
            "params": params,
        }

    if intent == "movies_by_genre":
        genre = next((g for g in catalog["genres"] if g in lower_q), catalog["genres"][0])
        if _has_box_office_terms(question):
            limit = _extract_limit(lower_q, default=state.get("preferred_limit", 5))
            return {
                "sql": (
                    "SELECT title, release_year, rating, box_office_million_usd\n"
                    "FROM movies\n"
                    "WHERE lower(genre) = %s\n"
                    "ORDER BY box_office_million_usd DESC, rating DESC\n"
                    "LIMIT %s"
                ),
                "params": [genre, limit],
            }
        return {
            "sql": (
                "SELECT title, release_year, rating\n"
                "FROM movies\n"
                "WHERE lower(genre) = %s\n"
                "ORDER BY rating DESC"
            ),
            "params": [genre],
        }

    if intent == "movies_by_country":
        country = _match_entity(question, catalog["countries"])
        sql = "SELECT title, release_year, genre, country, rating\nFROM movies\n"
        params: List[Any] = []
        if country:
            sql += "WHERE lower(country) = %s\n"
            params.append(country.lower())
        sql += "ORDER BY rating DESC, title ASC"
        return {"sql": sql, "params": params}

    if intent == "movies_by_language":
        language = _extract_language(question)
        sql = "SELECT title, release_year, genre, language, rating\nFROM movies\n"
        params: List[Any] = []
        if language:
            sql += "WHERE lower(language) = %s\n"
            params.append(language)
        sql += "ORDER BY rating DESC, title ASC"
        return {"sql": sql, "params": params}

    if intent == "movies_by_content_rating":
        clauses, params = _current_movie_filter_clauses(question, catalog)
        sql = "SELECT title, release_year, genre, language, country, content_rating, rating\nFROM movies\n"
        if clauses:
            sql += "WHERE " + " AND ".join(clauses) + "\n"
        sql += "ORDER BY rating DESC, title ASC"
        return {"sql": sql, "params": params}

    if intent == "movies_by_budget":
        budget_filter = _extract_threshold_filter(question, r"(?:budget|cost|expensive|costliest)")
        limit = _extract_limit(lower_q, default=5 if any(term in lower_q for term in ["top", "most", "highest"]) else 0)
        sql = "SELECT title, release_year, genre, budget_usd, rating\nFROM movies\n"
        params: List[Any] = []
        if budget_filter["value"] is not None:
            sql += f"WHERE budget_usd {budget_filter['operator']} %s\n"
            params.append(budget_filter["value"])
        sql += "ORDER BY budget_usd DESC NULLS LAST, rating DESC"
        if limit:
            sql += "\nLIMIT %s"
            params.append(limit)
        return {"sql": sql, "params": params}

    if intent == "movies_by_duration":
        review_filter = _extract_threshold_filter(question, r"(?:review|reviews)")
        duration_filter = _extract_threshold_filter(question, r"(?:duration|runtime|minutes)")
        limit = _extract_limit(lower_q, default=5 if any(term in lower_q for term in ["top", "longest", "shortest"]) else 0)
        sql = "SELECT title, release_year, genre, duration_min, total_reviews, rating\nFROM movies\n"
        clauses = []
        params: List[Any] = []
        if duration_filter["value"] is not None:
            clauses.append(f"duration_min {duration_filter['operator']} %s")
            params.append(duration_filter["value"])
        if review_filter["value"] is not None:
            clauses.append(f"total_reviews {review_filter['operator']} %s")
            params.append(review_filter["value"])
        if clauses:
            sql += "WHERE " + " AND ".join(clauses) + "\n"
        direction = "ASC" if "shortest" in lower_q else "DESC"
        sql += f"ORDER BY duration_min {direction} NULLS LAST, total_reviews DESC NULLS LAST, rating DESC"
        if limit:
            sql += "\nLIMIT %s"
            params.append(limit)
        return {"sql": sql, "params": params}

    if intent == "movies_by_reviews":
        review_filter = _extract_threshold_filter(question, r"(?:review|reviews)")
        limit = _extract_limit(lower_q, default=5 if any(term in lower_q for term in ["top", "most"]) else 0)
        sql = "SELECT title, release_year, genre, total_reviews, rating\nFROM movies\n"
        params: List[Any] = []
        if review_filter["value"] is not None:
            sql += f"WHERE total_reviews {review_filter['operator']} %s\n"
            params.append(review_filter["value"])
        sql += "ORDER BY total_reviews DESC NULLS LAST, rating DESC"
        if limit:
            sql += "\nLIMIT %s"
            params.append(limit)
        return {"sql": sql, "params": params}

    if intent == "movies_by_color":
        clauses, params = _current_movie_filter_clauses(question, catalog)
        sql = "SELECT title, release_year, genre, color_bw, rating\nFROM movies\n"
        if clauses:
            sql += "WHERE " + " AND ".join(clauses) + "\n"
        sql += "ORDER BY rating DESC, title ASC"
        return {"sql": sql, "params": params}

    if intent == "movies_by_director":
        director = _match_entity(question, catalog["directors"])
        if director:
            return {
                "sql": (
                    "SELECT title, release_year, rating\n"
                    "FROM movies\n"
                    "WHERE director = %s\n"
                    "ORDER BY release_year ASC"
                ),
                "params": [director],
            }
        return {
            "sql": (
                "SELECT title, director, release_year\n"
                "FROM movies\n"
                "ORDER BY director ASC, release_year ASC\n"
                "LIMIT 10"
            ),
            "params": [],
        }

    if intent == "movies_by_actor_and_director":
        actor = _match_entity(question, catalog["actors"])
        director = _match_entity(question, catalog["directors"])
        if actor and director:
            return {
                "sql": (
                    "SELECT movies.title, movies.release_year, movies.director, movie_cast.role\n"
                    "FROM movies\n"
                    "JOIN movie_cast ON movies.id = movie_cast.movie_id\n"
                    "JOIN actors ON actors.id = movie_cast.actor_id\n"
                    "WHERE actors.name = %s AND movies.director = %s\n"
                    "ORDER BY movies.release_year ASC"
                ),
                "params": [actor, director],
            }
        return {
            "sql": (
                "SELECT actors.name AS actor, movies.title, movies.director, movie_cast.role\n"
                "FROM actors\n"
                "JOIN movie_cast ON actors.id = movie_cast.actor_id\n"
                "JOIN movies ON movies.id = movie_cast.movie_id\n"
                "ORDER BY movies.rating DESC\n"
                "LIMIT 10"
            ),
            "params": [],
        }

    if intent == "cast_for_movie":
        movie_title = _match_entity(question, catalog["movies"])
        if movie_title:
            return {
                "sql": (
                    "SELECT movies.title, actors.name AS actor, movie_cast.role\n"
                    "FROM movies\n"
                    "JOIN movie_cast ON movies.id = movie_cast.movie_id\n"
                    "JOIN actors ON actors.id = movie_cast.actor_id\n"
                    "WHERE movies.title = %s"
                ),
                "params": [movie_title],
            }
        return {
            "sql": (
                "SELECT movies.title, actors.name AS actor, movie_cast.role\n"
                "FROM movies\n"
                "JOIN movie_cast ON movies.id = movie_cast.movie_id\n"
                "JOIN actors ON actors.id = movie_cast.actor_id\n"
                "ORDER BY movies.title ASC\n"
                "LIMIT 20"
            ),
            "params": [],
        }

    if intent == "movies_by_studio":
        studio = _match_entity(question, catalog["studios"])
        if studio:
            return {
                "sql": (
                    "SELECT movies.title, movies.release_year, studios.name AS studio, movie_studios.production_role\n"
                    "FROM movies\n"
                    "JOIN movie_studios ON movies.id = movie_studios.movie_id\n"
                    "JOIN studios ON studios.id = movie_studios.studio_id\n"
                    "WHERE studios.name = %s\n"
                    "ORDER BY movies.release_year ASC"
                ),
                "params": [studio],
            }
        return {
            "sql": (
                "SELECT movies.title, studios.name AS studio, movie_studios.production_role\n"
                "FROM movies\n"
                "JOIN movie_studios ON movies.id = movie_studios.movie_id\n"
                "JOIN studios ON studios.id = movie_studios.studio_id\n"
                "ORDER BY studios.name ASC, movies.title ASC\n"
                "LIMIT 20"
            ),
            "params": [],
        }

    if intent == "movies_by_actor":
        actor = _match_entity(question, catalog["actors"])
        if actor:
            return {
                "sql": (
                    "SELECT movies.title, movies.release_year, movie_cast.role\n"
                    "FROM movies\n"
                    "JOIN movie_cast ON movies.id = movie_cast.movie_id\n"
                    "JOIN actors ON actors.id = movie_cast.actor_id\n"
                    "WHERE actors.name = %s"
                ),
                "params": [actor],
            }
        return {
            "sql": (
                "SELECT actors.name AS actor, movies.title AS movie, movie_cast.role\n"
                "FROM movie_cast\n"
                "JOIN actors ON actors.id = movie_cast.actor_id\n"
                "JOIN movies ON movies.id = movie_cast.movie_id\n"
                "ORDER BY actors.name ASC\n"
                "LIMIT 10"
            ),
            "params": [],
        }

    title_query = question.strip()
    return {
        "sql": (
            "SELECT title, release_year, genre, rating\n"
            "FROM movies\n"
            "WHERE lower(title) LIKE %s\n"
            "ORDER BY rating DESC"
        ),
        "params": [f"%{title_query.lower()}%"],
    }


def execute_sql(state: WorkflowState) -> WorkflowState:
    sql = state["sql"]
    params = state.get("params", [])
    logger.info(
        "crew node=execute_sql sql_source=%s params_count=%s sql=%s",
        state.get("sql_source", "unknown"),
        len(params),
        _preview(sql),
    )

    # App safety: only allow SELECT.
    if not sql.strip().lower().startswith("select"):
        logger.error("crew node=execute_sql status=blocked reason=non_select")
        return {"error": "Only SELECT queries are allowed in this app."}

    try:
        with create_connection() as conn:
            cursor = conn.execute(sql, params)
            rows = []
            for row in cursor.fetchall():
                normalized = {}
                for key, value in dict(row).items():
                    if isinstance(value, Decimal):
                        normalized[key] = float(value)
                    else:
                        normalized[key] = value
                rows.append(normalized)
            columns = [col[0] for col in cursor.description] if cursor.description else []
        logger.info("crew node=execute_sql status=success rows=%s columns=%s", len(rows), columns)
        return {"rows": rows, "columns": columns}
    except Exception as exc:  # noqa: BLE001
        logger.exception("crew node=execute_sql status=failed error=%s", exc)
        return {"error": str(exc)}


def validate_sql(state: WorkflowState) -> WorkflowState:
    sql = state.get("sql", "")
    if not sql:
        logger.error("flow step=validate_sql status=failed reason=missing_sql")
        return {"error": "No SQL was generated for this question."}
    if not sql.strip().lower().startswith("select"):
        logger.error("flow step=validate_sql status=blocked reason=non_select sql=%s", _preview(sql))
        return {"error": "Only SELECT queries are allowed in this app."}
    logger.info("flow step=validate_sql status=passed sql_source=%s sql=%s", state.get("sql_source", "unknown"), _preview(sql))
    return {}


def store_query_memory(state: WorkflowState) -> WorkflowState:
    history = list(state.get("query_history", []))
    history.append(
        {
            "ts": datetime.utcnow().isoformat(timespec="seconds"),
            "question": state.get("question", ""),
            "intent": state.get("intent", ""),
            "sql": state.get("sql", ""),
            "params": state.get("params", []),
            "rows_count": len(state.get("rows", [])),
            "error": state.get("error", ""),
        }
    )
    logger.info(
        "crew node=store_query_memory history_count=%s last_intent=%s rows_count=%s has_error=%s",
        len(history),
        state.get("intent", ""),
        len(state.get("rows", [])),
        bool(state.get("error")),
    )
    return {"query_history": history}


def _recent_query_history_json(state: WorkflowState, limit: int = 5) -> str:
    return json.dumps(state.get("query_history", [])[-limit:], ensure_ascii=True, default=str, indent=2)


def _answer_rows_sample(rows: List[Dict[str, Any]], limit: int = 25) -> List[Dict[str, Any]]:
    return rows[:limit]


def _build_llm_answer_prompt(state: WorkflowState) -> tuple[str, str]:
    rows = state.get("rows", [])
    row_sample = _answer_rows_sample(rows)
    system_prompt = render_prompt("answer", "system", answer_schema=movie_answer_response_schema_text())
    user_prompt = render_prompt(
        "answer",
        "user",
        question=state.get("question", ""),
        intent=state.get("intent", ""),
        sql_source=state.get("sql_source", ""),
        query_history_json=_recent_query_history_json(state, limit=3),
        sql=state.get("sql", ""),
        columns_json=json.dumps(state.get("columns", [])),
        row_count=len(rows),
        rows_json=json.dumps(row_sample, ensure_ascii=True, default=str, indent=2),
    )
    return system_prompt, user_prompt


def _coerce_llm_answer_payload(payload: Dict[str, Any]) -> WorkflowState:
    try:
        response = MovieAnswerResponse.model_validate(payload)
    except Exception as exc:
        logger.error("crew node=craft_answer answer_source=llm status=failed reason=pydantic_validation error=%s", exc)
        raise LLMError(f"LLM answer response did not match the required JSON schema: {exc}") from exc

    logger.info(
        "crew node=craft_answer answer_source=llm status=accepted chars=%s highlights=%s",
        len(response.answer),
        len(response.highlights),
    )
    return {
        "answer": response.answer,
        "answer_highlights": response.highlights,
        "is_answer_sufficient": response.is_answer_sufficient,
        "clarification_question": response.clarification_question or "",
        "follow_up_suggestions": response.follow_up_suggestions,
        "answer_source": "llm",
    }


def _format_row_summary(row: Dict[str, Any]) -> str:
    parts = []
    for key, value in row.items():
        if value is None:
            continue
        label = key.replace("_", " ")
        parts.append(f"{label}: {value}")
    return "; ".join(parts)


def _build_local_answer(state: WorkflowState) -> WorkflowState:
    rows = state.get("rows", [])
    if not rows:
        return {
            "answer": "No matching movies found for that request.",
            "answer_highlights": ["No matching movies"],
            "is_answer_sufficient": False,
            "clarification_question": "Could you narrow the request with a movie title, actor, rating range, year, genre, or box office condition?",
            "follow_up_suggestions": [
                "Try a specific actor or movie title",
                "Add a rating or year range",
                "Add a box office threshold",
            ],
            "answer_source": "local_fallback",
        }

    total = len(rows)
    first_rows = rows[:3]
    examples = "; ".join(_format_row_summary(row) for row in first_rows)
    highlights = [str(total)]
    for row in first_rows:
        for value in row.values():
            if value is not None and len(highlights) < 6:
                highlights.append(str(value))
    if total == 1:
        answer = f"One standout match: {examples}."
    elif total <= 3:
        answer = f"{total} matching movie-data facts surfaced: {examples}."
    else:
        answer = f"{total} matching results surfaced. A few strong examples are: {examples}."

    return {
        "answer": answer,
        "answer_highlights": highlights,
        "is_answer_sufficient": True,
        "clarification_question": "",
        "follow_up_suggestions": [
            "Filter this by rating",
            "Compare these by box office",
            "Show the matching cast details",
        ],
        "answer_source": "local_fallback",
    }


def craft_answer(state: WorkflowState) -> WorkflowState:
    if state.get("action") == "feedback":
        feedback_count = len(state.get("feedback_history", []))
        preferred_limit = state.get("preferred_limit", 5)
        logger.info(
            "crew node=craft_answer action=feedback feedback_count=%s preferred_limit=%s",
            feedback_count,
            preferred_limit,
        )
        return {
            "answer": (
                f"Feedback saved. Total feedback entries: {feedback_count}. "
                f"Current preferred top-results limit is {preferred_limit}."
            ),
            "answer_highlights": [str(feedback_count), str(preferred_limit)],
            "is_answer_sufficient": True,
            "clarification_question": "",
            "follow_up_suggestions": [],
            "answer_source": "system",
        }

    if state.get("error"):
        logger.info("crew node=craft_answer status=error error=%s", state["error"])
        return {
            "answer": f"Query failed: {state['error']}",
            "answer_highlights": ["Query failed"],
            "is_answer_sufficient": False,
            "clarification_question": "Could you rephrase the movie question with the exact movie, actor, rating, year, studio, or box office condition you want?",
            "follow_up_suggestions": [],
            "answer_source": "system",
        }

    rows = state.get("rows", [])
    if not rows:
        logger.info("crew node=craft_answer status=no_rows intent=%s", state.get("intent", ""))
        return {
            "answer": "No matching movies found for that request.",
            "answer_highlights": ["No matching movies"],
            "is_answer_sufficient": False,
            "clarification_question": "Could you narrow the request with a movie title, actor, rating range, year, genre, or box office condition?",
            "follow_up_suggestions": [
                "Try a specific actor or movie title",
                "Add a rating or year range",
                "Add a box office threshold",
            ],
            "answer_source": "system",
        }

    try:
        client = get_llm_client()
        logger.info(
            "crew task=answer_summarization strategy=llm provider=%s model=%s rows=%s intent=%s",
            getattr(client, "provider", "unknown"),
            getattr(client, "model", "unknown"),
            len(rows),
            state.get("intent", ""),
        )
        system_prompt, user_prompt = _build_llm_answer_prompt(state)
        return _coerce_llm_answer_payload(client.complete_json(system_prompt=system_prompt, user_prompt=user_prompt))
    except Exception as exc:
        logger.warning(
            "crew node=craft_answer strategy=local_fallback reason=%s rows=%s intent=%s",
            exc,
            len(rows),
            state.get("intent", ""),
        )
        return _build_local_answer(state)



try:  # CrewAI is the primary agent framework for this repo.
    from crewai import Agent, Crew, Process, Task
    from crewai.flow.flow import Flow, listen, start
except Exception:  # pragma: no cover - keeps local tests useful before dependency sync.
    Agent = Crew = Process = Task = None  # type: ignore[assignment]
    Flow = None  # type: ignore[assignment]
    listen = start = None  # type: ignore[assignment]

_THREAD_MEMORY: Dict[str, WorkflowState] = {}
_CREW = None


def build_movie_sql_crew():
    """Build the CrewAI role/task definition used by this workflow.

    The app executes SQL through explicit Python guardrails, but these CrewAI
    agents describe the responsibilities we orchestrate: intent analysis, SQL
    drafting, and result explanation.
    """
    global _CREW
    if _CREW is not None:
        logger.debug("crew build_crew status=reusing_crew")
        return _CREW
    if not all([Agent, Crew, Task, Process]):
        logger.warning("crew build_crew status=unavailable reason=crewai_import_failed")
        return None

    logger.info("crew build_crew status=assembling")
    intent_agent = Agent(
        role="Movie intent analyst",
        goal="Classify movie database questions into supported query intents.",
        backstory="A precise analyst who maps natural language to a safe movie schema.",
        verbose=False,
        allow_delegation=False,
    )
    sql_agent = Agent(
        role="PostgreSQL query engineer",
        goal="Produce safe SELECT-only PostgreSQL using the movie schema and skill hints.",
        backstory="A careful database engineer who favors readable table names and parameterized SQL.",
        verbose=False,
        allow_delegation=False,
    )
    answer_agent = Agent(
        role="Movie data storyteller",
        goal="Turn database rows into concise, useful answers with focused highlights.",
        backstory="A crisp analyst who answers the user's exact movie-data question.",
        verbose=False,
        allow_delegation=False,
    )

    tasks = [
        Task(
            description="Classify the user's movie question into the supported intent list.",
            expected_output="A JSON object with intent and confidence.",
            agent=intent_agent,
        ),
        Task(
            description="Generate SELECT-only PostgreSQL and parameters for the detected intent.",
            expected_output="A JSON object with intent, sql, and params.",
            agent=sql_agent,
        ),
        Task(
            description="Summarize returned rows into a precise answer and optional clarification.",
            expected_output="A JSON object with answer, highlights, sufficiency, and follow-up suggestions.",
            agent=answer_agent,
        ),
    ]
    _CREW = Crew(agents=[intent_agent, sql_agent, answer_agent], tasks=tasks, process=Process.sequential, verbose=False)
    logger.info("crew build_crew status=assembled agents=%s tasks=%s", 3, len(tasks))
    return _CREW


def _merge_with_memory(thread_id: str, payload: WorkflowState) -> WorkflowState:
    previous = dict(_THREAD_MEMORY.get(thread_id, {}))
    previous.update(payload)
    previous.setdefault("query_history", [])
    previous.setdefault("feedback_history", [])
    previous.setdefault("preferred_limit", 5)
    return previous


def _remember(thread_id: str, state: WorkflowState) -> None:
    _THREAD_MEMORY[thread_id] = dict(state)



def _merge_step(state: WorkflowState, step_name: str, update: WorkflowState) -> WorkflowState:
    state.update(update)
    logger.info(
        "flow step=%s status=completed action=%s intent=%s sql_source=%s rows=%s has_error=%s",
        step_name,
        state.get("action", "query"),
        state.get("intent", ""),
        state.get("sql_source", "none"),
        len(state.get("rows", [])),
        bool(state.get("error")),
    )
    return state


def _should_skip_reasoning(state: WorkflowState) -> bool:
    return bool(state.get("error")) or state.get("action") == "feedback"


class MovieTextToSQLFlow(Flow):  # type: ignore[misc, valid-type]
    """CrewAI Flow that owns the movie Text-to-SQL orchestration.

    LLM-heavy reasoning still happens in the three CrewAI task responsibilities:
    intent classification, SQL generation, and answer summarization. Deterministic
    guardrails run as Flow methods so DB safety and state management stay explicit.
    """

    @start()
    def route_question(self) -> WorkflowState:
        logger.info("flow step=route_question status=started")
        build_movie_sql_crew()
        return _merge_step(self.state, "route_question", route_action(self.state))

    @listen(route_question)
    def validate_question(self) -> WorkflowState:
        if self.state.get("action") == "feedback":
            logger.info("flow step=validate_question status=skipped reason=feedback_action")
            return self.state
        return _merge_step(self.state, "validate_question", validate_input(self.state))

    @listen(validate_question)
    def validate_movie_domain(self) -> WorkflowState:
        if self.state.get("action") == "feedback" or self.state.get("error"):
            logger.info("flow step=validate_movie_domain status=skipped")
            return self.state
        return _merge_step(self.state, "validate_movie_domain", validate_domain(self.state))

    @listen(validate_movie_domain)
    def ingest_feedback_and_memory(self) -> WorkflowState:
        if self.state.get("error") and self.state.get("action") != "feedback":
            logger.info("flow step=ingest_feedback_and_memory status=skipped reason=prior_error")
            return self.state
        return _merge_step(self.state, "ingest_feedback_and_memory", ingest_feedback(self.state))

    @listen(ingest_feedback_and_memory)
    def classify_intent(self) -> WorkflowState:
        if _should_skip_reasoning(self.state):
            logger.info("flow step=classify_intent status=skipped")
            return self.state
        return _merge_step(self.state, "classify_intent", detect_intent(self.state))

    @listen(classify_intent)
    def retrieve_schema_skills(self) -> WorkflowState:
        if _should_skip_reasoning(self.state):
            logger.info("flow step=retrieve_schema_skills status=skipped")
            return self.state
        return _merge_step(self.state, "retrieve_schema_skills", retrieve_skills(self.state))

    @listen(retrieve_schema_skills)
    def generate_sql(self) -> WorkflowState:
        if _should_skip_reasoning(self.state):
            logger.info("flow step=generate_sql status=skipped")
            return self.state
        return _merge_step(self.state, "generate_sql", build_sql(self.state))

    @listen(generate_sql)
    def validate_generated_sql(self) -> WorkflowState:
        if _should_skip_reasoning(self.state):
            logger.info("flow step=validate_generated_sql status=skipped")
            return self.state
        return _merge_step(self.state, "validate_generated_sql", validate_sql(self.state))

    @listen(validate_generated_sql)
    def execute_generated_sql(self) -> WorkflowState:
        if _should_skip_reasoning(self.state):
            logger.info("flow step=execute_generated_sql status=skipped")
            return self.state
        return _merge_step(self.state, "execute_generated_sql", execute_sql(self.state))

    @listen(execute_generated_sql)
    def store_query_state(self) -> WorkflowState:
        if self.state.get("action") == "feedback":
            logger.info("flow step=store_query_state status=skipped reason=feedback_action")
            return self.state
        return _merge_step(self.state, "store_query_state", store_query_memory(self.state))

    @listen(store_query_state)
    def summarize_answer(self) -> WorkflowState:
        result = _merge_step(self.state, "summarize_answer", craft_answer(self.state))
        logger.info(
            "flow step=summarize_answer status=finished answer_source=%s sql_source=%s",
            result.get("answer_source", "unknown"),
            result.get("sql_source", "none"),
        )
        return result


def run_text_to_sql(
    question: str,
    *,
    thread_id: str = "default-thread",
    action: str = "query",
    feedback_score: Optional[int] = None,
    feedback_text: str = "",
    feedback_target_question: str = "",
    feedback_target_sql: str = "",
) -> WorkflowState:
    logger.info(
        "flow run_text_to_sql start action=%s thread_id=%s question=%s",
        action,
        thread_id,
        _preview(question),
    )
    payload: WorkflowState = {
        "action": "feedback" if action == "feedback" else "query",
        "question": question,
    }
    if feedback_score is not None:
        payload["feedback_score"] = feedback_score
    if feedback_text:
        payload["feedback_text"] = feedback_text
    if feedback_target_question:
        payload["feedback_target_question"] = feedback_target_question
    if feedback_target_sql:
        payload["feedback_target_sql"] = feedback_target_sql

    initial_state = _merge_with_memory(thread_id, payload)
    flow = MovieTextToSQLFlow(initial_state=initial_state, suppress_flow_events=True, tracing=False)
    result = flow.kickoff()
    if not isinstance(result, dict):
        result = dict(flow.state)
    result.pop("id", None)
    _remember(thread_id, result)
    logger.info(
        "flow run_text_to_sql done action=%s thread_id=%s intent=%s sql_source=%s rows=%s has_error=%s",
        result.get("action", action),
        thread_id,
        result.get("intent", ""),
        result.get("sql_source", "none"),
        len(result.get("rows", [])),
        bool(result.get("error")),
    )
    return result

def get_memory_snapshot(thread_id: str) -> Dict[str, Any]:
    logger.info("crew get_memory_snapshot thread_id=%s", thread_id)
    values = _THREAD_MEMORY.get(thread_id, {})
    snapshot = {
        "thread_id": thread_id,
        "preferred_limit": values.get("preferred_limit", 5),
        "query_count": len(values.get("query_history", [])),
        "feedback_count": len(values.get("feedback_history", [])),
        "last_question": values.get("question", ""),
        "last_intent": values.get("intent", ""),
    }
    logger.info(
        "crew get_memory_snapshot thread_id=%s query_count=%s feedback_count=%s preferred_limit=%s",
        thread_id,
        snapshot["query_count"],
        snapshot["feedback_count"],
        snapshot["preferred_limit"],
    )
    return snapshot


def reset_memory(thread_id: str) -> None:
    logger.info("crew reset_memory thread_id=%s", thread_id)
    _THREAD_MEMORY.pop(thread_id, None)
