from __future__ import annotations

from functools import lru_cache
import hashlib
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Type

from pydantic import BaseModel
import yaml
from crewai.memory.unified_memory import Memory
from crewai.rag.embeddings.providers.custom.embedding_callable import CustomEmbeddingFunction

from text_to_sql_app.crews.movie_sql_v1 import movie_sql_crew as core
from text_to_sql_app.agent_config import load_agent_settings
from text_to_sql_app.config import load_settings
from text_to_sql_app.llm_client import LLMError
from text_to_sql_app.llm_schema import MovieAnswerResponse, MovieIntentResponse, MovieSQLResponse
from text_to_sql_app.logging_config import get_logger


logger = get_logger(__name__)

WorkflowState = core.WorkflowState

_V2_THREAD_MEMORY: Dict[str, WorkflowState] = {}
CREW_DIR = Path(__file__).resolve().parent
CREW_V2_AGENT_CONFIG_FILE = CREW_DIR / "config" / "agents.yaml"
CREW_V2_TASK_CONFIG_FILE = CREW_DIR / "config" / "tasks.yaml"

_DEFAULT_AGENT_CONFIG: dict[str, dict[str, Any]] = {
    "intent": {
        "role": "Movie intent analyst V2",
        "goal": "Classify movie questions into supported Text-to-SQL intents with structured output.",
        "backstory": "A precise classifier using CrewAI output_pydantic and guardrails.",
        "allow_delegation": False,
        "verbose": False,
    },
    "sql": {
        "role": "PostgreSQL query engineer V2",
        "goal": "Generate safe parameterized PostgreSQL SELECT queries for the movie schema.",
        "backstory": "A careful SQL engineer constrained by output_pydantic and SQL guardrails.",
        "allow_delegation": False,
        "verbose": False,
    },
    "answer": {
        "role": "Movie data storyteller V2",
        "goal": "Summarize executed database rows precisely and concisely.",
        "backstory": "A concise analyst who only answers from returned rows.",
        "allow_delegation": False,
        "verbose": False,
    },
}

_DEFAULT_TASK_CONFIG: dict[str, dict[str, Any]] = {
    "intent": {
        "expected_output": "A MovieIntentResponse object.",
        "output_pydantic": "MovieIntentResponse",
        "guardrail": "pydantic_response",
        "guardrail_max_retries": 2,
    },
    "sql": {
        "expected_output": "A MovieSQLResponse object containing safe SELECT SQL and params.",
        "output_pydantic": "MovieSQLResponse",
        "guardrail": "sql_select_response",
        "guardrail_max_retries": 2,
    },
    "answer": {
        "expected_output": "A MovieAnswerResponse object based only on returned rows.",
        "output_pydantic": "MovieAnswerResponse",
        "guardrail": "pydantic_response",
        "guardrail_max_retries": 2,
    },
}

_QUERY_TRANSIENT_KEYS = {
    "answer",
    "answer_highlights",
    "answer_source",
    "clarification_question",
    "columns",
    "error",
    "follow_up_suggestions",
    "intent",
    "intent_source",
    "is_answer_sufficient",
    "params",
    "rows",
    "skills_context",
    "sql",
    "sql_source",
}


def _as_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


@lru_cache(maxsize=1)
def load_crew_v2_agent_config() -> dict[str, dict[str, Any]]:
    if not CREW_V2_AGENT_CONFIG_FILE.exists():
        logger.warning("crew_v2 agent config missing path=%s; using defaults", CREW_V2_AGENT_CONFIG_FILE)
        return dict(_DEFAULT_AGENT_CONFIG)

    with CREW_V2_AGENT_CONFIG_FILE.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}

    agents = _as_mapping(loaded).get("agents", {})
    if not isinstance(agents, dict):
        logger.warning("crew_v2 agent config invalid path=%s; using defaults", CREW_V2_AGENT_CONFIG_FILE)
        return dict(_DEFAULT_AGENT_CONFIG)

    merged: dict[str, dict[str, Any]] = {}
    for name, defaults in _DEFAULT_AGENT_CONFIG.items():
        merged[name] = {**defaults, **_as_mapping(agents.get(name))}
    return merged


@lru_cache(maxsize=1)
def load_crew_v2_task_config() -> dict[str, dict[str, Any]]:
    if not CREW_V2_TASK_CONFIG_FILE.exists():
        logger.warning("crew_v2 task config missing path=%s; using defaults", CREW_V2_TASK_CONFIG_FILE)
        return dict(_DEFAULT_TASK_CONFIG)

    with CREW_V2_TASK_CONFIG_FILE.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}

    tasks = _as_mapping(loaded).get("tasks", {})
    if not isinstance(tasks, dict):
        logger.warning("crew_v2 task config invalid path=%s; using defaults", CREW_V2_TASK_CONFIG_FILE)
        return dict(_DEFAULT_TASK_CONFIG)

    merged: dict[str, dict[str, Any]] = {}
    for name, defaults in _DEFAULT_TASK_CONFIG.items():
        merged[name] = {**defaults, **_as_mapping(tasks.get(name))}
    return merged


def _task_config(task_name: str) -> dict[str, Any]:
    return load_crew_v2_task_config().get(task_name, _DEFAULT_TASK_CONFIG[task_name])


def _guardrail_retries(task_name: str) -> int:
    try:
        return int(_task_config(task_name).get("guardrail_max_retries", 2))
    except (TypeError, ValueError):
        logger.warning("crew_v2 task=%s invalid guardrail_max_retries; using default", task_name)
        return 2


def _output_model_for_task(task_name: str) -> Type[BaseModel]:
    configured = str(_task_config(task_name).get("output_pydantic", "")).strip()
    models: dict[str, Type[BaseModel]] = {
        "MovieIntentResponse": MovieIntentResponse,
        "MovieSQLResponse": MovieSQLResponse,
        "MovieAnswerResponse": MovieAnswerResponse,
    }
    model = models.get(configured)
    if model is None:
        logger.warning("crew_v2 task=%s unknown output_pydantic=%s; using safe default", task_name, configured)
        return {
            "intent": MovieIntentResponse,
            "sql": MovieSQLResponse,
            "answer": MovieAnswerResponse,
        }[task_name]
    return model


def _merge_with_memory(thread_id: str, payload: WorkflowState) -> WorkflowState:
    previous = dict(_V2_THREAD_MEMORY.get(thread_id, {}))
    if payload.get("action", "query") == "query":
        for key in _QUERY_TRANSIENT_KEYS:
            previous.pop(key, None)
    previous.update(payload)
    previous.setdefault("query_history", [])
    previous.setdefault("feedback_history", [])
    previous.setdefault("preferred_limit", 5)
    previous["agent_framework"] = "crewai_v2"
    return previous


def _remember(thread_id: str, state: WorkflowState) -> None:
    _V2_THREAD_MEMORY[thread_id] = dict(state)


def _merge_step(state: WorkflowState, step_name: str, update: WorkflowState) -> WorkflowState:
    state.update(update)
    logger.info(
        "crew_v2 step=%s status=completed action=%s intent=%s sql_source=%s rows=%s has_error=%s",
        step_name,
        state.get("action", "query"),
        state.get("intent", ""),
        state.get("sql_source", "none"),
        len(state.get("rows", [])),
        bool(state.get("error")),
    )
    return state


def _llm_ref() -> str:
    settings = load_settings()
    provider = settings.provider
    model = settings.model_for(provider)
    _sync_crewai_provider_env(settings)
    if provider in {"openrouter", "openrouter-openai", "openai"}:
        llm_ref = f"openrouter/{model}"
        logger.info("crew_v2 llm resolved provider=openrouter model=%s llm_ref=%s", model, llm_ref)
        return llm_ref
    if provider == "anthropic":
        llm_ref = f"anthropic/{model}"
        logger.info("crew_v2 llm resolved provider=anthropic model=%s llm_ref=%s", model, llm_ref)
        return llm_ref
    if provider == "deepseek":
        llm_ref = f"deepseek/{model}"
        logger.info("crew_v2 llm resolved provider=deepseek model=%s llm_ref=%s", model, llm_ref)
        return llm_ref
    logger.info("crew_v2 llm resolved provider=%s model=%s llm_ref=%s", provider, model, model)
    return model


def _sync_crewai_provider_env(settings: Any) -> None:
    """Expose .ev.py-backed API keys to CrewAI without printing secret values."""
    key_mappings = {
        "OPENROUTER_API_KEY": settings.openrouter_api_key,
        "OPENAI_API_KEY": settings.openai_api_key,
        "ANTHROPIC_API_KEY": settings.anthropic_api_key,
        "DEEPSEEK_API_KEY": settings.deepseek_api_key,
        "HUGGINGFACE_API_KEY": settings.huggingface_api_key,
    }
    for env_name, value in key_mappings.items():
        if value and not os.getenv(env_name):
            os.environ[env_name] = value
            logger.info("crew_v2 provider env synced key=%s configured=True", env_name)


def _llm_enabled() -> bool:
    settings = load_settings()
    return settings.use_llm_sql not in {"0", "false", "no", "off"}


class LocalCrewMemoryEmbeddingFunction(CustomEmbeddingFunction):
    """Small deterministic embedder so CrewAI V2 memory never defaults to OpenAI."""

    def __init__(self) -> None:
        pass

    def __call__(self, input: list[str]) -> list[list[float]]:  # noqa: A002 - Chroma expects this parameter name.
        embeddings: list[list[float]] = []
        for text in input:
            digest = hashlib.sha256(str(text).encode("utf-8")).digest()
            embeddings.append([((byte / 255.0) * 2.0) - 1.0 for byte in digest])
        return embeddings

    @staticmethod
    def name() -> str:
        return "local-crew-memory-hash"

    @staticmethod
    def build_from_config(config: dict[str, Any]) -> "LocalCrewMemoryEmbeddingFunction":
        return LocalCrewMemoryEmbeddingFunction()

    def get_config(self) -> dict[str, Any]:
        return {}


class LocalCrewMemory(Memory):
    """CrewAI memory wired for this app without hidden memory-analysis LLM calls.

    CrewAI's default Memory performs additional LLM calls to extract memories,
    classify scopes/categories, and analyze recall queries. Those calls are
    useful in broad agent systems, but here the app already keeps structured
    thread memory in Python. This subclass keeps CrewAI native memory attached
    to the Crew while forcing memory reads/writes through deterministic paths.
    """

    def extract_memories(self, content: str) -> list[str]:
        if not (content or "").strip():
            return []
        logger.info("crew_v2 memory extract strategy=deterministic content_chars=%s", len(content))
        return [content]

    def remember_many(
        self,
        contents: list[str],
        scope: str | None = None,
        categories: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        importance: float | None = None,
        source: str | None = None,
        private: bool = False,
        agent_role: str | None = None,
        root_scope: str | None = None,
    ) -> list[Any]:
        logger.info(
            "crew_v2 memory save strategy=deterministic_noop count=%s agent_role=%s",
            len(contents),
            agent_role,
        )
        return []

    def remember(
        self,
        content: str,
        scope: str | None = None,
        categories: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        importance: float | None = None,
        source: str | None = None,
        private: bool = False,
        agent_role: str | None = None,
        root_scope: str | None = None,
    ) -> Any:
        logger.info("crew_v2 memory remember strategy=deterministic_noop agent_role=%s", agent_role)
        return None

    def recall(
        self,
        query: str,
        scope: str | None = None,
        categories: list[str] | None = None,
        limit: int = 10,
        depth: str = "deep",
        source: str | None = None,
        include_private: bool = False,
    ) -> list[Any]:
        logger.info("crew_v2 memory recall strategy=deterministic_noop requested_depth=%s query_chars=%s", depth, len(query or ""))
        return []


def _crew_v2_memory() -> Any:
    """Build CrewAI memory without default OpenAI LLM/embedder or hidden analysis calls."""
    llm_ref = _llm_ref()

    memory = LocalCrewMemory(
        llm=llm_ref,
        embedder=LocalCrewMemoryEmbeddingFunction(),
    )
    logger.info(
        "crew_v2 memory configured llm=%s embedder=%s",
        llm_ref,
        type(memory.embedder).__name__,
    )
    return memory


def _task_output_payload(output: Any, model: Type[BaseModel]) -> BaseModel:
    pydantic_output = getattr(output, "pydantic", None)
    if isinstance(pydantic_output, model):
        return pydantic_output
    raw = getattr(output, "raw", output)
    if isinstance(raw, model):
        return raw
    if isinstance(raw, dict):
        return model.model_validate(raw)
    if isinstance(raw, str):
        return model.model_validate_json(raw)
    raise LLMError(f"CrewAI V2 task did not return {model.__name__}.")


def _guardrail_model(model: Type[BaseModel]):
    def guardrail(output: Any) -> Tuple[bool, Any]:
        try:
            parsed = _task_output_payload(output, model)
            return True, parsed
        except Exception as exc:  # noqa: BLE001
            logger.warning("crew_v2 guardrail model=%s status=failed error=%s", model.__name__, exc)
            return False, str(exc)

    guardrail.__annotations__["return"] = Tuple[bool, Any]
    return guardrail


def _sql_guardrail(output: Any) -> Tuple[bool, Any]:
    try:
        parsed = _task_output_payload(output, MovieSQLResponse)
        if not parsed.sql.strip().lower().startswith("select"):
            return False, "Only SELECT SQL is allowed."
        return True, parsed
    except Exception as exc:  # noqa: BLE001
        logger.warning("crew_v2 guardrail sql status=failed error=%s", exc)
        return False, str(exc)


_sql_guardrail.__annotations__["return"] = Tuple[bool, Any]


def _guardrail_for_task(task_name: str):
    """Return the Python guardrail referenced by CrewAI V2 task YAML.

    CrewAI stores guardrails as callables, so YAML carries a safe symbolic name
    and this function maps that name to known local Python validation code.
    """
    guardrail_name = str(_task_config(task_name).get("guardrail", "pydantic_response")).strip()
    if guardrail_name == "sql_select_response":
        return _sql_guardrail
    if guardrail_name == "pydantic_response":
        return _guardrail_model(_output_model_for_task(task_name))
    logger.warning("crew_v2 task=%s unknown guardrail=%s; using pydantic_response", task_name, guardrail_name)
    return _guardrail_model(_output_model_for_task(task_name))


def _build_agents(knowledge_sources: list[Any] | None = None) -> dict[str, Any]:
    from crewai import Agent

    llm = _llm_ref()
    config = load_crew_v2_agent_config()
    knowledge_sources = knowledge_sources or None
    return {
        "intent": Agent(
            role=str(config["intent"]["role"]),
            goal=str(config["intent"]["goal"]),
            backstory=str(config["intent"]["backstory"]),
            llm=llm,
            allow_delegation=bool(config["intent"]["allow_delegation"]),
            verbose=bool(config["intent"]["verbose"]),
            guardrail=_guardrail_for_task("intent"),
            guardrail_max_retries=_guardrail_retries("intent"),
            knowledge_sources=knowledge_sources,
        ),
        "sql": Agent(
            role=str(config["sql"]["role"]),
            goal=str(config["sql"]["goal"]),
            backstory=str(config["sql"]["backstory"]),
            llm=llm,
            allow_delegation=bool(config["sql"]["allow_delegation"]),
            verbose=bool(config["sql"]["verbose"]),
            guardrail=_guardrail_for_task("sql"),
            guardrail_max_retries=_guardrail_retries("sql"),
            knowledge_sources=knowledge_sources,
        ),
        "answer": Agent(
            role=str(config["answer"]["role"]),
            goal=str(config["answer"]["goal"]),
            backstory=str(config["answer"]["backstory"]),
            llm=llm,
            allow_delegation=bool(config["answer"]["allow_delegation"]),
            verbose=bool(config["answer"]["verbose"]),
            guardrail=_guardrail_for_task("answer"),
            guardrail_max_retries=_guardrail_retries("answer"),
            knowledge_sources=knowledge_sources,
        ),
    }


def _build_knowledge_sources(state: WorkflowState) -> list[Any]:
    """Build optional CrewAI knowledge sources for V2.

    Disabled by default because CrewAI knowledge indexing may require embeddings.
    Enable with MOVIE_SQL_CREW_V2_USE_KNOWLEDGE=true if local embeddings are configured.
    """
    if not load_agent_settings().crew_v2_use_knowledge:
        return []
    from crewai.knowledge.source.string_knowledge_source import StringKnowledgeSource

    content = "\n\n".join(
        [
            core._schema_prompt(),
            state.get("skills_context", ""),
            core.render_intents_context(),
        ]
    )
    return [StringKnowledgeSource(content=content)]


def _crew_input_hook(inputs: dict[str, Any]) -> dict[str, Any]:
    """CrewAI before-kickoff hook: log the user query entering the V2 crew."""
    logger.info(
        "crew_v2 crew hook=input task=%s question=%s",
        inputs.get("task_name", "unknown"),
        core._preview(str(inputs.get("question", ""))),
    )
    return inputs


def _crew_output_hook(output: Any) -> Any:
    """CrewAI after-kickoff hook: log the object returned by the V2 crew."""
    raw = getattr(output, "raw", output)
    logger.info("crew_v2 crew hook=output output_type=%s output_preview=%s", type(output).__name__, core._preview(str(raw)))
    return output


def _description_for_task(task_name: str, state: WorkflowState) -> str:
    """Build the dynamic task prompt while static task settings stay in YAML."""
    if task_name == "intent":
        rule_hint = core._detect_intent_rule_based(state["question"])
        system_prompt, user_prompt = core._build_llm_intent_prompt(state, rule_hint)
    elif task_name == "sql":
        system_prompt, user_prompt = core._build_llm_sql_prompt(state)
    elif task_name == "answer":
        system_prompt, user_prompt = core._build_llm_answer_prompt(state)
    else:
        raise ValueError(f"Unsupported CrewAI V2 task: {task_name}")
    return f"{system_prompt}\n\n{user_prompt}"


def _build_task_definitions(state: WorkflowState, agents: dict[str, Any], task_names: list[str]) -> list[Any]:
    from crewai import Task

    tasks = []
    for task_name in task_names:
        config = _task_config(task_name)
        output_model = _output_model_for_task(task_name)
        task = Task(
            description=_description_for_task(task_name, state),
            expected_output=str(config["expected_output"]),
            agent=agents[task_name],
            output_pydantic=output_model,
            guardrail=_guardrail_for_task(task_name),
            guardrail_max_retries=_guardrail_retries(task_name),
        )
        tasks.append(task)
        logger.info(
            "crew_v2 task=%s configured output_pydantic=%s guardrail=%s retries=%s",
            task_name,
            output_model.__name__,
            config.get("guardrail", ""),
            _guardrail_retries(task_name),
        )
    return tasks


def build_crew_v2_for_inspection(state: WorkflowState | None = None, task_names: list[str] | None = None) -> Any:
    """Build a CrewAI V2 Crew with all three agents and selected tasks.

    The runtime uses this same builder. It intentionally keeps DB validation and
    execution outside the Crew so SQL cannot bypass deterministic Python safety.
    """
    from crewai import Crew, Process

    state = state or {"question": "Count all movies", "intent": "count_movies", "query_history": [], "feedback_history": []}
    selected_task_names = task_names or ["intent", "sql", "answer"]
    knowledge_sources = _build_knowledge_sources(state)
    agents = _build_agents(knowledge_sources=knowledge_sources)
    tasks = _build_task_definitions(state, agents, selected_task_names)
    crew = Crew(
        agents=[agents["intent"], agents["sql"], agents["answer"]],
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        memory=_crew_v2_memory(),
        knowledge_sources=knowledge_sources or None,
        before_kickoff_callbacks=[_crew_input_hook],
        after_kickoff_callbacks=[_crew_output_hook],
    )
    logger.info(
        "crew_v2 crew built agents=%s tasks=%s memory=%s verbose=%s knowledge_sources=%s",
        [agent.role for agent in crew.agents],
        selected_task_names,
        bool(crew.memory),
        crew.verbose,
        len(knowledge_sources),
    )
    return crew


def _run_crew_task(*, task_name: str, state: WorkflowState) -> BaseModel:
    output_model = _output_model_for_task(task_name)
    crew = build_crew_v2_for_inspection(state, task_names=[task_name])
    task = crew.tasks[0]
    logger.info("crew_v2 crew kickoff task=%s question=%s", task_name, core._preview(state.get("question", "")))
    output = crew.kickoff(inputs={"question": state.get("question", ""), "task_name": task_name})
    return _task_output_payload(task.output or output, output_model)


def detect_intent_v2(state: WorkflowState) -> WorkflowState:
    rule_hint = core._detect_intent_rule_based(state["question"])
    if not _llm_enabled():
        logger.warning("crew_v2 task=intent strategy=local_fallback reason=llm_disabled intent=%s", rule_hint)
        return {"intent": rule_hint, "intent_source": "rule_fallback"}
    try:
        response = _run_crew_task(task_name="intent", state=state)
        logger.info("crew_v2 task=intent output_pydantic=MovieIntentResponse intent=%s", response.intent)
        return {"intent": response.intent, "intent_source": "crewai_v2_output_pydantic"}
    except Exception as exc:  # noqa: BLE001
        logger.warning("crew_v2 task=intent strategy=local_fallback reason=%s intent=%s", exc, rule_hint)
        return {"intent": rule_hint, "intent_source": "rule_fallback"}


def _reuse_previous_query_for_simple_followup(state: WorkflowState) -> WorkflowState:
    question = state.get("question", "")
    lower_q = question.lower()
    if state.get("intent") != "search_title" or not core._has_follow_up_reference(question):
        return {}
    if any(token in lower_q for token in ["how many", "count", "total", "color", "colour", "genre", "rating", "worth", "box office", "budget"]):
        return {}

    for item in reversed(state.get("query_history", [])):
        if item.get("error") or not item.get("sql"):
            continue
        return {
            "sql": item["sql"],
            "params": list(item.get("params", [])),
            "intent": item.get("intent", state.get("intent", "search_title")),
        }
    return {}


def build_sql_v2(state: WorkflowState) -> WorkflowState:
    if not _llm_enabled():
        reused = _reuse_previous_query_for_simple_followup(state)
        if reused:
            reused["sql_source"] = "local_fallback"
            logger.info("crew_v2 task=sql strategy=local_fallback reason=reused_previous_followup")
            return reused
        deterministic_follow_up = core._actor_name_query_from_previous_count(state)
        if deterministic_follow_up:
            deterministic_follow_up["sql_source"] = "local_fallback"
            logger.info("crew_v2 task=sql strategy=local_fallback reason=actor_name_followup llm_disabled=True")
            return deterministic_follow_up
        fallback = core._build_sql_rule_based(state)
        fallback["sql_source"] = "local_fallback"
        logger.warning("crew_v2 task=sql strategy=local_fallback reason=llm_disabled intent=%s", state.get("intent", ""))
        return fallback
    try:
        response = _run_crew_task(task_name="sql", state=state)
        payload = response.model_dump()
        result = core._coerce_llm_sql_payload(payload, state["question"])
        result["sql_source"] = "llm"
        logger.info("crew_v2 task=sql source=llm output_pydantic=MovieSQLResponse status=accepted intent=%s", result.get("intent", ""))
        return result
    except Exception as exc:  # noqa: BLE001
        reused = _reuse_previous_query_for_simple_followup(state)
        if reused:
            reused["sql_source"] = "local_fallback"
            logger.warning("crew_v2 task=sql strategy=local_fallback reason=%s reused_previous_followup=True", exc)
            return reused
        deterministic_follow_up = core._actor_name_query_from_previous_count(state)
        if deterministic_follow_up:
            deterministic_follow_up["sql_source"] = "local_fallback"
            logger.warning("crew_v2 task=sql strategy=local_fallback reason=%s actor_name_followup=True", exc)
            return deterministic_follow_up
        fallback = core._build_sql_rule_based(state)
        fallback["sql_source"] = "local_fallback"
        logger.warning("crew_v2 task=sql strategy=local_fallback reason=%s intent=%s", exc, state.get("intent", ""))
        return fallback


def craft_answer_v2(state: WorkflowState) -> WorkflowState:
    if state.get("error"):
        return core.craft_answer(state)
    if not _llm_enabled():
        logger.warning("crew_v2 task=answer strategy=local_fallback reason=llm_disabled rows=%s", len(state.get("rows", [])))
        return core._build_local_answer(state)
    try:
        response = _run_crew_task(task_name="answer", state=state)
        logger.info("crew_v2 task=answer output_pydantic=MovieAnswerResponse status=accepted")
        return {
            "answer": response.answer,
            "answer_highlights": response.highlights,
            "is_answer_sufficient": response.is_answer_sufficient,
            "clarification_question": response.clarification_question,
            "follow_up_suggestions": response.follow_up_suggestions,
            "answer_source": "llm",
        }
    except Exception as exc:  # noqa: BLE001
        logger.warning("crew_v2 task=answer strategy=local_fallback reason=%s rows=%s", exc, len(state.get("rows", [])))
        return core._build_local_answer(state)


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
    logger.info("crew_v2 run_text_to_sql start action=%s thread_id=%s question=%s", action, thread_id, core._preview(question))
    payload: WorkflowState = {
        "action": "feedback" if action == "feedback" else "query",
        "question": question,
        "agent_framework": "crewai_v2",
    }
    if feedback_score is not None:
        payload["feedback_score"] = feedback_score
    if feedback_text:
        payload["feedback_text"] = feedback_text
    if feedback_target_question:
        payload["feedback_target_question"] = feedback_target_question
    if feedback_target_sql:
        payload["feedback_target_sql"] = feedback_target_sql

    state = _merge_with_memory(thread_id, payload)
    _merge_step(state, "route_action", core.route_action(state))
    if state.get("action") == "feedback":
        _merge_step(state, "ingest_feedback", core.ingest_feedback(state))
        _merge_step(state, "craft_answer_v2", craft_answer_v2(state))
        _remember(thread_id, state)
        return state

    _merge_step(state, "validate_input", core.validate_input(state))
    if not state.get("error"):
        _merge_step(state, "validate_domain", core.validate_domain(state))
    if not state.get("error"):
        _merge_step(state, "ingest_feedback", core.ingest_feedback(state))
    if not state.get("error"):
        _merge_step(state, "detect_intent_v2", detect_intent_v2(state))
    if not state.get("error"):
        _merge_step(state, "retrieve_schema_skills", core.retrieve_skills(state))
    if not state.get("error"):
        _merge_step(state, "build_sql_v2", build_sql_v2(state))
    if not state.get("error"):
        _merge_step(state, "validate_sql", core.validate_sql(state))
    if not state.get("error"):
        _merge_step(state, "execute_sql", core.execute_sql(state))

    _merge_step(state, "store_query_memory", core.store_query_memory(state))
    _merge_step(state, "craft_answer_v2", craft_answer_v2(state))
    state["agent_framework"] = "crewai_v2"
    _remember(thread_id, state)
    logger.info(
        "crew_v2 run_text_to_sql done action=%s thread_id=%s intent=%s sql_source=%s answer_source=%s rows=%s has_error=%s",
        state.get("action", action),
        thread_id,
        state.get("intent", ""),
        state.get("sql_source", "none"),
        state.get("answer_source", "none"),
        len(state.get("rows", [])),
        bool(state.get("error")),
    )
    return state


def get_memory_snapshot(thread_id: str) -> Dict[str, Any]:
    values = _V2_THREAD_MEMORY.get(thread_id, {})
    return {
        "thread_id": thread_id,
        "agent_framework": "crewai_v2",
        "query_count": len(values.get("query_history", [])),
        "feedback_count": len(values.get("feedback_history", [])),
        "last_intent": values.get("intent", ""),
        "preferred_limit": values.get("preferred_limit", 5),
    }


def reset_memory(thread_id: str) -> None:
    logger.info("crew_v2 reset_memory thread_id=%s", thread_id)
    _V2_THREAD_MEMORY.pop(thread_id, None)
