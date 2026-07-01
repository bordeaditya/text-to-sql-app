from __future__ import annotations

import os

from text_to_sql_app.crew_workflow import run_text_to_sql
from text_to_sql_app.llm_client import parse_json_payload


def run_without_external_llm(question: str, *, thread_id: str):
    from text_to_sql_app.llm_client import get_llm_client

    old_value = os.environ.get("MOVIE_SQL_USE_LLM")
    os.environ["MOVIE_SQL_USE_LLM"] = "off"
    get_llm_client.cache_clear()
    try:
        return run_text_to_sql(question, thread_id=thread_id)
    finally:
        if old_value is None:
            os.environ.pop("MOVIE_SQL_USE_LLM", None)
        else:
            os.environ["MOVIE_SQL_USE_LLM"] = old_value
        get_llm_client.cache_clear()


def test_parse_json_payload_repairs_colonless_object_response():
    payload = parse_json_payload(
        '{"intent","count_movies","sql","SELECT COUNT(*) AS total_movies FROM movies","params",[]}'
    )

    assert payload == {
        "intent": "count_movies",
        "sql": "SELECT COUNT(*) AS total_movies FROM movies",
        "params": [],
    }


CASES = [
    {
        "question": "Show me top 3 highest rated movies",
        "intent": "top_rated",
        "snippets": ["ORDER BY rating DESC", "LIMIT %s"],
        "min_rows": 3,
    },
    {
        "question": "Count all movies",
        "intent": "count_movies",
        "snippets": ["COUNT(*) AS total_movies"],
        "min_rows": 1,
    },
    {
        "question": "List movies after 2015",
        "intent": "movies_by_year",
        "snippets": ["release_year > %s"],
        "min_rows": 1,
    },
    {
        "question": "List movies before 2015",
        "intent": "movies_by_year",
        "snippets": ["release_year < %s"],
        "min_rows": 1,
    },
    {
        "question": "Show movies between 2010 and 2020",
        "intent": "movies_by_year",
        "snippets": ["release_year BETWEEN %s AND %s"],
        "min_rows": 1,
    },
    {
        "question": "Show romance movies",
        "intent": "movies_by_genre",
        "snippets": ["lower(genre) = %s"],
        "min_rows": 1,
    },
    {
        "question": "Sci-fi which is the top in gross worth",
        "intent": "movies_by_genre",
        "snippets": ["lower(genre) = %s", "ORDER BY box_office_million_usd DESC", "LIMIT %s"],
        "min_rows": 1,
    },
    {
        "question": "Movies directed by Christopher Nolan",
        "intent": "movies_by_director",
        "snippets": ["director = %s"],
        "min_rows": 1,
    },
    {
        "question": "Movies starring Tom Cruise",
        "intent": "movies_by_actor",
        "snippets": ["JOIN actors", "actors.name = %s"],
        "min_rows": 1,
    },
    {
        "question": "Show cast of Inception",
        "intent": "cast_for_movie",
        "snippets": ["JOIN movie_cast", "WHERE movies.title = %s"],
        "min_rows": 1,
    },
    {
        "question": "Movies starring Tom Cruise directed by Joseph Kosinski",
        "intent": "movies_by_actor_and_director",
        "snippets": ["actors.name = %s", "movies.director = %s"],
        "min_rows": 1,
    },
    {
        "question": "List movies from Warner Bros. studio",
        "intent": "movies_by_studio",
        "snippets": ["JOIN studios", "studios.name = %s"],
        "min_rows": 1,
    },
    {
        "question": "All the movies and their actors, where movie rating is between 7 to 9",
        "intent": "movies_and_actors_by_rating",
        "snippets": ["movies.rating >= %s", "movies.rating <= %s", "JOIN actors"],
        "min_rows": 1,
    },
    {
        "question": "All the movies and their actors, where movie rating is above 8 but not more than 9",
        "intent": "movies_and_actors_by_rating",
        "snippets": ["movies.rating > %s", "movies.rating <= %s", "JOIN actors"],
        "min_rows": 1,
    },
    {
        "question": (
            "All the movies, box office million usd and their actors, where movie rating is "
            "between 7 to 9.2 and Filter movies which are box office more than 700 M USD"
        ),
        "intent": "movies_and_actors_by_rating",
        "snippets": [
            "movies.box_office_million_usd",
            "movies.rating >= %s",
            "movies.rating <= %s",
            "movies.box_office_million_usd > %s",
        ],
        "min_rows": 1,
    },
    {
        "question": "give me all the actors, movie name and worth who were acted in movies worth 600 M",
        "intent": "movies_and_actors_by_rating",
        "snippets": [
            "movies.box_office_million_usd",
            "JOIN actors",
            "movies.box_office_million_usd >= %s",
        ],
        "min_rows": 1,
    },
    {
        "question": "give me all the actors, movie name and worth who were acted in movies",
        "intent": "movies_and_actors_by_rating",
        "snippets": [
            "movies.box_office_million_usd",
            "JOIN actors",
        ],
        "min_rows": 1,
    },
    {
        "question": "show movie revenue and actors for movies revenue over 700 M",
        "intent": "movies_and_actors_by_rating",
        "snippets": [
            "movies.box_office_million_usd",
            "JOIN actors",
            "movies.box_office_million_usd > %s",
        ],
        "min_rows": 1,
    },
    {
        "question": "show actors and movie gross for movies gross 600 M",
        "intent": "movies_and_actors_by_rating",
        "snippets": [
            "movies.box_office_million_usd",
            "JOIN actors",
            "movies.box_office_million_usd >= %s",
        ],
        "min_rows": 1,
    },
    {
        "question": "Movies with box office less than 500 million USD",
        "intent": "movies_by_box_office",
        "snippets": ["box_office_million_usd < %s"],
        "min_rows": 1,
    },
    {
        "question": "Movies where rating is at least 8.5",
        "intent": "movies_by_rating",
        "snippets": ["rating >= %s"],
        "min_rows": 1,
    },
    {
        "question": "Top 3 box office movies",
        "intent": "movies_by_box_office",
        "snippets": ["ORDER BY box_office_million_usd DESC", "LIMIT %s"],
        "min_rows": 3,
    },
    {
        "question": "Count action movies",
        "intent": "count_movies",
        "snippets": ["COUNT(*) AS total_movies", "WHERE lower(genre) = %s"],
        "min_rows": 1,
    },
    {
        "question": "Count actors",
        "intent": "count_actors",
        "snippets": ["COUNT(*) AS total_actors", "FROM actors"],
        "min_rows": 1,
    },
    {
        "question": "Can you find out total number of movie actors in the system",
        "intent": "count_actors",
        "snippets": ["COUNT(*) AS total_actors", "FROM actors"],
        "min_rows": 1,
    },
    {
        "question": "Studios in USA",
        "intent": "list_studios",
        "snippets": ["FROM studios", "WHERE hq_country = %s"],
        "min_rows": 1,
    },
    {
        "question": "Actors born after 1970",
        "intent": "actors_by_birth_year",
        "snippets": ["FROM actors", "birth_year > %s"],
        "min_rows": 1,
    },
    {
        "question": "actors who born after 1970 and acted in a movie with worth 1 Billion",
        "intent": "actors_by_birth_year_and_movie_filters",
        "snippets": [
            "actors.birth_year > %s",
            "JOIN movie_cast",
            "JOIN movies",
            "movies.box_office_million_usd >= %s",
        ],
        "min_rows": 1,
    },
    {
        "question": "Show all movie cast",
        "intent": "cast_for_movie",
        "snippets": ["JOIN movie_cast", "JOIN actors"],
        "min_rows": 1,
    },
    {
        "question": "Show all movies actors and studios",
        "intent": "movies_actors_and_studios",
        "snippets": ["JOIN movie_cast", "JOIN movie_studios", "JOIN studios"],
        "min_rows": 1,
    },
    {
        "question": "Who acted in Parasite",
        "intent": "cast_for_movie",
        "snippets": ["WHERE movies.title = %s"],
        "min_rows": 1,
    },
]


def test_sql_generation_cases():
    failures = []

    for index, case in enumerate(CASES, 1):
        result = run_without_external_llm(case["question"], thread_id=f"pytest-sql-generation-{index}")
        sql = result.get("sql") or ""
        rows = result.get("rows", [])

        if result.get("intent") != case["intent"]:
            failures.append(f"{case['question']}: expected intent {case['intent']}, got {result.get('intent')}")

        for snippet in case["snippets"]:
            if snippet not in sql:
                failures.append(f"{case['question']}: missing SQL snippet {snippet!r}")

        if result.get("error"):
            failures.append(f"{case['question']}: query error {result['error']}")

        if len(rows) < case["min_rows"]:
            failures.append(f"{case['question']}: expected at least {case['min_rows']} row(s), got {len(rows)}")

    assert not failures, "\n".join(failures)


def test_unrelated_question_does_not_generate_sql():
    questions = [
        "what is my name",
        "what is your birth year",
        "I want to see your name",
        "your name",
    ]

    for index, question in enumerate(questions, 1):
        result = run_without_external_llm(question, thread_id=f"pytest-unrelated-question-{index}")

        assert result.get("error")
        assert result.get("sql") is None
        assert "movie database" in result["answer"]


def test_llm_sql_generation_path_is_used(monkeypatch):
    from text_to_sql_app import crew_workflow as graph_module

    class FakeLLMClient:
        def complete_json(self, *, system_prompt: str, user_prompt: str):
            if "You classify natural-language questions" in system_prompt:
                assert "Rule-based intent hint:" in user_prompt
                return {"intent": "count_actors", "confidence": 0.97}

            if "answer: an engaging" in system_prompt:
                assert "Total returned rows:" in user_prompt
                return {"answer": "Actor count fact: the result contains 1 aggregate row.", "highlights": ["1 aggregate row"]}

            assert "Available PostgreSQL tables" in user_prompt
            assert "Skill: movie_people" in user_prompt
            assert "Return only a JSON object" in system_prompt
            assert "Pydantic JSON schema" in system_prompt
            assert '"additionalProperties": false' in system_prompt
            return {
                "intent": "count_actors",
                "sql": "SELECT COUNT(*) AS total_actors\nFROM actors",
                "params": [],
            }

    monkeypatch.setattr(graph_module, "get_llm_client", lambda: FakeLLMClient())

    result = run_text_to_sql("Count actors", thread_id="pytest-llm-sql-generation")

    assert result["intent"] == "count_actors"
    assert result["intent_source"] == "llm"
    assert result["sql_source"] == "llm"
    assert result["answer_source"] == "llm"
    assert result["sql"] == "SELECT COUNT(*) AS total_actors\nFROM actors"
    assert result["rows"][0]["total_actors"] >= 1


def test_llm_intent_detection_path_is_used(monkeypatch):
    from text_to_sql_app import crew_workflow as graph_module

    class FakeLLMClient:
        provider = "fake"
        model = "fake-model"

        def complete_json(self, *, system_prompt: str, user_prompt: str):
            if "You classify natural-language questions" in system_prompt:
                assert "total number of movie actors" in user_prompt
                return {"intent": "count_actors", "confidence": 0.99}

            if "answer: an engaging" in system_prompt:
                return {"answer": "The system has actors counted in one result row.", "highlights": ["actors"]}

            return {
                "intent": "count_actors",
                "sql": "SELECT COUNT(*) AS total_actors\nFROM actors",
                "params": [],
            }

    monkeypatch.setattr(graph_module, "get_llm_client", lambda: FakeLLMClient())

    result = run_text_to_sql(
        "Can you find out total number of movie actors in the system",
        thread_id="pytest-llm-intent-detection",
    )

    assert result["intent"] == "count_actors"
    assert result["intent_source"] == "llm"
    assert result["sql_source"] == "llm"
    assert result["rows"][0]["total_actors"] >= 1


def test_llm_answer_generation_uses_database_rows(monkeypatch):
    from text_to_sql_app import crew_workflow as graph_module

    class FakeLLMClient:
        provider = "fake"
        model = "fake-model"

        def complete_json(self, *, system_prompt: str, user_prompt: str):
            if "You classify natural-language questions" in system_prompt:
                return {"intent": "count_actors", "confidence": 0.97}

            if "answer: an engaging" in system_prompt:
                assert "Returned columns:" in user_prompt
                assert "total_actors" in user_prompt
                return {
                    "answer": "Movie-data fact: the database currently has at least one actor.",
                    "highlights": ["at least one actor"],
                }

            return {
                "intent": "count_actors",
                "sql": "SELECT COUNT(*) AS total_actors\nFROM actors",
                "params": [],
            }

    monkeypatch.setattr(graph_module, "get_llm_client", lambda: FakeLLMClient())

    result = run_text_to_sql("Count actors", thread_id="pytest-llm-answer-generation")

    assert result["sql_source"] == "llm"
    assert result["answer_source"] == "llm"
    assert result["answer"] == "Movie-data fact: the database currently has at least one actor."
    assert result["answer_highlights"] == ["at least one actor"]
    assert result["rows"][0]["total_actors"] >= 1


def test_llm_answer_can_request_clarification(monkeypatch):
    from text_to_sql_app import crew_workflow as graph_module

    class FakeLLMClient:
        provider = "fake"
        model = "fake-model"

        def complete_json(self, *, system_prompt: str, user_prompt: str):
            if "You classify natural-language questions" in system_prompt:
                return {"intent": "movies_by_actor", "confidence": 0.85}

            if "answer: an engaging" in system_prompt:
                return {
                    "answer": "The rows list actors, but they do not identify which actor comparison you want.",
                    "highlights": ["actors"],
                    "is_answer_sufficient": False,
                    "clarification_question": "Which actor, movie, or comparison should I narrow this to?",
                    "follow_up_suggestions": ["Filter by movie", "Compare by box office"],
                }

            return {
                "intent": "movies_by_actor",
                "sql": (
                    "SELECT actors.name AS actor, movies.title AS movie, movie_cast.role "
                    "FROM movie_cast "
                    "JOIN actors ON actors.id = movie_cast.actor_id "
                    "JOIN movies ON movies.id = movie_cast.movie_id "
                    "ORDER BY actors.name ASC "
                    "LIMIT 10"
                ),
                "params": [],
            }

    monkeypatch.setattr(graph_module, "get_llm_client", lambda: FakeLLMClient())

    result = run_text_to_sql("Show actors", thread_id="pytest-llm-clarification")

    assert result["answer_source"] == "llm"
    assert result["is_answer_sufficient"] is False
    assert result["clarification_question"] == "Which actor, movie, or comparison should I narrow this to?"
    assert result["follow_up_suggestions"] == ["Filter by movie", "Compare by box office"]


def test_llm_genre_filter_is_case_insensitive(monkeypatch):
    from text_to_sql_app import crew_workflow as graph_module

    class FakeLLMClient:
        provider = "fake"
        model = "fake-model"

        def complete_json(self, *, system_prompt: str, user_prompt: str):
            if "You classify natural-language questions" in system_prompt:
                return {"intent": "movies_by_genre", "confidence": 0.91}

            if "answer: an engaging" in system_prompt:
                return {
                    "answer": "Sci-Fi has a top grossing result.",
                    "highlights": ["Sci-Fi"],
                }

            return {
                "intent": "movies_by_genre",
                "sql": (
                    "SELECT movies.title, movies.box_office_million_usd "
                    "FROM movies "
                    "WHERE movies.genre = %s "
                    "ORDER BY movies.box_office_million_usd DESC "
                    "LIMIT 5"
                ),
                "params": ["Sci-fi"],
            }

    monkeypatch.setattr(graph_module, "get_llm_client", lambda: FakeLLMClient())

    result = run_text_to_sql("Sci-fi which is the top in gross worth", thread_id="pytest-llm-genre-normalized")

    assert result["sql_source"] == "llm"
    assert "lower(movies.genre) = %s" in result["sql"]
    assert result["params"] == ["sci-fi"]
    assert len(result["rows"]) >= 1


def test_llm_worth_query_normalizes_plain_value_to_minimum(monkeypatch):
    from text_to_sql_app import crew_workflow as graph_module

    class FakeLLMClient:
        provider = "fake"
        model = "fake-model"

        def complete_json(self, *, system_prompt: str, user_prompt: str):
            if "You classify natural-language questions" in system_prompt:
                return {"intent": "movies_and_actors_by_rating", "confidence": 0.9}

            if "answer: an engaging" in system_prompt:
                return {"answer": "Worth filtering returned matching actor/movie rows.", "highlights": ["Worth"]}

            assert "Skill: movie_box_office" in user_prompt
            assert "worth 600 M" in user_prompt
            return {
                "intent": "movies_and_actors_by_rating",
                "sql": (
                    "SELECT actors.name, movies.title, movies.box_office_million_usd "
                    "FROM movies "
                    "JOIN movie_cast ON movies.id = movie_cast.movie_id "
                    "JOIN actors ON actors.id = movie_cast.actor_id "
                    "WHERE movies.box_office_million_usd = %s"
                ),
                "params": [600],
            }

    monkeypatch.setattr(graph_module, "get_llm_client", lambda: FakeLLMClient())

    result = run_text_to_sql(
        "give me all the actors, movie name and worth who were acted in movies worth 600 M",
        thread_id="pytest-llm-worth-normalized",
    )

    assert result["sql_source"] == "llm"
    assert "movies.box_office_million_usd >= %s" in result["sql"]
    assert len(result["rows"]) >= 1


def test_llm_parser_repairs_common_model_json_issues():
    payload = parse_json_payload(
        """
        Here is the JSON:
        ```json
        {
          "intent": "actors_by_birth_year_and_movie_filters",
          "sql": "SELECT actors.name,
movies.title
FROM actors
JOIN movie_cast ON actors.id = movie_cast.actor_id",
          "params": [1970, 1000],
        }
        ```
        """
    )

    assert payload["intent"] == "actors_by_birth_year_and_movie_filters"
    assert "SELECT actors.name" in payload["sql"]
    assert payload["params"] == [1970, 1000]


def test_llm_pydantic_validation_rejects_extra_keys(monkeypatch):
    from text_to_sql_app import crew_workflow as graph_module

    class FakeLLMClient:
        provider = "fake"
        model = "fake-model"

        def complete_json(self, *, system_prompt: str, user_prompt: str):
            return {
                "intent": "count_actors",
                "sql": "SELECT COUNT(*) AS total_actors\nFROM actors",
                "params": [],
                "explanation": "extra keys are not allowed",
            }

    monkeypatch.setattr(graph_module, "get_llm_client", lambda: FakeLLMClient())

    result = run_text_to_sql("Count actors", thread_id="pytest-llm-pydantic-extra-key")

    assert result["sql_source"] == "local_fallback"
    assert result["rows"][0]["total_actors"] >= 1


def test_crewai_flow_can_be_instantiated_and_kicked_off_without_external_llm():
    from text_to_sql_app.crew_workflow import MovieTextToSQLFlow
    from text_to_sql_app.llm_client import get_llm_client

    old_value = os.environ.get("MOVIE_SQL_USE_LLM")
    os.environ["MOVIE_SQL_USE_LLM"] = "off"
    get_llm_client.cache_clear()
    try:
        flow = MovieTextToSQLFlow(
            initial_state={
                "action": "query",
                "question": "Count actors",
                "query_history": [],
                "feedback_history": [],
                "preferred_limit": 5,
            },
            suppress_flow_events=True,
            tracing=False,
        )
        result = flow.kickoff()
    finally:
        if old_value is None:
            os.environ.pop("MOVIE_SQL_USE_LLM", None)
        else:
            os.environ["MOVIE_SQL_USE_LLM"] = old_value
        get_llm_client.cache_clear()

    assert result["intent"] == "count_actors"
    assert result["sql_source"] == "local_fallback"
    assert result["rows"][0]["total_actors"] >= 1


def test_sql_validation_blocks_non_select_sql():
    from text_to_sql_app.crew_workflow import execute_sql, validate_sql

    state = {"sql": "DELETE FROM movies", "params": [], "sql_source": "test"}

    validation = validate_sql(state)
    execution = execute_sql(state)

    assert validation["error"] == "Only SELECT queries are allowed in this app."
    assert execution["error"] == "Only SELECT queries are allowed in this app."


def test_memory_snapshot_tracks_query_and_feedback():
    thread_id = "pytest-flow-memory"

    run_without_external_llm("Count actors", thread_id=thread_id)
    run_text_to_sql(
        "",
        thread_id=thread_id,
        action="feedback",
        feedback_score=4,
        feedback_text="Useful answer",
        feedback_target_question="Count actors",
        feedback_target_sql="SELECT COUNT(*) AS total_actors FROM actors",
    )

    from text_to_sql_app.crew_workflow import get_memory_snapshot

    snapshot = get_memory_snapshot(thread_id)

    assert snapshot["query_count"] >= 1
    assert snapshot["feedback_count"] >= 1
    assert snapshot["last_intent"] == "count_actors"


def test_new_imdb_column_skills_are_retrieved_for_natural_language():
    from text_to_sql_app.skill_loader import retrieve_skills_for_question

    cases = {
        "English PG-13 movies from USA": "movie_release_details",
        "top 5 most expensive movies by production budget": "movie_budget",
        "longest movies with more than 500 reviews": "movie_runtime_reviews",
        "actors with highest fb likes": "movie_social_metrics",
    }

    for question, expected_skill in cases.items():
        skill_names = {skill["name"] for skill in retrieve_skills_for_question(question, always_include=["movie_identity"])}

        assert expected_skill in skill_names


def test_follow_up_sql_generation_receives_recent_query_history(monkeypatch):
    from text_to_sql_app import crew_workflow as graph_module

    thread_id = "pytest-follow-up-context"
    graph_module.reset_memory(thread_id)

    class FakeLLMClient:
        provider = "fake"
        model = "fake-model"

        def complete_json(self, *, system_prompt: str, user_prompt: str):
            if "You classify natural-language questions" in system_prompt:
                assert "Recent query history JSON:" in user_prompt
                return {"intent": "count_movies", "confidence": 0.97}

            if "answer: an engaging" in system_prompt:
                return {"answer": "The count query returned one aggregate result.", "highlights": ["count"]}

            assert "Recent query history JSON:" in user_prompt

            if "User question: tell me number of movies present" in user_prompt:
                return {
                    "intent": "count_movies",
                    "sql": "SELECT COUNT(*) AS total_movies FROM movies",
                    "params": [],
                }
            if "User question: how many out of those movies are action movies" in user_prompt:
                return {
                    "intent": "count_movies",
                    "sql": "SELECT COUNT(*) AS total_movies FROM movies WHERE lower(genre) = %s",
                    "params": ["action"],
                }

            assert "User question: From those 902 movies" in user_prompt
            assert "lower(genre) = %s" in user_prompt
            assert '"params": [\n      "action"\n    ]' in user_prompt
            return {
                "intent": "count_movies",
                "sql": (
                    "SELECT COUNT(*) AS total_movies "
                    "FROM movies "
                    "WHERE lower(genre) = %s AND lower(color_bw) = %s"
                ),
                "params": ["action", "color"],
            }

    monkeypatch.setattr(graph_module, "get_llm_client", lambda: FakeLLMClient())

    run_text_to_sql("tell me number of movies present in the database", thread_id=thread_id)
    second = run_text_to_sql("how many out of those movies are action movies ?", thread_id=thread_id)
    third = run_text_to_sql("From those 902 movies, how many are color movies ?", thread_id=thread_id)

    assert second["params"] == ["action"]
    assert third["sql_source"] == "llm"
    assert "lower(genre) = %s AND lower(color_bw) = %s" in third["sql"]
    assert third["params"] == ["action", "color"]
    assert third["rows"][0]["total_movies"] <= second["rows"][0]["total_movies"]


def test_local_fallback_carries_movie_filters_for_follow_up_counts():
    from text_to_sql_app import crew_workflow as graph_module

    thread_id = "pytest-follow-up-local-fallback"
    graph_module.reset_memory(thread_id)

    second = run_without_external_llm("how many action movies are present ?", thread_id=thread_id)
    third = run_without_external_llm("From those 902 movies, how many are color movies ?", thread_id=thread_id)

    assert second["params"] == ["action"]
    assert third["sql_source"] == "local_fallback"
    assert "lower(genre) = %s AND lower(color_bw) = %s" in third["sql"]
    assert third["params"] == ["action", "color"]
    assert third["rows"][0]["total_movies"] <= second["rows"][0]["total_movies"]


def test_actor_name_follow_up_reuses_previous_actor_count_filters():
    from text_to_sql_app import crew_workflow as graph_module

    thread_id = "pytest-actor-name-follow-up"
    graph_module.reset_memory(thread_id)

    run_without_external_llm("Can you tell me number of movies in the database ?", thread_id=thread_id)
    drama_count = run_without_external_llm("how many out of those above are drama movies ?", thread_id=thread_id)
    actor_count = run_without_external_llm(
        "And how many of those where actors who born after 1980 were present ?",
        thread_id=thread_id,
    )
    actor_names = run_without_external_llm("what is the name of that actor ?", thread_id=thread_id)

    assert drama_count["params"] == ["drama"]
    assert actor_count["sql_source"] == "local_fallback"
    assert "COUNT(DISTINCT actors.id)" in actor_count["sql"]
    assert "lower(movies.genre) = %s" in actor_count["sql"]
    assert "actors.birth_year > %s" in actor_count["sql"]
    assert actor_count["params"] == ["drama", 1980]
    assert actor_names["sql_source"] == "local_fallback"
    assert "SELECT DISTINCT actors.name AS actor" in actor_names["sql"]
    assert "lower(movies.genre) = %s" in actor_names["sql"]
    assert "actors.birth_year > %s" in actor_names["sql"]
    assert actor_names["params"] == ["drama", 1980]
    assert not actor_names.get("error")
    assert actor_names["rows"]
    assert "actor" in actor_names["rows"][0]


def test_crewai_v2_actor_name_follow_up_uses_llm_before_fallback(monkeypatch):
    from text_to_sql_app import crew_v2_workflow as workflow
    from text_to_sql_app.llm_schema import MovieSQLResponse

    calls = []

    def fake_run_crew_task(*, task_name: str, state: dict):
        calls.append((task_name, state["question"]))
        assert task_name == "sql"
        return MovieSQLResponse(
            intent="actors_by_birth_year",
            sql=(
                "SELECT DISTINCT actors.name AS actor, actors.birth_year "
                "FROM actors "
                "JOIN movie_cast ON actors.id = movie_cast.actor_id "
                "JOIN movies ON movies.id = movie_cast.movie_id "
                "WHERE lower(movies.genre) = %s AND actors.birth_year > %s "
                "ORDER BY actors.name ASC"
            ),
            params=["drama", 1980],
        )

    state = {
        "question": "what is the name of that actor ?",
        "intent": "movies_by_actor",
        "query_history": [
            {
                "question": "And how many of those where actors who born after 1980 were present ?",
                "intent": "count_actors",
                "sql": (
                    "SELECT COUNT(DISTINCT actors.id) AS total_actors "
                    "FROM actors "
                    "JOIN movie_cast ON actors.id = movie_cast.actor_id "
                    "JOIN movies ON movies.id = movie_cast.movie_id "
                    "WHERE lower(movies.genre) = %s AND actors.birth_year > %s"
                ),
                "params": ["drama", 1980],
                "rows_count": 1,
                "error": "",
            }
        ],
    }

    monkeypatch.setattr(workflow, "_llm_enabled", lambda: True)
    monkeypatch.setattr(workflow, "_run_crew_task", fake_run_crew_task)

    result = workflow.build_sql_v2(state)

    assert calls == [("sql", "what is the name of that actor ?")]
    assert result["sql_source"] == "llm"
    assert "SELECT DISTINCT actors.name AS actor" in result["sql"]
    assert result["params"] == ["drama", 1980]


def test_app_dispatch_can_run_google_adk_backend_without_external_llm():
    from text_to_sql_app.app_workflow import get_memory_snapshot, reset_memory, run_text_to_sql
    from text_to_sql_app.llm_client import get_llm_client

    old_framework = os.environ.get("MOVIE_SQL_AGENT_FRAMEWORK")
    old_llm = os.environ.get("MOVIE_SQL_USE_LLM")
    os.environ["MOVIE_SQL_AGENT_FRAMEWORK"] = "google_adk"
    os.environ["MOVIE_SQL_USE_LLM"] = "off"
    get_llm_client.cache_clear()
    thread_id = "pytest-google-adk-dispatch"
    try:
        reset_memory(thread_id)
        result = run_text_to_sql("Count all movies", thread_id=thread_id)
        snapshot = get_memory_snapshot(thread_id)
    finally:
        if old_framework is None:
            os.environ.pop("MOVIE_SQL_AGENT_FRAMEWORK", None)
        else:
            os.environ["MOVIE_SQL_AGENT_FRAMEWORK"] = old_framework
        if old_llm is None:
            os.environ.pop("MOVIE_SQL_USE_LLM", None)
        else:
            os.environ["MOVIE_SQL_USE_LLM"] = old_llm
        get_llm_client.cache_clear()

    assert result["agent_framework"] == "google_adk"
    assert result["agent_framework_display"] == "Google ADK"
    assert result["sql_source"] == "local_fallback"
    assert result["rows"][0]["total_movies"] >= 1
    assert snapshot["agent_framework"] == "google_adk"
    assert snapshot["query_count"] == 1


def test_agent_config_normalizes_framework_aliases():
    from text_to_sql_app.agent_config import framework_display_name, normalize_agent_framework

    assert normalize_agent_framework("") == "crewai_v2"
    assert normalize_agent_framework("cewai") == "crewai"
    assert normalize_agent_framework("v2") == "crewai_v2"
    assert normalize_agent_framework("google-adk") == "google_adk"
    assert framework_display_name("crewai_v2") == "Crew AI V2"
    assert framework_display_name("google_adk") == "Google ADK"


def test_llm_provider_defaults_to_openrouter():
    from text_to_sql_app.config import normalize_provider

    assert normalize_provider("") == "openrouter"
    assert normalize_provider("openrouter") == "openrouter"
    assert normalize_provider("openrouter-openai") == "openrouter"
    assert normalize_provider("openai") == "openrouter"


def test_google_adk_root_agent_exposes_text_to_sql_tools():
    from text_to_sql_app.google_adk_workflow import _adk_function_tools, build_google_adk_team_for_inspection

    tool_names = {getattr(tool, "name", "") for tool in _adk_function_tools()}
    agent_team = build_google_adk_team_for_inspection()
    root_agent = agent_team["root"]
    sub_agent_names = {agent.name for agent in getattr(root_agent, "sub_agents", [])}

    assert {
        "route_action_tool",
        "validate_input_tool",
        "validate_domain_tool",
        "classify_intent_tool",
        "retrieve_schema_skills_tool",
        "generate_sql_tool",
        "validate_sql_tool",
        "execute_sql_tool",
        "store_query_memory_tool",
        "summarize_answer_tool",
    }.issubset(tool_names)
    assert root_agent.name == "movie_text_to_sql_adk_root"
    assert sub_agent_names == {
        "movie_intent_analyst",
        "postgresql_query_engineer",
        "movie_data_storyteller",
    }


def test_google_adk_agents_and_tasks_are_config_driven():
    from text_to_sql_app.google_adk_workflow import (
        build_google_adk_team_for_inspection,
        load_google_adk_agent_config,
        load_google_adk_task_config,
    )

    agent_config = load_google_adk_agent_config()
    task_config = load_google_adk_task_config()
    agent_team = build_google_adk_team_for_inspection()
    root_agent = agent_team["root"]

    assert agent_config["root"]["name"] == "movie_text_to_sql_adk_root"
    assert agent_config["intent"]["name"] == "movie_intent_analyst"
    assert task_config["intent"]["guardrail"] == "pydantic_response"
    assert task_config["sql"]["guardrail"] == "sql_select_response"
    assert task_config["execute_sql"]["guardrail"] == "deterministic_python_select_only"
    assert "Assigned ADK tasks" in root_agent.instruction
    assert "validate_sql_tool" in root_agent.instruction
    assert len(getattr(root_agent, "sub_agents", [])) == 3


def test_app_dispatch_can_run_crewai_v2_backend_without_external_llm():
    from text_to_sql_app.app_workflow import get_memory_snapshot, reset_memory, run_text_to_sql
    from text_to_sql_app.llm_client import get_llm_client

    old_framework = os.environ.get("MOVIE_SQL_AGENT_FRAMEWORK")
    old_llm = os.environ.get("MOVIE_SQL_USE_LLM")
    os.environ["MOVIE_SQL_AGENT_FRAMEWORK"] = "crewai_v2"
    os.environ["MOVIE_SQL_USE_LLM"] = "off"
    get_llm_client.cache_clear()
    thread_id = "pytest-crewai-v2-dispatch"
    try:
        reset_memory(thread_id)
        result = run_text_to_sql("Count all movies", thread_id=thread_id)
        snapshot = get_memory_snapshot(thread_id)
    finally:
        if old_framework is None:
            os.environ.pop("MOVIE_SQL_AGENT_FRAMEWORK", None)
        else:
            os.environ["MOVIE_SQL_AGENT_FRAMEWORK"] = old_framework
        if old_llm is None:
            os.environ.pop("MOVIE_SQL_USE_LLM", None)
        else:
            os.environ["MOVIE_SQL_USE_LLM"] = old_llm
        get_llm_client.cache_clear()

    assert result["agent_framework"] == "crewai_v2"
    assert result["agent_framework_display"] == "Crew AI V2"
    assert result["sql_source"] == "local_fallback"
    assert result["rows"][0]["total_movies"] >= 1
    assert snapshot["agent_framework"] == "crewai_v2"
    assert snapshot["query_count"] == 1


def test_crewai_v2_tasks_define_output_pydantic_and_guardrails():
    from text_to_sql_app.crew_v2_workflow import (
        build_crew_v2_for_inspection,
        load_crew_v2_agent_config,
        load_crew_v2_task_config,
    )
    from text_to_sql_app.llm_schema import MovieAnswerResponse, MovieIntentResponse, MovieSQLResponse

    agent_config = load_crew_v2_agent_config()
    task_config = load_crew_v2_task_config()
    crew = build_crew_v2_for_inspection(
        {
            "question": "Count all movies",
            "intent": "count_movies",
            "query_history": [],
            "feedback_history": [],
            "rows": [{"total_movies": 1}],
            "columns": ["total_movies"],
            "sql": "SELECT COUNT(*) AS total_movies FROM movies",
            "sql_source": "test",
        }
    )
    tasks = crew.tasks

    assert [task.output_pydantic for task in tasks] == [
        MovieIntentResponse,
        MovieSQLResponse,
        MovieAnswerResponse,
    ]
    assert all(task.guardrail is not None for task in tasks)
    assert agent_config["intent"]["role"] == "Movie intent analyst V2"
    assert agent_config["sql"]["role"] == "PostgreSQL query engineer V2"
    assert agent_config["answer"]["role"] == "Movie data storyteller V2"
    assert task_config["intent"]["expected_output"] == "A MovieIntentResponse object."
    assert task_config["sql"]["output_pydantic"] == "MovieSQLResponse"
    assert task_config["answer"]["guardrail_max_retries"] == 2
    assert [task.expected_output for task in tasks] == [
        task_config["intent"]["expected_output"],
        task_config["sql"]["expected_output"],
        task_config["answer"]["expected_output"],
    ]
    assert len(crew.agents) == 3
    assert len(crew.tasks) == 3
    assert crew.memory is not False
    assert crew._memory.llm.startswith("openrouter/")
    assert type(crew._memory.embedder).__name__ == "LocalCrewMemoryEmbeddingFunction"
    assert crew.verbose is True
    assert crew.before_kickoff_callbacks
    assert crew.after_kickoff_callbacks
    assert all(agent.guardrail is not None for agent in crew.agents)
