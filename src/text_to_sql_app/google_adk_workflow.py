from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, Optional

import yaml

from text_to_sql_app.crews.movie_sql_v1 import movie_sql_crew as core
from text_to_sql_app.agent_config import load_agent_settings
from text_to_sql_app.env_config import PROJECT_ROOT
from text_to_sql_app.logging_config import get_logger

logger = get_logger(__name__)

WorkflowState = core.WorkflowState

_ADK_THREAD_MEMORY: Dict[str, WorkflowState] = {}
GOOGLE_ADK_AGENT_CONFIG_FILE = PROJECT_ROOT / "config" / "google_adk_agents.yaml"
GOOGLE_ADK_TASK_CONFIG_FILE = PROJECT_ROOT / "config" / "google_adk_tasks.yaml"

_DEFAULT_AGENT_CONFIG: dict[str, dict[str, Any]] = {
    "root": {
        "name": "movie_text_to_sql_adk_root",
        "description": "Coordinates movie Text-to-SQL intent, SQL, execution, memory, and answer tools.",
        "instruction": "Use the configured ADK task tools in safe order and never execute SQL before validation.",
    },
    "intent": {
        "name": "movie_intent_analyst",
        "description": "Classifies movie Text-to-SQL questions into supported intents.",
        "instruction": "Use classify_intent_tool with schema, skills, and recent query history.",
    },
    "sql": {
        "name": "postgresql_query_engineer",
        "description": "Generates safe PostgreSQL SELECT statements for the movie schema.",
        "instruction": "Use retrieve_schema_skills_tool and generate_sql_tool, then validate_sql_tool before execution.",
    },
    "answer": {
        "name": "movie_data_storyteller",
        "description": "Turns SQL result rows into concise movie facts.",
        "instruction": "Use summarize_answer_tool after execute_sql_tool returns rows.",
    },
}

_DEFAULT_TASK_CONFIG: dict[str, dict[str, Any]] = {
    "route_action": {
        "owner": "root",
        "tools": ["route_action_tool"],
        "expected_output": "A workflow state action of query or feedback.",
        "guardrail": "deterministic_python",
    },
    "validate_input": {
        "owner": "root",
        "tools": ["validate_input_tool"],
        "expected_output": "Accepted input or a user-facing validation error.",
        "guardrail": "deterministic_python",
    },
    "validate_domain": {
        "owner": "root",
        "tools": ["validate_domain_tool"],
        "expected_output": "Accepted movie-domain question or a domain rejection.",
        "guardrail": "deterministic_python",
    },
    "ingest_feedback": {
        "owner": "root",
        "tools": ["ingest_feedback_tool"],
        "expected_output": "Updated feedback preferences and memory state.",
        "guardrail": "deterministic_python",
    },
    "intent": {
        "owner": "intent",
        "tools": ["classify_intent_tool"],
        "expected_output": "A MovieIntentResponse-compatible intent classification.",
        "guardrail": "pydantic_response",
    },
    "retrieve_schema_skills": {
        "owner": "sql",
        "tools": ["retrieve_schema_skills_tool"],
        "expected_output": "Relevant schema and skill context for SQL generation.",
        "guardrail": "deterministic_python",
    },
    "sql": {
        "owner": "sql",
        "tools": ["generate_sql_tool", "validate_sql_tool"],
        "expected_output": "A MovieSQLResponse-compatible parameterized SELECT query.",
        "guardrail": "sql_select_response",
    },
    "execute_sql": {
        "owner": "root",
        "tools": ["execute_sql_tool"],
        "expected_output": "PostgreSQL result rows and column names.",
        "guardrail": "deterministic_python_select_only",
    },
    "store_query_memory": {
        "owner": "root",
        "tools": ["store_query_memory_tool"],
        "expected_output": "Updated query memory for the active thread.",
        "guardrail": "deterministic_python",
    },
    "answer": {
        "owner": "answer",
        "tools": ["summarize_answer_tool"],
        "expected_output": "A MovieAnswerResponse-compatible answer grounded in result rows.",
        "guardrail": "pydantic_response",
    },
}


def _as_mapping(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


@lru_cache(maxsize=1)
def load_google_adk_agent_config() -> dict[str, dict[str, Any]]:
    if not GOOGLE_ADK_AGENT_CONFIG_FILE.exists():
        logger.warning("adk agent config missing path=%s; using defaults", GOOGLE_ADK_AGENT_CONFIG_FILE)
        return dict(_DEFAULT_AGENT_CONFIG)

    with GOOGLE_ADK_AGENT_CONFIG_FILE.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}

    agents = _as_mapping(loaded).get("agents", {})
    if not isinstance(agents, dict):
        logger.warning("adk agent config invalid path=%s; using defaults", GOOGLE_ADK_AGENT_CONFIG_FILE)
        return dict(_DEFAULT_AGENT_CONFIG)

    merged: dict[str, dict[str, Any]] = {}
    for name, defaults in _DEFAULT_AGENT_CONFIG.items():
        merged[name] = {**defaults, **_as_mapping(agents.get(name))}
    return merged


@lru_cache(maxsize=1)
def load_google_adk_task_config() -> dict[str, dict[str, Any]]:
    if not GOOGLE_ADK_TASK_CONFIG_FILE.exists():
        logger.warning("adk task config missing path=%s; using defaults", GOOGLE_ADK_TASK_CONFIG_FILE)
        return dict(_DEFAULT_TASK_CONFIG)

    with GOOGLE_ADK_TASK_CONFIG_FILE.open("r", encoding="utf-8") as file:
        loaded = yaml.safe_load(file) or {}

    tasks = _as_mapping(loaded).get("tasks", {})
    if not isinstance(tasks, dict):
        logger.warning("adk task config invalid path=%s; using defaults", GOOGLE_ADK_TASK_CONFIG_FILE)
        return dict(_DEFAULT_TASK_CONFIG)

    merged: dict[str, dict[str, Any]] = {}
    for name, defaults in _DEFAULT_TASK_CONFIG.items():
        merged[name] = {**defaults, **_as_mapping(tasks.get(name))}
    return merged


def _merge_with_memory(thread_id: str, payload: WorkflowState) -> WorkflowState:
    previous = dict(_ADK_THREAD_MEMORY.get(thread_id, {}))
    previous.update(payload)
    previous.setdefault("query_history", [])
    previous.setdefault("feedback_history", [])
    previous.setdefault("preferred_limit", 5)
    previous["agent_framework"] = "google_adk"
    return previous


def _remember(thread_id: str, state: WorkflowState) -> None:
    _ADK_THREAD_MEMORY[thread_id] = dict(state)


def _merge_step(state: WorkflowState, step_name: str, update: WorkflowState) -> WorkflowState:
    state.update(update)
    logger.info(
        "adk step=%s status=completed action=%s intent=%s sql_source=%s rows=%s has_error=%s",
        step_name,
        state.get("action", "query"),
        state.get("intent", ""),
        state.get("sql_source", "none"),
        len(state.get("rows", [])),
        bool(state.get("error")),
    )
    return state


def route_action_tool(state: Dict[str, Any]) -> Dict[str, Any]:
    """Route a user request as either query or feedback."""
    return dict(core.route_action(state))


def validate_input_tool(state: Dict[str, Any]) -> Dict[str, Any]:
    """Validate that the user supplied a usable question."""
    return dict(core.validate_input(state))


def validate_domain_tool(state: Dict[str, Any]) -> Dict[str, Any]:
    """Reject questions that are unrelated to the movie database."""
    return dict(core.validate_domain(state))


def ingest_feedback_tool(state: Dict[str, Any]) -> Dict[str, Any]:
    """Persist feedback state and derive user preferences."""
    return dict(core.ingest_feedback(state))


def classify_intent_tool(state: Dict[str, Any]) -> Dict[str, Any]:
    """Classify the movie question intent, optionally using an LLM."""
    return dict(core.detect_intent(state))


def retrieve_schema_skills_tool(state: Dict[str, Any]) -> Dict[str, Any]:
    """Retrieve local schema skills relevant to the current question."""
    return dict(core.retrieve_skills(state))


def generate_sql_tool(state: Dict[str, Any]) -> Dict[str, Any]:
    """Generate safe PostgreSQL SELECT SQL, optionally using an LLM."""
    return dict(core.build_sql(state))


def validate_sql_tool(state: Dict[str, Any]) -> Dict[str, Any]:
    """Validate generated SQL and block non-SELECT statements."""
    return dict(core.validate_sql(state))


def execute_sql_tool(state: Dict[str, Any]) -> Dict[str, Any]:
    """Execute validated SQL against PostgreSQL."""
    return dict(core.execute_sql(state))


def store_query_memory_tool(state: Dict[str, Any]) -> Dict[str, Any]:
    """Store query, SQL, params, row count, and error state in memory."""
    return dict(core.store_query_memory(state))


def summarize_answer_tool(state: Dict[str, Any]) -> Dict[str, Any]:
    """Summarize executed SQL rows for the user, optionally using an LLM."""
    return dict(core.craft_answer(state))


ADK_TOOL_SEQUENCE = [
    ("route_action", route_action_tool),
    ("validate_input", validate_input_tool),
    ("validate_domain", validate_domain_tool),
    ("ingest_feedback", ingest_feedback_tool),
    ("classify_intent", classify_intent_tool),
    ("retrieve_schema_skills", retrieve_schema_skills_tool),
    ("generate_sql", generate_sql_tool),
    ("validate_sql", validate_sql_tool),
    ("execute_sql", execute_sql_tool),
    ("store_query_memory", store_query_memory_tool),
    ("summarize_answer", summarize_answer_tool),
]


def _adk_function_tools() -> list[Any]:
    from google.adk.tools import FunctionTool

    return [FunctionTool(tool_func) for _, tool_func in ADK_TOOL_SEQUENCE]


def _tool_names(tools: list[Any]) -> list[str]:
    names = []
    for tool in tools:
        names.append(getattr(tool, "name", getattr(getattr(tool, "func", None), "__name__", type(tool).__name__)))
    return names


def _tools_by_name(tools: list[Any]) -> dict[str, Any]:
    return {name: tool for name, tool in zip(_tool_names(tools), tools)}


def _task_config(task_name: str) -> dict[str, Any]:
    return load_google_adk_task_config().get(task_name, _DEFAULT_TASK_CONFIG[task_name])


def _tool_names_for_task(task_name: str) -> list[str]:
    configured = _task_config(task_name).get("tools", [])
    if not isinstance(configured, list):
        logger.warning("adk task=%s invalid tools config; using defaults", task_name)
        configured = _DEFAULT_TASK_CONFIG[task_name]["tools"]
    return [str(tool_name) for tool_name in configured]


def _select_tools(tools: list[Any], task_names: list[str]) -> list[Any]:
    tool_map = _tools_by_name(tools)
    selected: list[Any] = []
    for task_name in task_names:
        for tool_name in _tool_names_for_task(task_name):
            tool = tool_map.get(tool_name)
            if tool is None:
                logger.warning("adk task=%s configured unknown tool=%s", task_name, tool_name)
                continue
            if tool not in selected:
                selected.append(tool)
    return selected


def _task_summary(task_name: str) -> str:
    config = _task_config(task_name)
    return (
        f"- {task_name}: expected_output={config.get('expected_output', '')}; "
        f"guardrail={config.get('guardrail', '')}; tools={', '.join(_tool_names_for_task(task_name))}"
    )


def _agent_instruction(agent_name: str, task_names: list[str]) -> str:
    config = load_google_adk_agent_config()[agent_name]
    task_details = "\n".join(_task_summary(task_name) for task_name in task_names)
    return f"{config['instruction']}\n\nAssigned ADK tasks:\n{task_details}"


def _run_adk_tool(state: WorkflowState, step_name: str, tool_func) -> WorkflowState:
    logger.info("adk tool=%s status=started", tool_func.__name__)
    return _merge_step(state, step_name, tool_func(dict(state)))


def _build_adk_agents() -> dict[str, Any]:
    """Create ADK agents with a concrete Text-to-SQL tool surface.

    ADK does not have a CrewAI Crew object, so this function builds the closest
    ADK-native equivalent: one root coordinator agent with specialized sub-agents
    and a shared FunctionTool surface. Runtime execution remains ordered by Python
    so SQL validation and DB execution cannot be skipped.
    """
    from google.adk.agents import Agent

    model = load_agent_settings().google_adk_model
    agent_config = load_google_adk_agent_config()
    tools = _adk_function_tools()

    intent_agent = Agent(
        name=str(agent_config["intent"]["name"]),
        model=model,
        description=str(agent_config["intent"]["description"]),
        instruction=_agent_instruction("intent", ["intent"]),
        tools=_select_tools(tools, ["intent"]),
    )
    sql_agent = Agent(
        name=str(agent_config["sql"]["name"]),
        model=model,
        description=str(agent_config["sql"]["description"]),
        instruction=_agent_instruction("sql", ["retrieve_schema_skills", "sql"]),
        tools=_select_tools(tools, ["retrieve_schema_skills", "sql"]),
    )
    answer_agent = Agent(
        name=str(agent_config["answer"]["name"]),
        model=model,
        description=str(agent_config["answer"]["description"]),
        instruction=_agent_instruction("answer", ["answer"]),
        tools=_select_tools(tools, ["answer"]),
    )
    root_task_names = [
        "route_action",
        "validate_input",
        "validate_domain",
        "ingest_feedback",
        "intent",
        "retrieve_schema_skills",
        "sql",
        "execute_sql",
        "store_query_memory",
        "answer",
    ]
    root = Agent(
        name=str(agent_config["root"]["name"]),
        model=model,
        description=str(agent_config["root"]["description"]),
        instruction=_agent_instruction("root", root_task_names),
        tools=tools,
        sub_agents=[intent_agent, sql_agent, answer_agent],
    )
    logger.info(
        "adk agent_team built root=%s sub_agents=%s tasks=%s tools=%s",
        root.name,
        [intent_agent.name, sql_agent.name, answer_agent.name],
        root_task_names,
        _tool_names(tools),
    )
    return {"root": root, "intent": intent_agent, "sql": sql_agent, "answer": answer_agent, "tools": tools}


def build_google_adk_team_for_inspection() -> dict[str, Any]:
    """Build the ADK root-agent team used by runtime and tests."""
    return _build_adk_agents()


def build_root_agent() -> Any:
    return _build_adk_agents()["root"]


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
    logger.info("adk run_text_to_sql start action=%s thread_id=%s question=%s", action, thread_id, core._preview(question))
    try:
        agents = _build_adk_agents()
        logger.info("adk agents built root=%s sub_agents=%s", agents["root"].name, [agents[key].name for key in ["intent", "sql", "answer"]])
    except Exception as exc:  # noqa: BLE001
        logger.warning("adk agent construction unavailable; continuing with deterministic orchestration error=%s", exc)

    payload: WorkflowState = {
        "action": "feedback" if action == "feedback" else "query",
        "question": question,
        "agent_framework": "google_adk",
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

    _run_adk_tool(state, "route_action", route_action_tool)
    if state.get("action") == "feedback":
        _run_adk_tool(state, "ingest_feedback", ingest_feedback_tool)
        _run_adk_tool(state, "summarize_answer", summarize_answer_tool)
        _remember(thread_id, state)
        return state

    _run_adk_tool(state, "validate_input", validate_input_tool)
    if not state.get("error"):
        _run_adk_tool(state, "validate_domain", validate_domain_tool)
    if not state.get("error"):
        _run_adk_tool(state, "ingest_feedback", ingest_feedback_tool)
    if not state.get("error"):
        logger.info("adk agent=movie_intent_analyst task=intent_classification status=started")
        _run_adk_tool(state, "classify_intent", classify_intent_tool)
    if not state.get("error"):
        _run_adk_tool(state, "retrieve_schema_skills", retrieve_schema_skills_tool)
    if not state.get("error"):
        logger.info("adk agent=postgresql_query_engineer task=sql_generation status=started")
        _run_adk_tool(state, "generate_sql", generate_sql_tool)
    if not state.get("error"):
        _run_adk_tool(state, "validate_sql", validate_sql_tool)
    if not state.get("error"):
        _run_adk_tool(state, "execute_sql", execute_sql_tool)

    _run_adk_tool(state, "store_query_memory", store_query_memory_tool)
    logger.info("adk agent=movie_data_storyteller task=answer_summarization status=started")
    _run_adk_tool(state, "summarize_answer", summarize_answer_tool)

    state["agent_framework"] = "google_adk"
    _remember(thread_id, state)
    logger.info(
        "adk run_text_to_sql done action=%s thread_id=%s intent=%s sql_source=%s rows=%s has_error=%s",
        state.get("action", action),
        thread_id,
        state.get("intent", ""),
        state.get("sql_source", "none"),
        len(state.get("rows", [])),
        bool(state.get("error")),
    )
    return state


def get_memory_snapshot(thread_id: str) -> Dict[str, Any]:
    logger.info("adk get_memory_snapshot thread_id=%s", thread_id)
    values = _ADK_THREAD_MEMORY.get(thread_id, {})
    return {
        "thread_id": thread_id,
        "agent_framework": "google_adk",
        "query_count": len(values.get("query_history", [])),
        "feedback_count": len(values.get("feedback_history", [])),
        "last_intent": values.get("intent", ""),
        "preferred_limit": values.get("preferred_limit", 5),
    }


def reset_memory(thread_id: str) -> None:
    logger.info("adk reset_memory thread_id=%s", thread_id)
    _ADK_THREAD_MEMORY.pop(thread_id, None)


try:
    root_agent = build_root_agent()
except Exception:
    root_agent = None
