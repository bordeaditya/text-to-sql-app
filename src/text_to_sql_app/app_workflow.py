from __future__ import annotations

from typing import Any, Dict, Optional

from text_to_sql_app.agent_config import framework_display_name, load_agent_settings, normalize_agent_framework
from text_to_sql_app.logging_config import get_logger

logger = get_logger(__name__)


def selected_framework() -> str:
    return normalize_agent_framework(load_agent_settings().agent_framework)


def selected_framework_display_name() -> str:
    return framework_display_name(selected_framework())


def _backend():
    framework = selected_framework()
    if framework == "google_adk":
        from text_to_sql_app import google_adk_workflow as backend
    elif framework == "crewai_v2":
        from text_to_sql_app.crews.movie_sql_v2 import movie_sql_crew as backend
    else:
        from text_to_sql_app.crews.movie_sql_v1 import movie_sql_crew as backend
    return framework, backend


def run_text_to_sql(
    question: str,
    *,
    thread_id: str = "default-thread",
    action: str = "query",
    feedback_score: Optional[int] = None,
    feedback_text: str = "",
    feedback_target_question: str = "",
    feedback_target_sql: str = "",
) -> Dict[str, Any]:
    framework, backend = _backend()
    logger.info("app workflow dispatch framework=%s action=%s thread_id=%s", framework, action, thread_id)
    result = backend.run_text_to_sql(
        question,
        thread_id=thread_id,
        action=action,
        feedback_score=feedback_score,
        feedback_text=feedback_text,
        feedback_target_question=feedback_target_question,
        feedback_target_sql=feedback_target_sql,
    )
    result["agent_framework"] = framework
    result["agent_framework_display"] = framework_display_name(framework)
    return result


def get_memory_snapshot(thread_id: str) -> Dict[str, Any]:
    framework, backend = _backend()
    snapshot = backend.get_memory_snapshot(thread_id)
    snapshot["agent_framework"] = framework
    snapshot["agent_framework_display"] = framework_display_name(framework)
    return snapshot


def reset_memory(thread_id: str) -> None:
    framework, backend = _backend()
    logger.info("app workflow reset_memory framework=%s thread_id=%s", framework, thread_id)
    backend.reset_memory(thread_id)
