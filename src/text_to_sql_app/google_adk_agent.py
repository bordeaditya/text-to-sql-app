from __future__ import annotations

from typing import Any


def build_root_agent() -> Any:
    """Build the Google ADK root agent used by the ADK backend."""
    from text_to_sql_app.google_adk_workflow import build_root_agent as build_workflow_root_agent

    return build_workflow_root_agent()


try:
    root_agent = build_root_agent()
except Exception:
    root_agent = None
