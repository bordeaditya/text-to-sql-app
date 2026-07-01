from __future__ import annotations

from dataclasses import dataclass

from text_to_sql_app.env_config import EV_FILE, config_bool, config_value, ev_values
from text_to_sql_app.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class AgentSettings:
    agent_framework: str
    google_adk_model: str
    crew_v2_use_knowledge: bool


def normalize_agent_framework(value: str) -> str:
    normalized = (value or "crewai_v2").strip().lower().replace("-", "_")
    if normalized in {"crew", "crew_ai", "crewai", "cewai", "crewai_v1", "crew_ai_v1", "v1"}:
        return "crewai"
    if normalized in {"crew_v2", "crew_ai_v2", "crewai_v2", "cewai_v2", "v2"}:
        return "crewai_v2"
    if normalized in {"google", "adk", "googleadk", "google_adk"}:
        return "google_adk"
    logger.warning("unknown MOVIE_SQL_AGENT_FRAMEWORK=%s; defaulting to crewai_v2", value)
    return "crewai_v2"


def framework_display_name(value: str) -> str:
    framework = normalize_agent_framework(value)
    if framework == "crewai_v2":
        return "Crew AI V2"
    return "Google ADK" if framework == "google_adk" else "Crew AI"


def load_agent_settings() -> AgentSettings:
    values = ev_values()
    settings = AgentSettings(
        agent_framework=normalize_agent_framework(config_value(values, "MOVIE_SQL_AGENT_FRAMEWORK", "crewai_v2")),
        google_adk_model=config_value(values, "GOOGLE_ADK_MODEL", "gemini-2.0-flash"),
        crew_v2_use_knowledge=config_bool(values, "MOVIE_SQL_CREW_V2_USE_KNOWLEDGE", False),
    )
    logger.info(
        "agent settings loaded framework=%s google_adk_model=%s crew_v2_use_knowledge=%s ev_file=%s",
        settings.agent_framework,
        settings.google_adk_model,
        settings.crew_v2_use_knowledge,
        EV_FILE.exists(),
    )
    return settings
