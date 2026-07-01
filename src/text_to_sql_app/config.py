from __future__ import annotations

from dataclasses import dataclass

from text_to_sql_app.env_config import EV_FILE, config_value, ev_values
from text_to_sql_app.logging_config import get_logger

logger = get_logger(__name__)


@dataclass(frozen=True)
class Settings:
    provider: str
    openrouter_model: str
    openrouter_deepseek_model: str
    openrouter_huggingface_model: str
    openai_model: str
    anthropic_model: str
    deepseek_model: str
    huggingface_model: str
    openrouter_api_key: str
    openai_api_key: str
    anthropic_api_key: str
    deepseek_api_key: str
    huggingface_api_key: str
    use_llm_sql: str

    def api_key_for(self, provider: str) -> str:
        normalized = provider.lower()
        if normalized in {"openrouter", "openrouter-openai", "openrouter-deepseek", "openrouter-huggingface", "openai"}:
            return self.openrouter_api_key
        if normalized == "anthropic":
            return self.anthropic_api_key
        if normalized == "deepseek":
            return self.deepseek_api_key
        if normalized == "huggingface":
            return self.huggingface_api_key
        return ""

    def model_for(self, provider: str) -> str:
        normalized = provider.lower()
        if normalized in {"openrouter", "openrouter-openai"}:
            return self.openrouter_model
        if normalized == "openrouter-deepseek":
            return self.openrouter_deepseek_model
        if normalized == "openrouter-huggingface":
            return self.openrouter_huggingface_model
        if normalized == "openai":
            return self.openrouter_model
        if normalized == "anthropic":
            return self.anthropic_model
        if normalized == "deepseek":
            return self.deepseek_model
        if normalized == "huggingface":
            return self.huggingface_model
        return self.openai_model


def normalize_provider(value: str) -> str:
    normalized = (value or "openrouter").strip().lower().replace("-", "_")
    if normalized in {"openrouter", "openrouter_openai", "openai", "openai_via_openrouter"}:
        return "openrouter"
    if normalized in {"openrouter_deepseek", "deepseek_via_openrouter"}:
        return "openrouter-deepseek"
    if normalized in {"openrouter_huggingface", "huggingface_via_openrouter"}:
        return "openrouter-huggingface"
    return normalized.replace("_", "-") if normalized.startswith("openrouter_") else normalized


def load_settings() -> Settings:
    values = ev_values()
    settings = Settings(
        provider=normalize_provider(config_value(values, "LLM_PROVIDER", "openrouter")),
        openrouter_model=config_value(values, "OPENROUTER_MODEL", "openai/gpt-oss-120b:free"),
        openrouter_deepseek_model=config_value(values, "OPENROUTER_DEEPSEEK_MODEL", "deepseek/deepseek-chat-v3.1"),
        openrouter_huggingface_model=config_value(values, "OPENROUTER_HUGGINGFACE_MODEL", "meta-llama/llama-3.3-70b-instruct"),
        openai_model=config_value(values, "OPENAI_MODEL", "gpt-4.1-mini"),
        anthropic_model=config_value(values, "ANTHROPIC_MODEL", "claude-opus-4-7"),
        deepseek_model=config_value(values, "DEEPSEEK_MODEL", "deepseek-chat"),
        huggingface_model=config_value(values, "HUGGINGFACE_MODEL", "meta-llama/Llama-3.1-8B-Instruct:novita"),
        openrouter_api_key=config_value(values, "OPENROUTER_API_KEY"),
        openai_api_key=config_value(values, "OPENAI_API_KEY"),
        anthropic_api_key=config_value(values, "ANTHROPIC_API_KEY"),
        deepseek_api_key=config_value(values, "DEEPSEEK_API_KEY"),
        huggingface_api_key=config_value(values, "HUGGINGFACE_API_KEY"),
        use_llm_sql=config_value(values, "MOVIE_SQL_USE_LLM", "auto").lower(),
    )
    logger.info(
        "settings loaded provider=%s selected_model=%s use_llm_sql=%s ev_file=%s "
        "keys_configured(openrouter=%s, anthropic=%s, deepseek=%s, huggingface=%s)",
        settings.provider,
        settings.model_for(settings.provider),
        settings.use_llm_sql,
        EV_FILE.exists(),
        bool(settings.openrouter_api_key),
        bool(settings.anthropic_api_key),
        bool(settings.deepseek_api_key),
        bool(settings.huggingface_api_key),
    )
    return settings
