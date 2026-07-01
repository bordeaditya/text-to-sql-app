from __future__ import annotations

import json
import os
import re
from functools import lru_cache
from typing import Any

from text_to_sql_app.config import Settings, load_settings
from text_to_sql_app.logging_config import get_logger


logger = get_logger(__name__)


class LLMError(RuntimeError):
    pass


def _payload_logging_enabled() -> bool:
    return os.getenv("MOVIE_SQL_LOG_LLM_PAYLOADS", "").lower() in {"1", "true", "yes", "on"}


def _log_text_payload(label: str, text: str, *, preview_chars: int = 900) -> None:
    if _payload_logging_enabled():
        logger.info("%s full:\n%s", label, text)
        return
    logger.info("%s preview_chars=%s preview=%s", label, preview_chars, text[:preview_chars].replace("\n", "\\n"))


class MovieSQLLLMClient:
    def __init__(self, settings: Settings, provider: str, model: str, base_url: str | None = None) -> None:
        self.settings = settings
        self.provider = provider
        self.model = model
        self.base_url = base_url

        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMError("Install the 'openai' package to use LLM SQL generation.") from exc

        api_key = settings.api_key_for(provider)
        if not api_key:
            raise LLMError(f"Missing API key for provider '{provider}'.")

        kwargs: dict[str, Any] = {"api_key": api_key, "timeout": 60}
        if base_url:
            kwargs["base_url"] = base_url
        if provider.startswith("openrouter"):
            kwargs["default_headers"] = {
                "HTTP-Referer": "http://localhost:8501",
                "X-Title": "CrewAI Movie SQL App",
            }
        self.client = OpenAI(**kwargs)
        logger.info(
            "llm client initialized provider=%s model=%s base_url=%s key_configured=%s",
            self.provider,
            self.model,
            self.base_url or "default",
            bool(api_key),
        )

    def complete_json(self, *, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": 0,
            "max_tokens": 1200,
            "timeout": 60,
        }
        logger.info(
            "llm request starting provider=%s model=%s response_format=json_object temperature=%s max_tokens=%s",
            self.provider,
            self.model,
            kwargs["temperature"],
            kwargs["max_tokens"],
        )
        logger.info(
            "llm request messages provider=%s model=%s system_chars=%s user_chars=%s full_payload_logging=%s",
            self.provider,
            self.model,
            len(system_prompt),
            len(user_prompt),
            _payload_logging_enabled(),
        )
        _log_text_payload("llm request system_prompt", system_prompt)
        _log_text_payload("llm request user_prompt", user_prompt)
        try:
            response = self.client.chat.completions.create(
                **kwargs,
                response_format={"type": "json_object"},
            )
        except Exception as exc:
            if "response_format" not in str(exc).lower() and "json" not in str(exc).lower():
                logger.exception("llm request failed provider=%s model=%s", self.provider, self.model)
                raise
            logger.warning(
                "llm provider rejected json response_format; retrying without it provider=%s model=%s error=%s",
                self.provider,
                self.model,
                exc,
            )
            response = self.client.chat.completions.create(**kwargs)
        content = response.choices[0].message.content or ""
        logger.info(
            "llm response received provider=%s model=%s content_chars=%s",
            self.provider,
            self.model,
            len(content),
        )
        _log_text_payload("llm response content", content)
        return parse_json_payload(content)


class AnthropicMovieSQLClient:
    def __init__(self, settings: Settings, model: str) -> None:
        self.settings = settings
        self.provider = "anthropic"
        self.model = model

        try:
            from anthropic import Anthropic
        except ImportError as exc:
            raise LLMError("Install the 'anthropic' package to use Anthropic SQL generation.") from exc

        if not settings.anthropic_api_key:
            raise LLMError("Missing API key for provider 'anthropic'.")
        self.client = Anthropic(api_key=settings.anthropic_api_key)
        logger.info(
            "llm client initialized provider=%s model=%s key_configured=%s",
            self.provider,
            self.model,
            bool(settings.anthropic_api_key),
        )

    def complete_json(self, *, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        logger.info(
            "llm request starting provider=%s model=%s max_tokens=%s",
            self.provider,
            self.model,
            1200,
        )
        logger.info(
            "llm request messages provider=%s model=%s system_chars=%s user_chars=%s full_payload_logging=%s",
            self.provider,
            self.model,
            len(system_prompt),
            len(user_prompt),
            _payload_logging_enabled(),
        )
        _log_text_payload("llm request system_prompt", system_prompt)
        _log_text_payload("llm request user_prompt", user_prompt)
        response = self.client.messages.create(
            model=self.model,
            max_tokens=1200,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
            timeout=60,
        )
        content = "".join(block.text for block in response.content if getattr(block, "type", "") == "text")
        logger.info(
            "llm response received provider=%s model=%s content_chars=%s",
            self.provider,
            self.model,
            len(content),
        )
        _log_text_payload("llm response content", content)
        return parse_json_payload(content)


def parse_json_payload(content: str) -> dict[str, Any]:
    content = content.strip()
    if not content:
        logger.error("llm json parse failed reason=empty_response")
        raise LLMError("The model returned an empty response.")

    candidates = _json_candidates(content)
    last_error: Exception | None = None
    for index, candidate in enumerate(candidates):
        for repaired in _json_repair_candidates(candidate):
            try:
                payload = json.loads(repaired)
                if not isinstance(payload, dict):
                    raise LLMError(f"Expected JSON object, got {type(payload).__name__}.")
                logger.info("llm json parsed candidate=%s keys=%s", index, sorted(payload.keys()))
                return payload
            except json.JSONDecodeError as exc:
                last_error = exc

    logger.error(
        "llm json parse failed error=%s content_preview=%s",
        last_error,
        content[:500].replace("\n", "\\n"),
    )
    raise LLMError(f"The model response did not contain valid JSON: {last_error}")


def _json_candidates(content: str) -> list[str]:
    candidates = [content]

    fenced = re.search(r"```(?:json)?\s*(.*?)```", content, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        candidates.append(fenced.group(1).strip())

    extracted = _extract_first_json_object(content)
    if extracted and extracted not in candidates:
        candidates.append(extracted)

    return candidates


def _json_repair_candidates(content: str) -> list[str]:
    stripped = content.strip()
    without_trailing_commas = re.sub(r",\s*([}\]])", r"\1", stripped)
    escaped_control_chars = _escape_control_chars_in_json_strings(without_trailing_commas)
    colonless_object = _repair_colonless_object(escaped_control_chars)
    return list(dict.fromkeys([stripped, without_trailing_commas, escaped_control_chars, colonless_object]))


def _repair_colonless_object(content: str) -> str:
    stripped = content.strip()
    if not stripped.startswith("{") or not stripped.endswith("}") or ":" in stripped:
        return stripped

    tokens = _split_top_level_commas(stripped[1:-1])
    if len(tokens) < 2 or len(tokens) % 2 != 0:
        return stripped

    repaired: dict[str, Any] = {}
    try:
        for index in range(0, len(tokens), 2):
            key = json.loads(tokens[index])
            if not isinstance(key, str):
                return stripped
            repaired[key] = json.loads(tokens[index + 1])
    except json.JSONDecodeError:
        return stripped

    logger.warning("llm json repair applied strategy=colonless_object keys=%s", sorted(repaired.keys()))
    return json.dumps(repaired)


def _split_top_level_commas(content: str) -> list[str]:
    tokens: list[str] = []
    start = 0
    depth = 0
    in_string = False
    escaped = False

    for index, char in enumerate(content):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char in "[{":
            depth += 1
        elif char in "]}":
            depth -= 1
        elif char == "," and depth == 0:
            tokens.append(content[start:index].strip())
            start = index + 1

    tokens.append(content[start:].strip())
    return tokens


def _extract_first_json_object(content: str) -> str:
    start = content.find("{")
    if start == -1:
        return ""

    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(content)):
        char = content[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return content[start : index + 1]
    return ""


def _escape_control_chars_in_json_strings(content: str) -> str:
    result = []
    in_string = False
    escaped = False
    for char in content:
        if in_string:
            if escaped:
                result.append(char)
                escaped = False
                continue
            if char == "\\":
                result.append(char)
                escaped = True
                continue
            if char == '"':
                result.append(char)
                in_string = False
                continue
            if char == "\n":
                result.append("\\n")
                continue
            if char == "\r":
                result.append("\\r")
                continue
            if char == "\t":
                result.append("\\t")
                continue
            result.append(char)
            continue

        result.append(char)
        if char == '"':
            in_string = True
    return "".join(result)


@lru_cache(maxsize=1)
def get_llm_client():
    settings = load_settings()
    selected_provider = settings.provider
    selected_model = settings.model_for(selected_provider)
    key_configured = bool(settings.api_key_for(selected_provider))

    logger.info(
        "llm client requested provider=%s model=%s use_llm_sql=%s key_configured=%s",
        selected_provider,
        selected_model,
        settings.use_llm_sql,
        key_configured,
    )

    if settings.use_llm_sql in {"0", "false", "no", "off"}:
        logger.warning("llm generation disabled by MOVIE_SQL_USE_LLM provider=%s model=%s", selected_provider, selected_model)
        raise LLMError("LLM SQL generation is disabled.")
    if settings.use_llm_sql == "auto" and not key_configured:
        logger.warning("llm generation unavailable because API key is missing provider=%s model=%s", selected_provider, selected_model)
        raise LLMError(f"No API key configured for provider '{selected_provider}'.")

    if selected_provider in {"openrouter", "openrouter-openai", "openrouter-deepseek", "openrouter-huggingface", "openai"}:
        runtime_provider = "openrouter-openai" if selected_provider == "openai" else selected_provider
        logger.info(
            "llm provider resolved selected_provider=%s runtime_provider=%s model=%s base_url=%s",
            selected_provider,
            runtime_provider,
            selected_model,
            "https://openrouter.ai/api/v1",
        )
        return MovieSQLLLMClient(
            settings=settings,
            provider=runtime_provider,
            model=selected_model,
            base_url="https://openrouter.ai/api/v1",
        )
    if selected_provider == "anthropic":
        logger.info("llm provider resolved selected_provider=anthropic runtime_provider=anthropic model=%s", selected_model)
        return AnthropicMovieSQLClient(settings=settings, model=selected_model)
    if selected_provider == "deepseek":
        logger.info(
            "llm provider resolved selected_provider=deepseek runtime_provider=deepseek model=%s base_url=%s",
            selected_model,
            "https://api.deepseek.com",
        )
        return MovieSQLLLMClient(
            settings=settings,
            provider="deepseek",
            model=selected_model,
            base_url="https://api.deepseek.com",
        )
    if selected_provider == "huggingface":
        logger.info(
            "llm provider resolved selected_provider=huggingface runtime_provider=huggingface model=%s base_url=%s",
            selected_model,
            "https://router.huggingface.co/v1",
        )
        return MovieSQLLLMClient(
            settings=settings,
            provider="huggingface",
            model=selected_model,
            base_url="https://router.huggingface.co/v1",
        )
    logger.error("unsupported llm provider provider=%s model=%s", selected_provider, selected_model)
    raise LLMError(f"Unsupported provider '{selected_provider}'.")
