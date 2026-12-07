# OWNER: B
"""Gemini Flash structured JSON and plain text generation wrapper."""
import logging
import random
import time
from contextvars import ContextVar
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import httpx
from google import genai
from google.genai import types
from pydantic import BaseModel

from app.config import Settings, get_settings

logger = logging.getLogger(__name__)

_REQUEST_TIMEOUT_MS = 8000
_TEMPERATURE = 0.1
_RETRY_BACKOFF_SECONDS: tuple[float, ...] = (1.0, 2.0)
_JITTER_MAX_SECONDS = 0.25
_RETRYABLE_STATUS_CODES = frozenset({429, 500, 503})
_FATAL_STATUS_CODES = frozenset({400, 401, 403})

_last_model_used: ContextVar[str | None] = ContextVar("gemini_last_model_used", default=None)


class GeminiUnavailableError(RuntimeError):
    """Raised when Gemini text generation is unavailable across all configured models."""


@dataclass(frozen=True)
class GenerateResult:
    """Successful generate_content response paired with the model that answered."""

    response: Any
    model: str


def get_last_model_used() -> str | None:
    """Return the Gemini model name that answered the last successful call, or None."""
    return _last_model_used.get()


def reset_last_model_used() -> None:
    """Clear the recorded answering model before a new call."""
    _last_model_used.set(None)


def resolve_models(settings: Settings) -> list[str]:
    """Build the ordered, deduplicated list of Gemini text models from settings."""
    ordered: list[str] = []
    if "gemini_text_model" in settings.model_fields_set:
        primary = settings.gemini_text_model.strip()
        if primary:
            ordered.append(primary)

    for raw_name in settings.gemini_text_models.split(","):
        name = raw_name.strip()
        if name and name not in ordered:
            ordered.append(name)

    if not ordered:
        fallback = settings.gemini_text_model.strip()
        if fallback:
            ordered.append(fallback)
    return ordered


def _extract_status_code(exc: BaseException) -> int | None:
    """Extract an HTTP status code from a Gemini SDK or HTTP exception if present."""
    for attr in ("code", "status_code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    response = getattr(exc, "response", None)
    resp_code = getattr(response, "status_code", None)
    if isinstance(resp_code, int):
        return resp_code
    return None


def _is_timeout(exc: BaseException) -> bool:
    """Return True if exc represents a request timeout."""
    return isinstance(exc, (TimeoutError, httpx.TimeoutException))


def _generate_content(
    client: Any,
    *,
    models: list[str],
    contents: str,
    config: types.GenerateContentConfig,
) -> GenerateResult:
    """Call generate_content with per-model retries, backoff, jitter, and model fallback."""
    if not models:
        raise GeminiUnavailableError("No Gemini text models configured")

    last_exc: BaseException | None = None
    max_attempts = len(_RETRY_BACKOFF_SECONDS) + 1

    for model in models:
        for attempt in range(1, max_attempts + 1):
            try:
                response = client.models.generate_content(
                    model=model,
                    contents=contents,
                    config=config,
                )
                logger.info(
                    "gemini_text.attempt model=%s attempt=%d status_code=200",
                    model,
                    attempt,
                )
                return GenerateResult(response=response, model=model)
            except Exception as exc:
                last_exc = exc
                status_code = _extract_status_code(exc)
                is_timeout = _is_timeout(exc)
                status_label: object = (
                    status_code
                    if status_code is not None
                    else ("timeout" if is_timeout else type(exc).__name__)
                )
                logger.warning(
                    "gemini_text.attempt model=%s attempt=%d status_code=%s",
                    model,
                    attempt,
                    status_label,
                )

                if status_code == 404:
                    break
                if status_code in _FATAL_STATUS_CODES:
                    raise GeminiUnavailableError(
                        f"Gemini rejected request with status {status_code}"
                    ) from exc
                if is_timeout or status_code in _RETRYABLE_STATUS_CODES:
                    if attempt <= len(_RETRY_BACKOFF_SECONDS):
                        delay = _RETRY_BACKOFF_SECONDS[attempt - 1] + random.uniform(
                            0.0, _JITTER_MAX_SECONDS
                        )
                        time.sleep(delay)
                        continue
                    break
                raise GeminiUnavailableError(
                    f"Gemini request failed: {type(exc).__name__}"
                ) from exc

    raise GeminiUnavailableError("All configured Gemini text models failed") from last_exc


@lru_cache(maxsize=4)
def _get_client(api_key: str) -> genai.Client:
    """Create and cache a Gemini API client for the given API key."""
    return genai.Client(api_key=api_key)


def generate_json[T: BaseModel](
    prompt: str,
    schema: type[T],
    system: str | None = None,
) -> T | None:
    """Generate structured JSON matching schema using Gemini Flash, or None on failure."""
    reset_last_model_used()
    settings = get_settings()
    if not settings.gemini_api_key:
        return None
    try:
        client = _get_client(settings.gemini_api_key)
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=_TEMPERATURE,
            response_mime_type="application/json",
            response_schema=schema,
            http_options=types.HttpOptions(timeout=_REQUEST_TIMEOUT_MS),
        )
        result = _generate_content(
            client,
            models=resolve_models(settings),
            contents=prompt,
            config=config,
        )
        parsed = getattr(result.response, "parsed", None)
        if isinstance(parsed, schema):
            _last_model_used.set(result.model)
            return parsed
        if isinstance(parsed, dict):
            validated = schema.model_validate(parsed)
            _last_model_used.set(result.model)
            return validated
        text = getattr(result.response, "text", None)
        if text:
            validated = schema.model_validate_json(text)
            _last_model_used.set(result.model)
            return validated
        return None
    except Exception as exc:
        logger.warning("gemini_text.generate_json failed: %s", type(exc).__name__)
        return None


def generate_text(
    prompt: str,
    system: str | None = None,
    max_chars: int = 600,
) -> str | None:
    """Generate plain text using Gemini Flash, truncated to max_chars, or None on failure."""
    reset_last_model_used()
    settings = get_settings()
    if not settings.gemini_api_key:
        return None
    try:
        client = _get_client(settings.gemini_api_key)
        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=_TEMPERATURE,
            http_options=types.HttpOptions(timeout=_REQUEST_TIMEOUT_MS),
        )
        result = _generate_content(
            client,
            models=resolve_models(settings),
            contents=prompt,
            config=config,
        )
        text = getattr(result.response, "text", None)
        if not text:
            return None
        cleaned = text.strip()
        _last_model_used.set(result.model)
        return cleaned[:max_chars] if max_chars > 0 else ""
    except Exception as exc:
        logger.warning("gemini_text.generate_text failed: %s", type(exc).__name__)
        return None
