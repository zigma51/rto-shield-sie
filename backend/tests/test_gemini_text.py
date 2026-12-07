# OWNER: B
"""Unit tests for Gemini Flash text and structured JSON helper (no network)."""
import logging
from types import SimpleNamespace

import pytest
from app.config import Settings, get_settings
from app.services import address, gemini_text
from google.genai import errors as genai_errors
from pydantic import BaseModel


class _DummySchema(BaseModel):
    value: str | None = None


class _FakeModels:
    """Fake google.genai client.models that replays scripted outcomes per call."""

    def __init__(self, handler) -> None:
        self._handler = handler
        self.calls: list[tuple[str, str]] = []

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        self.calls.append((model, contents))
        return self._handler(model, len(self.calls), contents, config)


class _FakeClient:
    """Fake google.genai.Client exposing .models."""

    def __init__(self, handler) -> None:
        self.models = _FakeModels(handler)


def _api_error(code: int, message: str = "err") -> genai_errors.APIError:
    """Construct a real google.genai APIError with the given HTTP status code."""
    return genai_errors.APIError(code, {"error": {"code": code, "message": message}})


def test_generate_json_empty_api_key_returns_none(monkeypatch) -> None:
    """With empty GEMINI_API_KEY, generate_json returns None without raising."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()
    try:
        result = gemini_text.generate_json("extract address", _DummySchema, system="sys")
        assert result is None
        assert gemini_text.get_last_model_used() is None
    finally:
        get_settings.cache_clear()


def test_generate_text_empty_api_key_returns_none(monkeypatch) -> None:
    """With empty GEMINI_API_KEY, generate_text returns None without raising."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()
    try:
        result = gemini_text.generate_text("hello", system="sys", max_chars=100)
        assert result is None
        assert gemini_text.get_last_model_used() is None
    finally:
        get_settings.cache_clear()


def test_generate_json_client_error_returns_none(monkeypatch) -> None:
    """Client/network errors in generate_json are caught and return None."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    get_settings.cache_clear()

    def _raise(_api_key: str) -> object:
        raise RuntimeError("boom")

    monkeypatch.setattr(gemini_text, "_get_client", _raise)
    try:
        assert gemini_text.generate_json("prompt", _DummySchema) is None
        assert gemini_text.generate_text("prompt") is None
    finally:
        get_settings.cache_clear()


def test_resolve_models_default_and_single_model_override(monkeypatch) -> None:
    """GEMINI_TEXT_MODELS defaults in order; explicit GEMINI_TEXT_MODEL is placed first."""
    monkeypatch.delenv("GEMINI_TEXT_MODEL", raising=False)
    monkeypatch.delenv("GEMINI_TEXT_MODELS", raising=False)
    default_settings = Settings(_env_file=None)
    assert gemini_text.resolve_models(default_settings) == [
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
    ]

    monkeypatch.setenv("GEMINI_TEXT_MODEL", "gemini-custom-first")
    override_settings = Settings(_env_file=None)
    assert gemini_text.resolve_models(override_settings) == [
        "gemini-custom-first",
        "gemini-3.5-flash",
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash-lite",
    ]

    monkeypatch.setenv("GEMINI_TEXT_MODEL", "gemini-3.1-flash-lite")
    dedup_settings = Settings(_env_file=None)
    assert gemini_text.resolve_models(dedup_settings) == [
        "gemini-3.1-flash-lite",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
    ]


def test_503_then_success_retries_with_backoff_and_records_model(monkeypatch, caplog) -> None:
    """Two 503s followed by success on the same model retry with 1s/2s+jitter and record model."""
    monkeypatch.setenv("GEMINI_API_KEY", "super-secret-api-key-123")
    monkeypatch.delenv("GEMINI_TEXT_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_TEXT_MODELS", "m-first,m-second")
    get_settings.cache_clear()

    sleeps: list[float] = []
    monkeypatch.setattr(gemini_text.time, "sleep", sleeps.append)

    def _handler(model: str, call_num: int, _contents: str, _config: object) -> object:
        if call_num <= 2:
            raise _api_error(503, "overloaded")
        return SimpleNamespace(parsed=_DummySchema(value="ok"), text='{"value": "ok"}')

    fake_client = _FakeClient(_handler)
    monkeypatch.setattr(gemini_text, "_get_client", lambda _key: fake_client)

    try:
        with caplog.at_level(logging.INFO, logger=gemini_text.__name__):
            result = gemini_text.generate_json("PRIVATE_PROMPT_BODY", _DummySchema)

        assert result == _DummySchema(value="ok")
        assert gemini_text.get_last_model_used() == "m-first"
        assert [m for m, _ in fake_client.models.calls] == ["m-first", "m-first", "m-first"]
        assert len(sleeps) == 2
        assert 1.0 <= sleeps[0] <= 1.25
        assert 2.0 <= sleeps[1] <= 2.25

        attempt_logs = [r.getMessage() for r in caplog.records if "gemini_text.attempt" in r.getMessage()]
        assert len(attempt_logs) == 3
        assert "model=m-first attempt=1 status_code=503" in attempt_logs[0]
        assert "model=m-first attempt=2 status_code=503" in attempt_logs[1]
        assert "model=m-first attempt=3 status_code=200" in attempt_logs[2]
        for record in caplog.records:
            msg = record.getMessage()
            assert "super-secret-api-key-123" not in msg
            assert "PRIVATE_PROMPT_BODY" not in msg
    finally:
        get_settings.cache_clear()


def test_503_on_every_model_exhausts_all_and_falls_back(monkeypatch) -> None:
    """503 on every model exhausts retries across all models, raises unavailable, and falls back."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.delenv("GEMINI_TEXT_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_TEXT_MODELS", "m-1,m-2,m-3")
    get_settings.cache_clear()

    sleeps: list[float] = []
    monkeypatch.setattr(gemini_text.time, "sleep", sleeps.append)

    def _always_503(_model: str, _call_num: int, _contents: str, _config: object) -> object:
        raise _api_error(503, "unavailable")

    fake_client = _FakeClient(_always_503)
    monkeypatch.setattr(gemini_text, "_get_client", lambda _key: fake_client)

    try:
        with pytest.raises(gemini_text.GeminiUnavailableError):
            gemini_text._generate_content(
                fake_client,
                models=["m-1", "m-2", "m-3"],
                contents="prompt",
                config=gemini_text.types.GenerateContentConfig(),
            )

        assert [m for m, _ in fake_client.models.calls] == [
            "m-1",
            "m-1",
            "m-1",
            "m-2",
            "m-2",
            "m-2",
            "m-3",
            "m-3",
            "m-3",
        ]
        assert len(sleeps) == 6

        fake_client.models.calls.clear()
        sleeps.clear()
        addr = address.analyze("Near Ganesh temple, Kothrud, Pune 411038", "Pune", "411038")
        assert addr.landmark == "Ganesh temple"
        assert addr.pincode == "411038"
        assert gemini_text.get_last_model_used() is None
    finally:
        get_settings.cache_clear()


def test_404_skips_to_next_model_without_retry(monkeypatch) -> None:
    """A 404 skips directly to the next model with zero retries or sleeps."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.delenv("GEMINI_TEXT_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_TEXT_MODELS", "missing-model,working-model")
    get_settings.cache_clear()

    sleeps: list[float] = []
    monkeypatch.setattr(gemini_text.time, "sleep", sleeps.append)

    def _handler(model: str, _call_num: int, _contents: str, _config: object) -> object:
        if model == "missing-model":
            raise _api_error(404, "not found")
        return SimpleNamespace(text="hello from fallback model")

    fake_client = _FakeClient(_handler)
    monkeypatch.setattr(gemini_text, "_get_client", lambda _key: fake_client)

    try:
        text = gemini_text.generate_text("say hi")
        assert text == "hello from fallback model"
        assert gemini_text.get_last_model_used() == "working-model"
        assert [m for m, _ in fake_client.models.calls] == ["missing-model", "working-model"]
        assert sleeps == []
    finally:
        get_settings.cache_clear()


@pytest.mark.parametrize("status_code", [400, 401, 403])
def test_client_errors_400_401_403_not_retried(monkeypatch, status_code: int) -> None:
    """400, 401, and 403 are not retried and do not fall through to other models."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.delenv("GEMINI_TEXT_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_TEXT_MODELS", "m-1,m-2")
    get_settings.cache_clear()

    sleeps: list[float] = []
    monkeypatch.setattr(gemini_text.time, "sleep", sleeps.append)

    def _handler(_model: str, _call_num: int, _contents: str, _config: object) -> object:
        raise _api_error(status_code, "client error")

    fake_client = _FakeClient(_handler)
    monkeypatch.setattr(gemini_text, "_get_client", lambda _key: fake_client)

    try:
        result = gemini_text.generate_json("prompt", _DummySchema)
        assert result is None
        assert gemini_text.get_last_model_used() is None
        assert [m for m, _ in fake_client.models.calls] == ["m-1"]
        assert sleeps == []
    finally:
        get_settings.cache_clear()


def test_timeout_retries_then_falls_back_to_next_model(monkeypatch) -> None:
    """Timeouts retry twice on the first model and then succeed on the second model."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-test-key")
    monkeypatch.delenv("GEMINI_TEXT_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_TEXT_MODELS", "slow-model,fast-model")
    get_settings.cache_clear()

    sleeps: list[float] = []
    monkeypatch.setattr(gemini_text.time, "sleep", sleeps.append)

    def _handler(model: str, _call_num: int, _contents: str, _config: object) -> object:
        if model == "slow-model":
            raise TimeoutError("timed out")
        return SimpleNamespace(parsed=_DummySchema(value="fast"), text='{"value": "fast"}')

    fake_client = _FakeClient(_handler)
    monkeypatch.setattr(gemini_text, "_get_client", lambda _key: fake_client)

    try:
        result = gemini_text.generate_json("prompt", _DummySchema)
        assert result == _DummySchema(value="fast")
        assert gemini_text.get_last_model_used() == "fast-model"
        assert [m for m, _ in fake_client.models.calls] == [
            "slow-model",
            "slow-model",
            "slow-model",
            "fast-model",
        ]
        assert len(sleeps) == 2
    finally:
        get_settings.cache_clear()
