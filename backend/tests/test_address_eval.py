# OWNER: B
"""Tests for honest mode and per-model reporting in address_eval.py (no network)."""
import json
from pathlib import Path
from types import SimpleNamespace

from app.config import get_settings
from app.services import address, gemini_text
from google.genai import errors as genai_errors

from tests import address_eval


class _FakeModels:
    """Fake client.models for address_eval tests."""

    def __init__(self, handler) -> None:
        self._handler = handler

    def generate_content(self, *, model: str, contents: str, config: object) -> object:
        return self._handler(model, contents, config)


class _FakeClient:
    """Fake genai.Client for address_eval tests."""

    def __init__(self, handler) -> None:
        self.models = _FakeModels(handler)


def test_address_eval_mislabel_regression_all_fail_reports_fallback(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    """When GEMINI_API_KEY is set but every call fails, eval must report fallback, not gemini."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-live-key")
    monkeypatch.delenv("GEMINI_TEXT_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_TEXT_MODELS", "m-1,m-2")
    get_settings.cache_clear()

    monkeypatch.setattr(gemini_text.time, "sleep", lambda _secs: None)
    results_file = tmp_path / "address_eval_results.json"
    monkeypatch.setattr(address_eval, "RESULTS_PATH", results_file)

    def _always_503(_model: str, _contents: str, _config: object) -> object:
        raise genai_errors.APIError(503, {"error": {"code": 503, "message": "unavailable"}})

    monkeypatch.setattr(gemini_text, "_get_client", lambda _key: _FakeClient(_always_503))

    try:
        summary = address_eval.run_eval(fallback_only=False)
        captured = capsys.readouterr().out

        assert summary["mode"] == "fallback"
        assert summary["gemini_ok"] == 0
        assert summary["fallback_used"] == 15
        assert summary["per_model_successes"] == {}
        assert "mode=fallback" in captured
        assert "mode=gemini" not in captured
        assert "gemini_ok=0" in captured
        assert "fallback_used=15" in captured

        saved = json.loads(results_file.read_text(encoding="utf-8"))
        assert saved["mode"] == "fallback"
        assert saved["gemini_ok"] == 0
        assert saved["fallback_used"] == 15
    finally:
        get_settings.cache_clear()


def test_address_eval_reports_gemini_and_per_model_successes(
    monkeypatch,
    tmp_path: Path,
    capsys,
) -> None:
    """When at least one Gemini call succeeds, eval reports mode=gemini and per-model counts."""
    monkeypatch.setenv("GEMINI_API_KEY", "fake-live-key")
    monkeypatch.delenv("GEMINI_TEXT_MODEL", raising=False)
    monkeypatch.setenv("GEMINI_TEXT_MODELS", "missing-model,backup-model")
    get_settings.cache_clear()

    monkeypatch.setattr(gemini_text.time, "sleep", lambda _secs: None)
    results_file = tmp_path / "address_eval_results.json"
    monkeypatch.setattr(address_eval, "RESULTS_PATH", results_file)

    def _handler(model: str, _contents: str, _config: object) -> object:
        if model == "missing-model":
            raise genai_errors.APIError(404, {"error": {"code": 404, "message": "not found"}})
        extracted = address.ExtractedAddress(
            flat_house="302",
            building="Shanti Apartments",
            landmark="Ganesh temple",
            city="Pune",
            pincode="411038",
        )
        return SimpleNamespace(parsed=extracted, text=extracted.model_dump_json())

    monkeypatch.setattr(gemini_text, "_get_client", lambda _key: _FakeClient(_handler))

    try:
        summary = address_eval.run_eval(fallback_only=False)
        captured = capsys.readouterr().out

        assert summary["mode"] == "gemini"
        assert summary["gemini_ok"] == 15
        assert summary["fallback_used"] == 0
        assert summary["per_model_successes"] == {"backup-model": 15}
        assert "mode=gemini" in captured
        assert "gemini_ok=15" in captured
        assert '"backup-model": 15' in captured
    finally:
        get_settings.cache_clear()
