# OWNER: B
"""Tests for the temporary Voice Lab test-session endpoint."""
import pytest
from fastapi.testclient import TestClient


def test_voice_test_session_requires_api_key(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/voice/test-session returns 503 with empty GEMINI_API_KEY and makes no network call."""
    from app.config import get_settings

    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()

    resp = client.post("/api/voice/test-session")
    assert resp.status_code == 503
    assert resp.json() == {"detail": "GEMINI_API_KEY not set"}
