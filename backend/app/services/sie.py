"""Thin, lazily-created Superlinked SIE client shared by every SIE-backed capability.

SIE is used for: locality matching (encode + score), address entity extraction (extract),
outbound-message guarding (guard model) and voice-note transcription (Whisper).
If no key is configured every caller degrades to its deterministic fallback and says so.
"""
import logging
from typing import Any

from app.config import get_settings

logger = logging.getLogger(__name__)

_client: Any = None


def set_client_for_tests(client: Any) -> None:
    """Inject a fake client (tests / offline demos)."""
    global _client
    _client = client


def available() -> bool:
    s = get_settings()
    return _client is not None or bool(s.sie_api_key or s.sie_base_url)


def get_client() -> Any:
    """Return a cached SIEClient. SIEClient() reads SIE_API_KEY and uses SIE Serverless."""
    global _client
    if _client is None:
        if not available():
            raise RuntimeError("SIE not configured (set SIE_API_KEY or SIE_BASE_URL)")
        from sie_sdk import SIEClient

        s = get_settings()
        _client = SIEClient(s.sie_base_url) if s.sie_base_url else SIEClient(api_key=s.sie_api_key)
    return _client


def item(**kwargs: Any) -> dict:
    """Items are plain dicts, e.g. item(text='...')."""
    return kwargs
