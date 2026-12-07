"""Voice-note transcription through SIE (Whisper), via the OpenAI-compatible endpoint."""
import httpx

from app.config import get_settings
from app.services import sie

_URL = "https://api.superlinked.com"


def transcribe(audio: bytes, filename: str = "note.ogg", language: str | None = None) -> dict:
    """Return {'text', 'language', 'sie_model'}. Raises RuntimeError when SIE is not configured."""
    if not sie.available():
        raise RuntimeError("SIE not configured")
    s = get_settings()
    base = (s.sie_base_url or _URL).rstrip("/")
    data = {"model": s.sie_asr_model, **({"language": language} if language else {})}
    r = httpx.post(f"{base}/v1/audio/transcriptions", data=data, files={"file": (filename, audio)},
                   headers={"Authorization": f"Bearer {s.sie_api_key}"} if s.sie_api_key else {}, timeout=120)
    r.raise_for_status()
    body = r.json()
    return {"text": body.get("text", ""), "language": body.get("language", language), "sie_model": s.sie_asr_model}
