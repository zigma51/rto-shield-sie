"""Voice-note transcription through SIE (Whisper).

Primary path: SDK `extract` with an audio item (verified live). Fallback: the OpenAI-compatible
/v1/audio/transcriptions endpoint. The audio container format is detected from the bytes,
because a mismatched filename extension makes the HTTP endpoint reject the upload.
"""
import httpx

from app.config import get_settings
from app.services import sie

_URL = "https://api.superlinked.com"


def detect_format(audio: bytes, filename: str = "") -> str:
    if audio[:4] == b"RIFF":
        return "wav"
    if audio[:4] == b"OggS":
        return "ogg"
    if audio[:4] == b"fLaC":
        return "flac"
    if audio[:3] == b"ID3" or audio[:2] in (b"\xff\xfb", b"\xff\xf3", b"\xff\xf2"):
        return "mp3"
    if audio[4:8] == b"ftyp":
        return "m4a"
    return filename.rsplit(".", 1)[-1].lower() if "." in filename else "ogg"


def transcribe(audio: bytes, filename: str = "", language: str | None = None) -> dict:
    """Return {'text', 'language', 'sie_model'}. Raises RuntimeError when SIE is not configured."""
    if not sie.available():
        raise RuntimeError("SIE not configured")
    s = get_settings()
    fmt = detect_format(audio, filename)
    try:
        res = sie.get_client().extract(s.sie_asr_model, {"audio": {"data": audio, "format": fmt}})
        data = res.get("data") or {}
        return {"text": str(data.get("text", "")).strip(), "language": data.get("language", language),
                "sie_model": s.sie_asr_model}
    except Exception:  # noqa: BLE001 - fall back to the HTTP endpoint
        base = (s.sie_base_url or _URL).rstrip("/")
        form = {"model": s.sie_asr_model, **({"language": language} if language else {})}
        r = httpx.post(f"{base}/v1/audio/transcriptions", data=form, files={"file": (f"note.{fmt}", audio)},
                       headers={"Authorization": f"Bearer {s.sie_api_key}"} if s.sie_api_key else {}, timeout=120)
        r.raise_for_status()
        body = r.json()
        return {"text": body.get("text", "").strip(), "language": body.get("language", language),
                "sie_model": s.sie_asr_model}
