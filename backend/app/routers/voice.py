# OWNER: B
"""Gemini Live voice session, transcript, and call-end endpoints."""
import logging

from fastapi import APIRouter, HTTPException

from app.config import get_settings
from app.models import (
    TranscriptAppend,
    VoiceEndRequest,
    VoiceEndResponse,
    VoiceSessionRequest,
    VoiceSessionResponse,
)
from app.repo import get_repo
from app.services import voice

logger = logging.getLogger(__name__)

router = APIRouter()


@router.post("/api/voice/test-session")
def create_voice_test_session() -> dict:
    """Mint a temporary single-use Live API ephemeral token for Voice Lab."""
    if not get_settings().gemini_api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY not set")
    return voice.create_test_session()


@router.post("/api/voice/session", response_model=VoiceSessionResponse)
def create_voice_session(req: VoiceSessionRequest) -> VoiceSessionResponse:
    """Create a voice interaction and return a short-lived Live API ephemeral token."""
    if not get_settings().gemini_api_key:
        raise HTTPException(status_code=503, detail="GEMINI_API_KEY not set")
    repo = get_repo()
    try:
        return voice.create_session(repo, req)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Order not found") from exc
    except PermissionError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    except Exception as exc:
        logger.warning("voice.create_session failed: %s", type(exc).__name__)
        raise HTTPException(status_code=502, detail="Voice service unavailable") from exc


@router.post("/api/voice/{interaction_id}/transcript")
def append_transcript(interaction_id: str, req: TranscriptAppend) -> dict:
    """Append one or more transcript items to an active voice interaction."""
    repo = get_repo()
    try:
        count = voice.append_transcript(repo, interaction_id, req.items)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Interaction not found") from exc
    return {"ok": True, "count": count}


@router.post("/api/voice/{interaction_id}/end", response_model=VoiceEndResponse)
def end_voice_session(interaction_id: str, req: VoiceEndRequest) -> VoiceEndResponse:
    """End a voice interaction and generate a Flash summary and outcome."""
    repo = get_repo()
    try:
        return voice.end_session(repo, interaction_id, req.reason)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Interaction not found") from exc
