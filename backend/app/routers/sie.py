"""Endpoints that expose the SIE-backed capabilities for the demo and for judges."""
from fastapi import APIRouter, File, HTTPException, UploadFile
from pydantic import BaseModel

from app.services import locality, outbound_guard, sie, transcribe

router = APIRouter(prefix="/api/sie", tags=["sie"])


class LocalityReq(BaseModel):
    raw: str
    city: str | None = None


class GuardReq(BaseModel):
    text: str
    commits_money: bool = False
    approved: bool = False


@router.get("/status")
def status() -> dict:
    return {"configured": sie.available()}


@router.post("/locality")
def locality_match(req: LocalityReq) -> dict:
    return locality.match_locality(req.raw, req.city).model_dump()


@router.post("/guard")
def guard(req: GuardReq) -> dict:
    return outbound_guard.check_outbound(req.text, commits_money=req.commits_money,
                                         approved=req.approved).model_dump()


@router.post("/voice-note")
async def voice_note(file: UploadFile = File(...), language: str | None = None) -> dict:
    """Transcribe a voice note with SIE, then match any locality it mentions."""
    try:
        t = transcribe.transcribe(await file.read(), file.filename or "note.ogg", language)
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
    return {"transcript": t, "locality": locality.match_locality(t["text"]).model_dump()}
