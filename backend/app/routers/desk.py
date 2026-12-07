"""POST /api/desk/process — one entry point for text, voice-note and courier-webhook inputs."""
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel

from app.services import desk

router = APIRouter(prefix="/api/desk", tags=["desk"])


class TextReq(BaseModel):
    channel: str = "text"
    text: str | None = None
    payload: dict | None = None
    order_value_inr: int = 0
    payment_mode: str = "COD"
    city: str | None = None


@router.post("/process")
def process(req: TextReq) -> dict:
    if req.channel not in ("text", "webhook"):
        raise HTTPException(400, "use /process-voice for voice notes")
    return desk.process_inbound(req.channel, text=req.text, payload=req.payload,  # type: ignore[arg-type]
                                order_value_inr=req.order_value_inr, payment_mode=req.payment_mode,
                                city=req.city).model_dump()


@router.post("/process-voice")
async def process_voice(file: UploadFile = File(...), order_value_inr: int = Form(0),
                        payment_mode: str = Form("COD"), city: str | None = Form(None)) -> dict:
    try:
        return desk.process_inbound("voice", audio=await file.read(), order_value_inr=order_value_inr,
                                    payment_mode=payment_mode, city=city).model_dump()
    except RuntimeError as exc:
        raise HTTPException(503, str(exc)) from exc
