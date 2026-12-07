# OWNER: B
"""WhatsApp-sim customer message endpoint."""
from fastapi import APIRouter, HTTPException

from app.models import MessageRequest, MessageResponse
from app.repo import get_repo
from app.services import whatsapp

router = APIRouter()


@router.post("/api/orders/{order_id}/messages", response_model=MessageResponse)
def post_message(order_id: str, req: MessageRequest) -> MessageResponse:
    """Handle a simulated WhatsApp customer reply for an order."""
    repo = get_repo()
    try:
        return whatsapp.handle_message(repo, order_id, req.text)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Order not found") from exc
