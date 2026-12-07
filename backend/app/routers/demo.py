# OWNER: A
"""Demo reset, sample order creation, courier simulator, and default merchant policy."""
import json
import threading
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, BackgroundTasks, HTTPException

from app.config import get_settings
from app.models import (
    CourierEvent,
    NewOrderRequest,
    NewOrderResponse,
    OkStateResponse,
    Order,
    ResetResponse,
    SimCourierRequest,
    TimelineEvent,
)
from app.repo import get_repo
from app.routers.webhooks import ingest_order
from app.security import sign
from app.services import courier, timeline
from app.services.demo_templates import DEFAULT_POLICY, incoming_for

router = APIRouter()

SEED_ORDERS_PATH = Path(__file__).resolve().parents[1] / "data" / "seed_orders.json"
_HERO_TEMPLATES = {"PRIYA_HERO", "RAHUL_NDR_HERO"}
_seq_lock = threading.Lock()
_seq_counter = 0


def _next_demo_seq() -> int:
    """Return the next monotonic integer for demo order template generation."""
    global _seq_counter
    with _seq_lock:
        _seq_counter += 1
        return _seq_counter


def _parse_order_num(order_id: str) -> int:
    """Extract the numeric suffix from an order id like RS-1077, or 0 if non-numeric."""
    if order_id.startswith("RS-"):
        suffix = order_id[3:]
        if suffix.isdigit():
            return int(suffix)
    return 0


@router.post("/api/demo/reset", response_model=ResetResponse)
def reset_demo() -> ResetResponse:
    """Wipe operational state, re-seed policy and seed_orders.json if present, and return count."""
    repo = get_repo()
    repo.reset_all()
    repo.save_policy(DEFAULT_POLICY)

    if not SEED_ORDERS_PATH.is_file():
        return ResetResponse(count=0)

    raw_seed = json.loads(SEED_ORDERS_PATH.read_text(encoding="utf-8"))
    orders = [Order.model_validate(item) for item in raw_seed.get("orders", [])]
    events = [TimelineEvent.model_validate(item) for item in raw_seed.get("events", [])]

    max_order_num = 0
    for order in orders:
        repo.save_order(order)
        max_order_num = max(max_order_num, _parse_order_num(order.order_id))

    for event in events:
        repo.append_event(event)

    if max_order_num > 0:
        repo.bump_counter(max_order_num)

    return ResetResponse(count=len(orders))


@router.post("/api/demo/new-order", response_model=NewOrderResponse)
def demo_new_order(
    req: NewOrderRequest,
    background_tasks: BackgroundTasks,
) -> NewOrderResponse:
    """Generate, sign, and ingest a demo order via the order webhook pipeline."""
    repo = get_repo()
    settings = get_settings()
    inc = incoming_for(req.template, _next_demo_seq())
    body = inc.model_dump_json().encode()
    sig = sign(body, settings.webhook_secret)
    resp = ingest_order(repo, body, sig, background_tasks)

    if req.template in _HERO_TEMPLATES:
        order = repo.get_order(resp.order_id)
        if order is not None:
            order.is_demo_hero = True
            repo.save_order(order)

    return NewOrderResponse(order_id=resp.order_id)


@router.post("/api/sim/courier", response_model=OkStateResponse)
def sim_courier(req: SimCourierRequest) -> OkStateResponse:
    """Emit a simulated courier event and apply it directly to the order."""
    repo = get_repo()
    order = repo.get_order(req.order_id)
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")

    digits = "".join(ch for ch in order.order_id if ch.isdigit())
    awb = order.courier_awb or f"AWB{digits.zfill(10)}"
    event = CourierEvent(
        event_id=f"sim_{uuid4().hex[:10]}",
        order_id=req.order_id,
        awb=awb,
        status=req.status,
        ndr_reason=(req.ndr_reason or "CUSTOMER_UNAVAILABLE") if req.status == "NDR" else None,
        ts=timeline.now_iso(),
    )
    try:
        updated = courier.handle_courier_event(repo, event, simulated=True)
    except courier.InvalidTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return OkStateResponse(ok=True, state=updated.state)
