# OWNER: A
"""Orders list, detail, and merchant action endpoints."""
import logging
import random

from fastapi import APIRouter, HTTPException

from app.models import OrderActionRequest, OrderDetailResponse, OrderResponse, OrdersResponse
from app.repo import get_repo
from app.services import policy as policy_svc
from app.services import timeline
from app.services.demo_templates import DEFAULT_POLICY

logger = logging.getLogger(__name__)
router = APIRouter()

_TERMINAL_STATES = {"CANCELLED", "DELIVERED", "RTO_INITIATED"}
_APPROVE_COD_STATES = {"AWAITING_CONFIRMATION", "AWAITING_CALL", "HELD_FOR_REVIEW"}
_CANCEL_DISALLOWED_STATES = {"SHIPPED", "OUT_FOR_DELIVERY", "NDR", "DELIVERED", "RTO_INITIATED"}


@router.get("/api/orders", response_model=OrdersResponse)
def list_orders(
    state: str | None = None,
    band: str | None = None,
    limit: int = 50,
) -> OrdersResponse:
    """List orders filtered by optional state and risk band."""
    repo = get_repo()
    return OrdersResponse(orders=repo.list_orders(state=state, band=band, limit=limit))


@router.get("/api/orders/{order_id}", response_model=OrderDetailResponse)
def get_order_detail(order_id: str) -> OrderDetailResponse:
    """Return an order with its timeline events and interactions."""
    repo = get_repo()
    order = repo.get_order(order_id)
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")
    return OrderDetailResponse(
        order=order,
        events=repo.list_events(order_id),
        interactions=repo.list_interactions(order_id),
    )


def _reject_state(action: str, state: str) -> None:
    """Raise HTTP 409 for an action disallowed in the current order state."""
    raise HTTPException(
        status_code=409,
        detail=f"Action {action} not allowed in state {state}",
    )


@router.post("/api/orders/{order_id}/actions", response_model=OrderResponse)
def order_action(order_id: str, req: OrderActionRequest) -> OrderResponse:
    """Apply a merchant override or simulation action to an order."""
    repo = get_repo()
    order = repo.get_order(order_id)
    if order is None:
        raise HTTPException(status_code=404, detail="Order not found")

    if req.action == "APPROVE_COD":
        if order.state not in _APPROVE_COD_STATES:
            _reject_state(req.action, order.state)
        order.payment.status = "COD_APPROVED"
        order.intent_status = "CONFIRMED"
        order.state = "READY_TO_SHIP"
        repo.save_order(order)
        detail = {"note": req.note} if req.note is not None else {}
        timeline.append_event(
            repo,
            order_id,
            type="MERCHANT_OVERRIDE",
            title="Merchant approved COD",
            channel="DASHBOARD",
            source="merchant_action",
            actor="merchant",
            detail=detail,
        )
        logger.info("order_id=%s event_type=MERCHANT_OVERRIDE action=APPROVE_COD", order_id)

    elif req.action == "HOLD":
        if order.state in _TERMINAL_STATES:
            _reject_state(req.action, order.state)
        order.state = "HELD_FOR_REVIEW"
        repo.save_order(order)
        detail = {"note": req.note} if req.note is not None else {}
        timeline.append_event(
            repo,
            order_id,
            type="HELD_FOR_REVIEW",
            title="Held by merchant",
            channel="DASHBOARD",
            source="merchant_action",
            actor="merchant",
            detail=detail,
        )
        logger.info("order_id=%s event_type=HELD_FOR_REVIEW action=HOLD", order_id)

    elif req.action == "CANCEL":
        if order.state in _CANCEL_DISALLOWED_STATES:
            _reject_state(req.action, order.state)
        order.state = "CANCELLED"
        repo.save_order(order)
        detail = {"note": req.note} if req.note is not None else {}
        timeline.append_event(
            repo,
            order_id,
            type="MERCHANT_OVERRIDE",
            title="Cancelled by merchant",
            channel="DASHBOARD",
            source="merchant_action",
            actor="merchant",
            detail=detail,
        )
        logger.info("order_id=%s event_type=MERCHANT_OVERRIDE action=CANCEL", order_id)

    elif req.action == "DISPATCH":
        if order.state != "READY_TO_SHIP":
            _reject_state(req.action, order.state)
        awb = f"AWB{random.randint(0, 9_999_999_999):010d}"
        order.state = "SHIPPED"
        order.courier_awb = awb
        repo.save_order(order)
        detail = {"awb": awb}
        if req.note is not None:
            detail["note"] = req.note
        timeline.append_event(
            repo,
            order_id,
            type="SHIPPED",
            title="Handed to courier",
            channel="COURIER",
            source="courier_reported",
            actor="courier-sim",
            detail=detail,
            simulated=True,
        )
        logger.info("order_id=%s event_type=SHIPPED awb=%s", order_id, awb)

    elif req.action == "FAST_FORWARD_NO_REPLY":
        merchant_policy = repo.get_policy(order.merchant_id) or DEFAULT_POLICY
        try:
            order = policy_svc.escalate(repo, order, merchant_policy)
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail="TODO(A2)") from exc

    updated = repo.get_order(order_id) or order
    return OrderResponse(order=updated)
