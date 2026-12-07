# OWNER: A
"""Merchant policy routing, ready-rule, and escalation engine.

Design principle: Gemini proposes; typed tools, merchant policy and the audit trail decide.
"""
import logging

from app.models import MerchantPolicy, Order, OrderState
from app.repo.base import Repo
from app.services import risk, timeline, whatsapp

logger = logging.getLogger(__name__)

_READY_ELIGIBLE_STATES: set[str] = {
    "AWAITING_CONFIRMATION",
    "AWAITING_CALL",
    "HELD_FOR_REVIEW",
}
_READY_ADDRESS_STATUSES: set[str] = {"VERIFIED", "CORRECTED"}
_ESCALATION_TRANSITIONS: dict[str, tuple[OrderState, str]] = {
    "AWAITING_CONFIRMATION": ("AWAITING_CALL", "Call customer"),
    "AWAITING_CALL": ("HELD_FOR_REVIEW", "Merchant review needed"),
}


def route(repo: Repo, order: Order, policy: MerchantPolicy) -> Order:
    """Route a scored order onto the risk ladder."""
    _ = policy
    if order.state != "SCORED":
        return order
    if order.risk is None:
        raise ValueError(f"Order {order.order_id} has no risk assessment")

    band = order.risk.band
    approve_cod = False

    if band == "LOW":
        order.state = "READY_TO_SHIP"
        order.next_action = None
        if order.payment.mode == "COD":
            order.payment.status = "COD_APPROVED"
            approve_cod = True
    elif band == "MEDIUM":
        order.state = "AWAITING_CONFIRMATION"
        order.next_action = "Waiting for WhatsApp confirmation"
    elif band == "HIGH":
        order.state = "AWAITING_CALL"
        order.next_action = "Call customer"
    else:
        order.state = "HELD_FOR_REVIEW"
        order.next_action = "Merchant review needed"

    repo.save_order(order)
    timeline.append_event(
        repo,
        order.order_id,
        type="ROUTED",
        title=f"Routed to {order.state}",
        channel="SYSTEM",
        source="system_observed",
        actor="policy-engine",
        detail={"band": band, "state": order.state},
    )
    logger.info("order_id=%s event_type=ROUTED band=%s state=%s", order.order_id, band, order.state)

    if approve_cod:
        timeline.append_event(
            repo,
            order.order_id,
            type="COD_APPROVED",
            title="COD approved",
            channel="SYSTEM",
            source="system_observed",
            actor="policy-engine",
            detail={"band": band},
        )
        logger.info("order_id=%s event_type=COD_APPROVED band=%s", order.order_id, band)

    if band == "LOW":
        timeline.append_event(
            repo,
            order.order_id,
            type="READY_TO_SHIP",
            title="Order ready to ship",
            channel="SYSTEM",
            source="system_observed",
            actor="policy-engine",
            detail={"band": band, "payment_status": order.payment.status},
        )
        logger.info("order_id=%s event_type=READY_TO_SHIP band=%s", order.order_id, band)
    elif band == "MEDIUM":
        current = repo.get_order(order.order_id) or order
        try:
            whatsapp.send_opener(repo, current)
        except Exception as exc:
            logger.warning(
                "order_id=%s event_type=ROUTED whatsapp_opener_error=%s",
                order.order_id,
                type(exc).__name__,
            )

    return repo.get_order(order.order_id) or order


def apply_ready_rule(repo: Repo, order: Order, policy: MerchantPolicy) -> Order:
    """Transition an order to READY_TO_SHIP when all policy conditions are met."""
    if order.state not in _READY_ELIGIBLE_STATES:
        return order

    if order.intent_status == "DECLINED":
        order.state = "CANCELLED"
        order.next_action = None
        order.updated_at = timeline.now_iso()
        repo.save_order(order)
        logger.info("order_id=%s event_type=CANCELLED intent_status=DECLINED", order.order_id)
        return order

    cod_allowed = (
        order.payment.mode == "COD"
        and order.risk is not None
        and risk.highest_band(order) in policy.allow_cod_bands
    )
    payment_ok = order.payment.status == "PAID" or cod_allowed
    ready = (
        order.intent_status == "CONFIRMED"
        and order.address_status in _READY_ADDRESS_STATUSES
        and payment_ok
    )
    if not ready:
        return order

    approve_cod = order.payment.mode == "COD" and order.payment.status != "PAID"
    if approve_cod:
        order.payment.status = "COD_APPROVED"
    order.state = "READY_TO_SHIP"
    order.next_action = None
    repo.save_order(order)

    if approve_cod:
        timeline.append_event(
            repo,
            order.order_id,
            type="COD_APPROVED",
            title="COD approved",
            channel="SYSTEM",
            source="system_observed",
            actor="policy-engine",
            detail={"band": order.risk.band if order.risk else None},
        )
        logger.info("order_id=%s event_type=COD_APPROVED", order.order_id)

    timeline.append_event(
        repo,
        order.order_id,
        type="READY_TO_SHIP",
        title="Order ready to ship",
        channel="SYSTEM",
        source="system_observed",
        actor="policy-engine",
        detail={
            "payment_mode": order.payment.mode,
            "payment_status": order.payment.status,
        },
    )
    logger.info("order_id=%s event_type=READY_TO_SHIP", order.order_id)
    return repo.get_order(order.order_id) or order


def escalate(repo: Repo, order: Order, policy: MerchantPolicy) -> Order:
    """Escalate an unconfirmed order one step up the risk ladder."""
    _ = policy
    transition = _ESCALATION_TRANSITIONS.get(order.state)
    if transition is None:
        return order

    prev_state = order.state
    new_state, next_action = transition
    order.state = new_state
    order.next_action = next_action
    repo.save_order(order)

    timeline.append_event(
        repo,
        order.order_id,
        type="ESCALATED",
        title=f"Escalated to {new_state}",
        channel="SYSTEM",
        source="system_observed",
        actor="policy-engine",
        detail={"from": prev_state, "to": new_state},
    )
    logger.info(
        "order_id=%s event_type=ESCALATED from=%s to=%s",
        order.order_id,
        prev_state,
        new_state,
    )
    return repo.get_order(order.order_id) or order
