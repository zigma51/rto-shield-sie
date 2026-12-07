# OWNER: A
"""Courier status and NDR event handling service."""
import logging

from app.models import CourierEvent, NdrCase, Order
from app.repo.base import Repo
from app.services import risk, timeline
from app.services.demo_templates import DEFAULT_POLICY

logger = logging.getLogger(__name__)

_ALLOWED_FROM: dict[str, set[str]] = {
    "SHIPPED": {"READY_TO_SHIP"},
    "OUT_FOR_DELIVERY": {"SHIPPED", "NDR"},
    "NDR": {"OUT_FOR_DELIVERY"},
    "DELIVERED": {"OUT_FOR_DELIVERY"},
    "RTO_INITIATED": {"OUT_FOR_DELIVERY", "NDR"},
}

_NDR_REASON_WORDS: dict[str, str] = {
    "CUSTOMER_UNAVAILABLE": "customer unavailable",
    "ADDRESS_NOT_FOUND": "address not found",
    "CUSTOMER_REFUSED": "customer refused",
    "PHONE_UNREACHABLE": "phone unreachable",
    "COD_NOT_READY": "COD not ready",
}

_REOPEN_NDR_STATUSES: set[str] = {
    "REATTEMPT_REQUESTED",
    "CUSTOMER_CONTACTED",
    "DISPUTE_FILED",
    "CLOSED",
}


class InvalidTransition(ValueError):
    """Raised when a courier event is not allowed in the order's current state."""


def _ndr_case_id(order_id: str) -> str:
    """Build an NDR case id from the trailing digits after the last hyphen."""
    suffix = order_id.rsplit("-", 1)[-1]
    digits = "".join(ch for ch in suffix if ch.isdigit())
    return f"NDR-{digits or suffix}"


def _reason_in_words(reason: str) -> str:
    """Format an NdrReason enum value as a short human-readable phrase."""
    return _NDR_REASON_WORDS.get(reason, reason.replace("_", " ").lower())


def handle_courier_event(repo: Repo, event: CourierEvent, simulated: bool) -> Order:
    """Apply a courier event to an order and open or update NDR cases."""
    order = repo.get_order(event.order_id)
    if order is None:
        raise KeyError(event.order_id)

    policy = repo.get_policy(order.merchant_id) or DEFAULT_POLICY

    allowed = _ALLOWED_FROM.get(event.status, set())
    if order.state not in allowed:
        raise InvalidTransition(f"{event.status} not allowed from {order.state}")

    base_detail = {"awb": event.awb, "courier_event_id": event.event_id}

    if event.status == "SHIPPED":
        order.state = "SHIPPED"
        order.courier_awb = event.awb
        repo.save_order(order)
        timeline.append_event(
            repo,
            order.order_id,
            type="SHIPPED",
            title=f"Shipped (AWB {event.awb})",
            channel="COURIER",
            source="courier_reported",
            actor="courier-partner",
            detail=base_detail,
            simulated=simulated,
        )
        logger.info("order_id=%s event_type=SHIPPED awb=%s", order.order_id, event.awb)

    elif event.status == "OUT_FOR_DELIVERY":
        order.state = "OUT_FOR_DELIVERY"
        repo.save_order(order)
        timeline.append_event(
            repo,
            order.order_id,
            type="OUT_FOR_DELIVERY",
            title="Out for delivery",
            channel="COURIER",
            source="courier_reported",
            actor="courier-partner",
            detail=base_detail,
            simulated=simulated,
        )
        logger.info("order_id=%s event_type=OUT_FOR_DELIVERY", order.order_id)

    elif event.status == "DELIVERED":
        order.state = "DELIVERED"
        if order.ndr_case is not None:
            order.ndr_case.status = "CLOSED"
        order.next_action = None
        repo.save_order(order)
        timeline.append_event(
            repo,
            order.order_id,
            type="DELIVERED",
            title="Delivered",
            channel="COURIER",
            source="courier_reported",
            actor="courier-partner",
            detail=base_detail,
            simulated=simulated,
        )
        logger.info("order_id=%s event_type=DELIVERED", order.order_id)

    elif event.status == "RTO_INITIATED":
        order.state = "RTO_INITIATED"
        if order.ndr_case is not None:
            order.ndr_case.status = "CLOSED"
        order.next_action = None
        repo.save_order(order)
        timeline.append_event(
            repo,
            order.order_id,
            type="RTO_INITIATED",
            title="Returned to origin",
            channel="COURIER",
            source="courier_reported",
            actor="courier-partner",
            detail=base_detail,
            simulated=simulated,
        )
        logger.info("order_id=%s event_type=RTO_INITIATED", order.order_id)

    elif event.status == "NDR":
        order.attempt_count += 1
        reason = event.ndr_reason or "CUSTOMER_UNAVAILABLE"
        if order.ndr_case is None:
            order.ndr_case = NdrCase(
                case_id=_ndr_case_id(order.order_id),
                order_id=order.order_id,
                status="OPEN",
                attempts=[],
                customer_statement=None,
                dispute_id=None,
                reattempt_requested_for=None,
                early_rto_requested=False,
            )
        order.ndr_case.attempts.append(
            {
                "attempt_no": order.attempt_count,
                "reason": reason,
                "courier_event_id": event.event_id,
                "ts": event.ts,
            }
        )
        if order.ndr_case.status in _REOPEN_NDR_STATUSES:
            order.ndr_case.status = "OPEN"
            order.ndr_case.reattempt_requested_for = None
        order.state = "NDR"
        order.next_action = "Contact customer about the failed delivery"
        repo.save_order(order)
        timeline.append_event(
            repo,
            order.order_id,
            type="NDR_RECEIVED",
            title=f"Delivery failed: {_reason_in_words(reason)}",
            channel="COURIER",
            source="courier_reported",
            actor="courier-partner",
            detail={**base_detail, "ndr_reason": reason},
            simulated=simulated,
        )
        logger.info(
            "order_id=%s event_type=NDR_RECEIVED attempt=%d reason=%s",
            order.order_id,
            order.attempt_count,
            reason,
        )
        risk.rescore(
            repo,
            order.order_id,
            "NDR_RECEIVED",
            "Delivery attempt failed",
            "courier_reported",
        )

        order = repo.get_order(order.order_id) or order
        if (
            policy.early_rto_enabled
            and order.attempt_count >= policy.early_rto_after_attempts
            and order.ndr_case is not None
            and order.ndr_case.customer_statement is None
        ):
            attempts = order.attempt_count
            order.ndr_case.early_rto_requested = True
            order.ndr_case.status = "EARLY_RTO_REQUESTED"
            repo.save_order(order)
            timeline.append_event(
                repo,
                order.order_id,
                type="EARLY_RTO_REQUESTED",
                title=f"Early return requested: no customer response after {attempts} attempts",
                channel="SYSTEM",
                source="system_observed",
                actor="policy-engine",
                detail={"attempts": attempts},
                simulated=simulated,
            )
            logger.info(
                "order_id=%s event_type=EARLY_RTO_REQUESTED attempts=%d",
                order.order_id,
                attempts,
            )

            order = repo.get_order(order.order_id) or order
            order.state = "RTO_INITIATED"
            order.next_action = None
            repo.save_order(order)
            timeline.append_event(
                repo,
                order.order_id,
                type="RTO_INITIATED",
                title="Return to origin started (early RTO)",
                channel="COURIER",
                source="system_observed",
                actor="policy-engine",
                detail={**base_detail, "attempts": attempts},
                simulated=simulated,
            )
            logger.info(
                "order_id=%s event_type=RTO_INITIATED early_rto=true attempts=%d",
                order.order_id,
                attempts,
            )

    final_order = repo.get_order(event.order_id)
    return final_order if final_order is not None else order
