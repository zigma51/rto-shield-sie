# OWNER: A
"""Simulated payment link creation and verified callback processing.

Design principle: Gemini proposes; typed tools, merchant policy and the audit trail decide.
"""
import logging
import uuid

from app.config import get_settings
from app.models import Offer, Order, PaymentEvent, PaymentWebhookResponse
from app.repo.base import Repo
from app.services import policy as policy_service
from app.services import risk, timeline
from app.services.demo_templates import DEFAULT_POLICY

logger = logging.getLogger(__name__)


def create_link(repo: Repo, order: Order, offer: Offer) -> dict:
    """Create and persist a simulated payment link for an approved offer."""
    link_id = "lnk_" + uuid.uuid4().hex[:10]
    if offer.type == "PREPAID_DISCOUNT":
        amount_inr = max(order.order_value_inr - offer.value_inr, 1)
    elif offer.type == "PARTIAL_COD":
        amount_inr = offer.value_inr
    else:
        raise ValueError(f"Unsupported offer type: {offer.type}")

    base_url = get_settings().public_base_url.rstrip("/")
    url = f"{base_url}/pay/{link_id}"
    link = {
        "link_id": link_id,
        "order_id": order.order_id,
        "offer_id": offer.offer_id,
        "amount_inr": amount_inr,
        "offer_type": offer.type,
        "url": url,
        "status": "CREATED",
        "created_at": timeline.now_iso(),
    }
    repo.save_payment_link(link)
    return link


def apply_callback(repo: Repo, event: PaymentEvent) -> PaymentWebhookResponse:
    """Process a verified, deduplicated payment webhook callback."""
    link = repo.get_payment_link(event.link_id)
    if link is None:
        return PaymentWebhookResponse(ok=False)

    order = repo.get_order(link["order_id"])
    if order is None:
        return PaymentWebhookResponse(ok=False)

    merchant_policy = repo.get_policy(order.merchant_id) or DEFAULT_POLICY
    timeline.append_event(
        repo,
        order.order_id,
        type="PAYMENT_CALLBACK",
        title=f"Payment callback received ({event.status})",
        channel="PAYMENT",
        source="system_observed",
        actor="payment-provider-sim",
        detail={
            "status": event.status,
            "amount_inr": event.amount_inr,
            "link_id": event.link_id,
        },
        simulated=True,
    )
    logger.info(
        "order_id=%s event_type=PAYMENT_CALLBACK status=%s link_id=%s",
        order.order_id,
        event.status,
        event.link_id,
    )
    order = repo.get_order(order.order_id) or order

    if event.status == "FAILED":
        order.payment.status = "FAILED"
        repo.save_order(order)
        link["status"] = "FAILED"
        repo.save_payment_link(link)
        risk.rescore(repo, order.order_id, "PAYMENT_FAILED", "Payment failed", "system_observed")
        return PaymentWebhookResponse(ok=True, payment_status="FAILED")

    if event.amount_inr != link["amount_inr"]:
        logger.warning(
            "order_id=%s event_type=PAYMENT_CALLBACK amount_mismatch expected=%s got=%s",
            order.order_id,
            link["amount_inr"],
            event.amount_inr,
        )
        return PaymentWebhookResponse(ok=False, payment_status=order.payment.status)

    now = timeline.now_iso()
    order.payment.status = "PAID"
    order.payment.paid_at = now
    order.payment.amount_inr = link["amount_inr"]
    order.payment.mode = (
        "PREPAID" if link.get("offer_type") == "PREPAID_DISCOUNT" else "PARTIAL_COD"
    )
    repo.save_order(order)

    link["status"] = "PAID"
    repo.save_payment_link(link)

    timeline.append_event(
        repo,
        order.order_id,
        type="PAYMENT_CONFIRMED",
        title=f"Payment confirmed: ₹{link['amount_inr']}",
        channel="PAYMENT",
        source="system_observed",
        actor="payment-provider-sim",
        detail={
            "link_id": event.link_id,
            "amount_inr": link["amount_inr"],
            "mode": order.payment.mode,
        },
        simulated=True,
    )
    logger.info(
        "order_id=%s event_type=PAYMENT_CONFIRMED link_id=%s amount_inr=%s",
        order.order_id,
        event.link_id,
        link["amount_inr"],
    )
    risk.rescore(repo, order.order_id, "PAYMENT_CONFIRMED", "Payment confirmed", "system_observed")

    fresh_order = repo.get_order(order.order_id) or order
    policy_service.apply_ready_rule(repo, fresh_order, merchant_policy)
    return PaymentWebhookResponse(ok=True, payment_status="PAID")
