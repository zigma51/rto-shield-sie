# OWNER: A
"""Order ingestion and processing pipeline.

Design principle: Gemini proposes; typed tools, merchant policy and the audit trail decide.
"""
import logging

from app.config import get_settings
from app.models import Order, RiskChange
from app.repo.base import Repo
from app.services import address, risk, timeline
from app.services import policy as policy_svc
from app.services.demo_templates import DEFAULT_POLICY

logger = logging.getLogger(__name__)


def process_new_order(repo: Repo, order_id: str) -> Order:
    """Analyze address, score risk, and route a newly received order."""
    order = repo.get_order(order_id)
    if order is None:
        raise ValueError(f"Order not found: {order_id}")

    merchant_policy = repo.get_policy(order.merchant_id) or DEFAULT_POLICY

    try:
        analyzed = address.analyze(order.address.raw, order.address.city, order.address.pincode)
    except NotImplementedError:
        logger.info(
            "order_id=%s event_type=ADDRESS_ANALYZED address analysis not available yet",
            order.order_id,
        )
    else:
        order.address = analyzed
        order.address_status = (
            "VERIFIED" if not analyzed.missing_fields and not analyzed.issues else "NEEDS_REVIEW"
        )
        repo.save_order(order)
        timeline.append_event(
            repo,
            order.order_id,
            type="ADDRESS_ANALYZED",
            title="Address analyzed",
            channel="SYSTEM",
            source="model_inferred",
            actor=get_settings().gemini_text_model,
            detail={
                "missing_fields": analyzed.missing_fields,
                "issues": analyzed.issues,
                "completeness_score": analyzed.completeness_score,
            },
        )
        order = repo.get_order(order_id) or order

    try:
        assessment = risk.score(order, merchant_policy)
    except NotImplementedError:
        logger.info("order_id=%s event_type=RISK_SCORED risk scoring not available yet", order.order_id)
        return repo.get_order(order_id) or order
    else:
        order.risk = assessment
        order.risk_history = [
            RiskChange(
                at=assessment.scored_at,
                trigger="ORDER_RECEIVED",
                trigger_label="Order received",
                source="model_inferred",
                from_score=None,
                from_band=None,
                to_score=assessment.score,
                to_band=assessment.band,
                method=assessment.method,
                ml_score=assessment.ml_score,
                rules_score=assessment.rules_score,
                reasons_added=assessment.reasons,
                reasons_removed=[],
            )
        ]
        order.state = "SCORED"
        repo.save_order(order)
        actor = "bigquery-ml" if assessment.method.startswith("bqml") else "rules-engine"
        timeline.append_event(
            repo,
            order.order_id,
            type="RISK_SCORED",
            title=f"Risk scored as {assessment.band}",
            channel="SYSTEM",
            source="model_inferred",
            actor=actor,
            detail={
                "score": assessment.score,
                "band": assessment.band,
                "ml_score": assessment.ml_score,
                "rules_score": assessment.rules_score,
                "method": assessment.method,
            },
        )
        order = repo.get_order(order_id) or order

    try:
        order = policy_svc.route(repo, order, merchant_policy)
    except NotImplementedError:
        logger.info("order_id=%s event_type=ROUTED policy routing not available yet", order.order_id)

    return repo.get_order(order_id) or order
