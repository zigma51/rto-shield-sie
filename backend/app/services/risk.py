# OWNER: A
"""COD risk scoring service (BigQuery ML + rules).

Design principle: Gemini proposes; typed tools, merchant policy and the audit trail decide.
"""
import logging
from datetime import UTC, datetime, timedelta, timezone

from google.cloud import bigquery

from app.config import get_settings
from app.models import (
    MerchantPolicy,
    Order,
    RiskAssessment,
    RiskBand,
    RiskChange,
    RiskReason,
    Source,
)
from app.services import address as address_svc
from app.services import timeline
from app.services.demo_templates import DEFAULT_POLICY

logger = logging.getLogger(__name__)

_IST = timezone(timedelta(hours=5, minutes=30))
_BQ_TIMEOUT_SECONDS = 3.0
_RESCORE_BQ_TIMEOUT_SECONDS = 2.0
_BAND_ORDER: dict[RiskBand, int] = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "VERY_HIGH": 3}
_PAYMENT_BASELINES: dict[str, float] = {
    "COD": 0.25,
    "PARTIAL_COD": 0.12,
    "PREPAID": 0.02,
}


def _load_pincodes_safe() -> dict:
    """Load pincodes mapping from address service when available, else empty dict."""
    load_fn = getattr(address_svc, "load_pincodes", None)
    if not callable(load_fn):
        return {}
    try:
        data = load_fn()
    except NotImplementedError:
        return {}
    return data if isinstance(data, dict) else {}


def _order_hour_ist(created_at: str) -> int | None:
    """Parse an ISO-8601 timestamp and return its hour in IST (0-23), or None on failure."""
    try:
        dt = datetime.fromisoformat(created_at)
    except (ValueError, TypeError):
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(_IST).hour


def band_for(score: float, thresholds: dict) -> RiskBand:
    """Map a risk score in [0, 1] to a RiskBand using merchant thresholds."""
    if score < thresholds["medium"]:
        return "LOW"
    if score < thresholds["high"]:
        return "MEDIUM"
    if score < thresholds["very_high"]:
        return "HIGH"
    return "VERY_HIGH"


def highest_band(order: Order) -> RiskBand:
    """Return the highest risk band seen across current risk and risk_history, or LOW."""
    bands: list[RiskBand] = [c.to_band for c in order.risk_history]
    if order.risk is not None:
        bands.append(order.risk.band)
    if not bands:
        return "LOW"
    return max(bands, key=lambda b: _BAND_ORDER[b])


def compute_rules(order: Order) -> tuple[float, list[RiskReason]]:
    """Compute a deterministic, explainable rule-based COD risk score and top reasons."""
    baseline = _PAYMENT_BASELINES.get(order.payment.mode, 0.25)
    reasons: list[RiskReason] = []
    is_prepaid = order.payment.mode == "PREPAID"

    if not is_prepaid and order.customer.prior_orders == 0:
        reasons.append(
            RiskReason(
                code="FIRST_ORDER",
                label="First order from this customer",
                weight=0.15,
            )
        )

    if order.customer.prior_rto >= 1:
        rto_weight = round(min(0.20 * order.customer.prior_rto, 0.40), 2)
        reasons.append(
            RiskReason(
                code="PRIOR_RTO",
                label="Previous returned orders",
                weight=rto_weight,
            )
        )

    if not is_prepaid:
        if "flat_house" in order.address.missing_fields:
            reasons.append(
                RiskReason(
                    code="ADDRESS_MISSING_FLAT",
                    label="Flat / house number missing",
                    weight=0.20,
                )
            )
        if "landmark" in order.address.missing_fields:
            reasons.append(
                RiskReason(
                    code="ADDRESS_MISSING_LANDMARK",
                    label="Landmark missing",
                    weight=0.05,
                )
            )
        if "PINCODE_CITY_MISMATCH" in order.address.issues:
            reasons.append(
                RiskReason(
                    code="PINCODE_CITY_MISMATCH",
                    label="Pincode and city don't match",
                    weight=0.15,
                )
            )
        if "PINCODE_INVALID" in order.address.issues:
            reasons.append(
                RiskReason(
                    code="PINCODE_INVALID",
                    label="Pincode looks invalid",
                    weight=0.10,
                )
            )

        pincodes = _load_pincodes_safe()
        pin = order.address.pincode
        if pin and pin in pincodes:
            tier = pincodes[pin].get("rto_tier")
            if tier == 2:
                reasons.append(
                    RiskReason(
                        code="HIGH_RTO_AREA",
                        label="High-return area",
                        weight=0.10,
                    )
                )
            elif tier == 1:
                reasons.append(
                    RiskReason(
                        code="HIGH_RTO_AREA",
                        label="High-return area",
                        weight=0.05,
                    )
                )

        if order.order_value_inr > 2500:
            reasons.append(
                RiskReason(
                    code="HIGH_VALUE",
                    label="High order value",
                    weight=0.07,
                )
            )

        hour_ist = _order_hour_ist(order.created_at)
        if hour_ist is not None and hour_ist <= 5:
            reasons.append(
                RiskReason(
                    code="LATE_NIGHT",
                    label="Late-night order",
                    weight=0.05,
                )
            )

    if order.intent_status == "CONFIRMED" and not is_prepaid:
        reasons.append(
            RiskReason(
                code="INTENT_CONFIRMED",
                label="Customer confirmed the order",
                weight=-0.10,
            )
        )
    elif order.intent_status == "DECLINED":
        reasons.append(
            RiskReason(
                code="INTENT_DECLINED",
                label="Customer declined the order",
                weight=0.20,
            )
        )

    if order.address_status == "CORRECTED" and not is_prepaid:
        reasons.append(
            RiskReason(
                code="ADDRESS_CORRECTED",
                label="Address corrected and read back",
                weight=-0.05,
            )
        )

    if order.payment.status == "FAILED":
        reasons.append(
            RiskReason(
                code="PAYMENT_FAILED",
                label="Online payment attempt failed",
                weight=0.10,
            )
        )

    ndr_attempts = len(order.ndr_case.attempts) if order.ndr_case else 0
    if ndr_attempts >= 1:
        reasons.append(
            RiskReason(
                code="NDR_ATTEMPTS",
                label="Failed delivery attempts",
                weight=round(min(0.10 * ndr_attempts, 0.30), 2),
            )
        )
    if ndr_attempts >= 2 and order.ndr_case is not None and order.ndr_case.customer_statement is None:
        reasons.append(
            RiskReason(
                code="NDR_NO_RESPONSE",
                label="No customer response after repeat failures",
                weight=0.10,
            )
        )

    if order.customer.prior_orders >= 3 and order.customer.prior_rto == 0:
        reasons.append(
            RiskReason(
                code="LOYAL_CUSTOMER",
                label="Repeat customer, no returns",
                weight=-0.15,
            )
        )

    raw_total = baseline + sum(reason.weight for reason in reasons)
    final_rules = round(max(0.0, min(1.0, raw_total)), 2)
    top_reasons = sorted(reasons, key=lambda r: abs(r.weight), reverse=True)[:5]
    return final_rules, top_reasons


def ml_score(order: Order, timeout: float = _BQ_TIMEOUT_SECONDS) -> float | None:
    """Query BigQuery ML for RTO probability of label 1, or return None on fallback."""
    settings = get_settings()
    if not settings.use_bqml or not settings.gcp_project:
        return None

    pincodes = _load_pincodes_safe()
    pin_entry = pincodes.get(order.address.pincode or "", {})
    pincode_rto_tier = int(pin_entry.get("rto_tier", 0))
    city_tier = int(pin_entry.get("city_tier", 1))
    hour_ist = _order_hour_ist(order.created_at)
    order_hour_ist = hour_ist if hour_ist is not None else 12
    num_items = sum(item.qty for item in order.items)

    query = (
        f"SELECT predicted_label_rto_probs FROM ML.PREDICT("
        f"MODEL `{settings.gcp_project}.{settings.bq_dataset}.cod_risk_model`, "
        "(SELECT "
        "@payment_mode AS payment_mode, "
        "@order_value_inr AS order_value_inr, "
        "@is_first_order AS is_first_order, "
        "@prior_orders AS prior_orders, "
        "@prior_rto_count AS prior_rto_count, "
        "@address_completeness AS address_completeness, "
        "@missing_flat AS missing_flat, "
        "@missing_landmark AS missing_landmark, "
        "@pincode_city_mismatch AS pincode_city_mismatch, "
        "@pincode_rto_tier AS pincode_rto_tier, "
        "@order_hour_ist AS order_hour_ist, "
        "@num_items AS num_items, "
        "@city_tier AS city_tier"
        "))"
    )
    params = [
        bigquery.ScalarQueryParameter("payment_mode", "STRING", order.payment.mode),
        bigquery.ScalarQueryParameter("order_value_inr", "INT64", int(order.order_value_inr)),
        bigquery.ScalarQueryParameter(
            "is_first_order", "INT64", 1 if order.customer.prior_orders == 0 else 0
        ),
        bigquery.ScalarQueryParameter("prior_orders", "INT64", int(order.customer.prior_orders)),
        bigquery.ScalarQueryParameter("prior_rto_count", "INT64", int(order.customer.prior_rto)),
        bigquery.ScalarQueryParameter(
            "address_completeness", "FLOAT64", float(order.address.completeness_score)
        ),
        bigquery.ScalarQueryParameter(
            "missing_flat", "INT64", 1 if "flat_house" in order.address.missing_fields else 0
        ),
        bigquery.ScalarQueryParameter(
            "missing_landmark", "INT64", 1 if "landmark" in order.address.missing_fields else 0
        ),
        bigquery.ScalarQueryParameter(
            "pincode_city_mismatch",
            "INT64",
            1 if "PINCODE_CITY_MISMATCH" in order.address.issues else 0,
        ),
        bigquery.ScalarQueryParameter("pincode_rto_tier", "INT64", pincode_rto_tier),
        bigquery.ScalarQueryParameter("order_hour_ist", "INT64", order_hour_ist),
        bigquery.ScalarQueryParameter("num_items", "INT64", num_items),
        bigquery.ScalarQueryParameter("city_tier", "INT64", city_tier),
    ]

    try:
        client = bigquery.Client(project=settings.gcp_project)
        job_config = bigquery.QueryJobConfig(query_parameters=params)
        job = client.query(query, job_config=job_config, timeout=timeout)
        rows = list(job.result(timeout=timeout))
        if not rows:
            logger.warning("order_id=%s event_type=RISK_SCORED bqml_error=EmptyResult", order.order_id)
            return None
        row = rows[0]
        probs = (
            row["predicted_label_rto_probs"]
            if hasattr(row, "__getitem__")
            else row.predicted_label_rto_probs
        )
        for entry in probs or []:
            label = entry["label"] if hasattr(entry, "__getitem__") else entry.label
            if label == 1:
                prob = entry["prob"] if hasattr(entry, "__getitem__") else entry.prob
                return float(prob)
        logger.warning("order_id=%s event_type=RISK_SCORED bqml_error=MissingLabel", order.order_id)
        return None
    except Exception as exc:
        logger.warning(
            "order_id=%s event_type=RISK_SCORED bqml_error=%s detail=%s",
            order.order_id,
            type(exc).__name__,
            str(exc)[:200],
        )
        return None


def _compute_assessment(
    order: Order,
    policy: MerchantPolicy,
    timeout: float = _BQ_TIMEOUT_SECONDS,
) -> RiskAssessment:
    """Compute a RiskAssessment blending BigQuery ML (when available) and rules."""
    rules, reasons = compute_rules(order)
    ml = ml_score(order, timeout=timeout)

    if ml is not None:
        final = round(max(0.0, min(1.0, 0.7 * ml + 0.3 * rules)), 2)
        method = "bqml+rules"
        model_version: str | None = "cod_risk_model"
    else:
        final = rules
        method = "rules_only"
        model_version = None

    band = band_for(final, policy.thresholds)
    return RiskAssessment(
        score=final,
        band=band,
        ml_score=ml,
        rules_score=rules,
        method=method,
        reasons=reasons,
        model_version=model_version,
        scored_at=timeline.now_iso(),
    )


def score(order: Order, policy: MerchantPolicy) -> RiskAssessment:
    """Compute COD risk score, band, and human-readable reasons."""
    return _compute_assessment(order, policy, timeout=_BQ_TIMEOUT_SECONDS)


def rescore(
    repo,
    order_id: str,
    trigger: str,
    trigger_label: str,
    source: Source,
) -> RiskAssessment | None:
    """Re-score an order after a verified signal and record risk change history."""
    try:
        order = repo.get_order(order_id)
        if order is None or order.risk is None:
            return None

        policy = repo.get_policy(order.merchant_id)
        if policy is None:
            policy = DEFAULT_POLICY

        old = order.risk
        old_codes = {r.code for r in old.reasons}
        if trigger == "NDR_STATEMENT_RECORDED" and "NDR_NO_RESPONSE" not in old_codes:
            return old

        new = _compute_assessment(order, policy, timeout=_RESCORE_BQ_TIMEOUT_SECONDS)
        if trigger in {"NDR_RECEIVED", "PAYMENT_FAILED", "INTENT_DECLINED"} and new.score < old.score:
            new = new.model_copy(
                update={
                    "score": old.score,
                    "band": band_for(old.score, policy.thresholds),
                }
            )
        new_codes = {r.code for r in new.reasons}
        changed = (new.score != old.score) or (new.band != old.band) or (new_codes != old_codes)
        if not changed:
            return old

        if not order.risk_history:
            order.risk_history.insert(
                0,
                RiskChange(
                    at=old.scored_at,
                    trigger="ORDER_RECEIVED",
                    trigger_label="Order received",
                    source="model_inferred",
                    from_score=None,
                    from_band=None,
                    to_score=old.score,
                    to_band=old.band,
                    method=old.method,
                    ml_score=old.ml_score,
                    rules_score=old.rules_score,
                    reasons_added=list(old.reasons),
                    reasons_removed=[],
                ),
            )

        reasons_added = [r for r in new.reasons if r.code not in old_codes]
        reasons_removed = [r for r in old.reasons if r.code not in new_codes]
        order.risk_history.append(
            RiskChange(
                at=timeline.now_iso(),
                trigger=trigger,
                trigger_label=trigger_label,
                source=source,
                from_score=old.score,
                from_band=old.band,
                to_score=new.score,
                to_band=new.band,
                method=new.method,
                ml_score=new.ml_score,
                rules_score=new.rules_score,
                reasons_added=reasons_added,
                reasons_removed=reasons_removed,
            )
        )

        order.risk = new
        repo.save_order(order)

        actor = "bigquery-ml" if new.method.startswith("bqml") else "rules-engine"
        timeline.append_event(
            repo,
            order.order_id,
            type="RISK_RESCORED",
            title=(
                f"Risk {old.band} {round(old.score * 100)}% → "
                f"{new.band} {round(new.score * 100)}%"
            ),
            channel="SYSTEM",
            source="model_inferred",
            actor=actor,
            detail={
                "trigger": trigger,
                "trigger_label": trigger_label,
                "from_score": old.score,
                "to_score": new.score,
                "reasons_added": [r.code for r in reasons_added],
                "reasons_removed": [r.code for r in reasons_removed],
            },
        )
        logger.info(
            "order_id=%s event_type=RISK_RESCORED trigger=%s from=%s to=%s",
            order.order_id,
            trigger,
            old.score,
            new.score,
        )
        return new
    except Exception as exc:
        logger.warning(
            "order_id=%s event_type=RISK_RESCORED rescore_error=%s",
            order_id,
            type(exc).__name__,
        )
        return None
