# OWNER: A
"""Dashboard overview and impact metrics endpoints."""
import functools
import json
from pathlib import Path

from fastapi import APIRouter

from app.models import MetricsOverview
from app.repo import get_repo

router = APIRouter()

IMPACT_METRICS_PATH = Path(__file__).resolve().parents[1] / "data" / "impact_metrics.json"
MODEL_EVAL_PATH = Path(__file__).resolve().parents[1] / "data" / "model_eval.json"
_AWAITING_STATES = {"AWAITING_CONFIRMATION", "AWAITING_CALL", "HELD_FOR_REVIEW"}
_CLOSED_NDR_STATUSES = {"CLOSED", "EARLY_RTO_REQUESTED"}


@functools.lru_cache(maxsize=1)
def _load_impact_metrics(path: Path) -> dict:
    """Read and cache simulated impact metrics JSON from disk."""
    if not path.is_file():
        return {"label": "Impact data unavailable", "items": []}
    return json.loads(path.read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def _load_model_eval(path: Path) -> dict | None:
    """Read and cache BigQuery ML evaluation summary from disk, or None if missing."""
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    return {
        "type": raw["model_type"],
        "auc": raw["metrics"]["roc_auc"],
        "top_features": [
            {"name": f["feature"], "importance": f["attribution"]}
            for f in raw["top_features"][:6]
        ],
        "data": "synthetic",
        "trained_rows": raw["trained_rows"],
    }


@router.get("/api/metrics/overview", response_model=MetricsOverview)
def metrics_overview() -> MetricsOverview:
    """Return live KPI counts computed across all current orders and interactions."""
    repo = get_repo()
    orders = repo.list_orders(limit=1000)

    cod_orders = 0
    band_mix: dict[str, int] = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "VERY_HIGH": 0}
    awaiting = 0
    ready = 0
    prepaid_conversions = 0
    ndr_open = 0
    whatsapp_count = 0
    voice_count = 0

    for order in orders:
        is_cod_origin = (
            order.payment.mode in ("COD", "PARTIAL_COD")
            or order.payment.offer_id is not None
        )
        if is_cod_origin:
            cod_orders += 1
            if order.risk is not None and order.risk.band in band_mix:
                band_mix[order.risk.band] += 1

        if order.state in _AWAITING_STATES:
            awaiting += 1
        elif order.state == "READY_TO_SHIP":
            ready += 1

        if order.payment.offer_id is not None and order.payment.status == "PAID":
            prepaid_conversions += 1

        if order.ndr_case is not None and order.ndr_case.status not in _CLOSED_NDR_STATUSES:
            ndr_open += 1

        for interaction in repo.list_interactions(order.order_id):
            if interaction.channel == "WHATSAPP_SIM":
                whatsapp_count += 1
            elif interaction.channel == "VOICE":
                voice_count += 1

    return MetricsOverview(
        cod_orders=cod_orders,
        band_mix=band_mix,
        awaiting=awaiting,
        ready=ready,
        prepaid_conversions=prepaid_conversions,
        ndr_open=ndr_open,
        interventions={"whatsapp": whatsapp_count, "voice": voice_count},
    )


@router.get("/api/metrics/impact")
def metrics_impact() -> dict:
    """Return simulated historical impact metrics from impact_metrics.json."""
    payload = dict(_load_impact_metrics(IMPACT_METRICS_PATH))
    model = _load_model_eval(MODEL_EVAL_PATH)
    if model is not None:
        payload["model"] = model
    return payload
