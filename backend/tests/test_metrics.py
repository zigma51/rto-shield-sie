# OWNER: A
"""Tests for dashboard overview and simulated impact metrics endpoints."""
from pathlib import Path

import pytest
from app.models import Interaction
from app.repo import get_repo
from app.routers import metrics as metrics_router
from app.services import timeline
from fastapi.testclient import TestClient


def test_metrics_overview_matches_seeded_orders(client: TestClient) -> None:
    """GET /api/metrics/overview matches counts recomputed from GET /api/orders after demo reset."""
    reset = client.post("/api/demo/reset")
    assert reset.status_code == 200

    orders = client.get("/api/orders", params={"limit": 1000}).json()["orders"]
    assert len(orders) > 0

    expected_cod_orders = [
        o
        for o in orders
        if o["payment"]["mode"] in ("COD", "PARTIAL_COD")
        or o["payment"]["offer_id"] is not None
    ]
    expected_band_mix = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "VERY_HIGH": 0}
    for o in expected_cod_orders:
        if o["risk"] is not None:
            expected_band_mix[o["risk"]["band"]] += 1

    awaiting_states = {"AWAITING_CONFIRMATION", "AWAITING_CALL", "HELD_FOR_REVIEW"}
    expected_awaiting = sum(1 for o in orders if o["state"] in awaiting_states)
    expected_ready = sum(1 for o in orders if o["state"] == "READY_TO_SHIP")
    expected_conversions = sum(
        1
        for o in orders
        if o["payment"]["offer_id"] is not None and o["payment"]["status"] == "PAID"
    )
    expected_ndr_open = sum(
        1
        for o in orders
        if o["ndr_case"] is not None
        and o["ndr_case"]["status"] not in {"CLOSED", "EARLY_RTO_REQUESTED"}
    )
    assert expected_ndr_open >= 3

    resp = client.get("/api/metrics/overview")
    assert resp.status_code == 200
    body = resp.json()

    assert body["cod_orders"] == len(expected_cod_orders)
    assert body["band_mix"] == expected_band_mix
    assert set(body["band_mix"].keys()) == {"LOW", "MEDIUM", "HIGH", "VERY_HIGH"}
    assert body["awaiting"] == expected_awaiting
    assert body["ready"] == expected_ready
    assert body["prepaid_conversions"] == expected_conversions
    assert body["ndr_open"] == expected_ndr_open
    assert body["interventions"] == {"whatsapp": 0, "voice": 0}


def test_metrics_overview_counts_interventions_and_conversions(client: TestClient) -> None:
    """Overview counts WhatsApp/voice interactions and paid prepaid-offer conversions."""
    client.post("/api/demo/reset")
    repo = get_repo()

    order = repo.get_order("RS-1042")
    assert order is not None
    order.payment.mode = "PREPAID"
    order.payment.offer_id = "PREPAID100"
    order.payment.status = "PAID"
    repo.save_order(order)

    now = timeline.now_iso()
    repo.save_interaction(
        Interaction(
            interaction_id="int_wa_1",
            order_id="RS-1042",
            channel="WHATSAPP_SIM",
            workflow="PRE_DISPATCH",
            language="hi",
            started_at=now,
        )
    )
    repo.save_interaction(
        Interaction(
            interaction_id="int_voice_1",
            order_id="RS-1042",
            channel="VOICE",
            workflow="PRE_DISPATCH",
            language="hi",
            started_at=now,
        )
    )

    body = client.get("/api/metrics/overview").json()
    assert body["prepaid_conversions"] >= 1
    assert body["interventions"] == {"whatsapp": 1, "voice": 1}


def test_metrics_impact_returns_simulated_items(client: TestClient) -> None:
    """GET /api/metrics/impact returns top-level label and 7 labeled items."""
    resp = client.get("/api/metrics/impact")
    assert resp.status_code == 200
    body = resp.json()

    assert isinstance(body.get("label"), str) and len(body["label"]) > 0
    assert body.get("currency") == "INR"
    items = body.get("items")
    assert isinstance(items, list) and len(items) == 7
    for item in items:
        assert isinstance(item.get("label"), str) and len(item["label"]) > 0


def test_metrics_impact_missing_file_fallback(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """GET /api/metrics/impact returns fallback JSON when impact_metrics.json is missing."""
    metrics_router._load_impact_metrics.cache_clear()
    metrics_router._load_model_eval.cache_clear()
    monkeypatch.setattr(metrics_router, "IMPACT_METRICS_PATH", tmp_path / "missing.json")
    monkeypatch.setattr(metrics_router, "MODEL_EVAL_PATH", tmp_path / "missing_model.json")

    resp = client.get("/api/metrics/impact")
    assert resp.status_code == 200
    assert resp.json() == {"label": "Impact data unavailable", "items": []}
    metrics_router._load_impact_metrics.cache_clear()
    metrics_router._load_model_eval.cache_clear()


def test_metrics_impact_includes_model_card(client: TestClient) -> None:
    """GET /api/metrics/impact includes model summary when model_eval.json is present."""
    metrics_router._load_model_eval.cache_clear()
    resp = client.get("/api/metrics/impact")
    assert resp.status_code == 200
    body = resp.json()

    model = body.get("model")
    assert isinstance(model, dict)
    assert model["type"] == "BOOSTED_TREE_CLASSIFIER"
    assert isinstance(model["auc"], float) and 0.0 < model["auc"] < 1.0
    assert model["data"] == "synthetic"
    assert model["trained_rows"] == 16754
    top_features = model["top_features"]
    assert isinstance(top_features, list) and len(top_features) == 6
    for feat in top_features:
        assert set(feat.keys()) == {"name", "importance"}
