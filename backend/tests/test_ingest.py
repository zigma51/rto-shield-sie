# OWNER: A
"""Order ingest webhook and pipeline tests (memory repository)."""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import signed_post

SAMPLE_ORDER_PATH = Path(__file__).resolve().parents[2] / "samples" / "order_priya.json"


def _priya_payload(event_id: str, merchant_order_id: str = "KC-88231") -> dict:
    """Load the sample Priya order payload with custom event_id and merchant_order_id."""
    data = json.loads(SAMPLE_ORDER_PATH.read_text(encoding="utf-8"))
    data["event_id"] = event_id
    data["merchant_order_id"] = merchant_order_id
    return data


def test_ingest_signed_order_and_duplicates(client: TestClient) -> None:
    """Signed Priya order creates RS-* order with ORDER_RECEIVED; duplicates return duplicate=True."""
    payload = _priya_payload("evt_priya_1", "KC-88231")
    first = signed_post(client, "/webhooks/orders", payload)
    assert first.status_code == 200
    body = first.json()
    assert body["order_id"].startswith("RS-")
    assert body["state"] in {
        "AWAITING_CONFIRMATION",
        "AWAITING_CALL",
        "HELD_FOR_REVIEW",
        "READY_TO_SHIP",
    }
    assert body["duplicate"] is False
    order_id = body["order_id"]

    detail = client.get(f"/api/orders/{order_id}")
    assert detail.status_code == 200
    events = detail.json()["events"]
    assert any(ev["type"] == "ORDER_RECEIVED" for ev in events)

    # Same event_id again -> duplicate=True, same order_id, no second order
    dup_same_event = signed_post(client, "/webhooks/orders", payload)
    assert dup_same_event.status_code == 200
    dup_body = dup_same_event.json()
    assert dup_body["duplicate"] is True
    assert dup_body["order_id"] == order_id

    # New event_id but same merchant_order_id -> duplicate=True and DUPLICATE_IGNORED event
    payload_new_evt = _priya_payload("evt_priya_2", "KC-88231")
    dup_same_merchant = signed_post(client, "/webhooks/orders", payload_new_evt)
    assert dup_same_merchant.status_code == 200
    dup_m_body = dup_same_merchant.json()
    assert dup_m_body["duplicate"] is True
    assert dup_m_body["order_id"] == order_id

    all_orders = client.get("/api/orders").json()["orders"]
    assert len(all_orders) == 1

    events_after = client.get(f"/api/orders/{order_id}").json()["events"]
    dup_events = [ev for ev in events_after if ev["type"] == "DUPLICATE_IGNORED"]
    assert len(dup_events) >= 1
    assert dup_events[-1]["source"] == "system_observed"
    assert dup_events[-1]["actor"] == "merchant"


def test_ingest_prepaid_and_customer_history(client: TestClient) -> None:
    """PREPAID orders start PAID and returning customers receive prior_orders/prior_rto."""
    payload = _priya_payload("evt_prepaid_1", "KC-PREPAID-1")
    payload["payment_mode"] = "PREPAID"
    payload["customer"]["phone"] = "+919800000003"

    resp = signed_post(client, "/webhooks/orders", payload)
    assert resp.status_code == 200
    order_id = resp.json()["order_id"]

    import json
    from pathlib import Path

    history_path = Path(__file__).resolve().parent.parent / "app" / "data" / "customer_history.json"
    expected = json.loads(history_path.read_text(encoding="utf-8"))["+919800000003"]

    order = client.get(f"/api/orders/{order_id}").json()["order"]
    assert order["payment"]["status"] == "PAID"
    assert order["customer"]["prior_orders"] == expected["prior_orders"]
    assert order["customer"]["prior_rto"] == expected["prior_rto"]


def test_pipeline_full_flow_when_services_available(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """process_new_order writes ADDRESS_ANALYZED, RISK_SCORED, and calls policy.route."""
    from app.models import Address, RiskAssessment, RiskReason
    from app.services import address as address_svc
    from app.services import policy as policy_svc
    from app.services import risk as risk_svc

    def _fake_analyze(raw: str, city: str | None, pincode: str | None) -> Address:
        return Address(
            raw=raw,
            city=city,
            pincode=pincode,
            missing_fields=["flat_house"],
            issues=[],
            completeness_score=0.5,
        )

    def _fake_score(order, merchant_policy) -> RiskAssessment:
        _ = (order, merchant_policy)
        return RiskAssessment(
            score=0.72,
            band="HIGH",
            ml_score=0.70,
            rules_score=0.75,
            method="bqml+rules",
            reasons=[RiskReason(code="COD_PAYMENT", label="Cash on delivery", weight=0.2)],
            scored_at="2026-11-20T10:02:01Z",
        )

    def _fake_route(repo, order, merchant_policy):
        _ = merchant_policy
        order.state = "AWAITING_CALL"
        repo.save_order(order)
        return order

    monkeypatch.setattr(address_svc, "analyze", _fake_analyze)
    monkeypatch.setattr(risk_svc, "score", _fake_score)
    monkeypatch.setattr(policy_svc, "route", _fake_route)

    payload = _priya_payload("evt_full_flow_1", "KC-FULL-1")
    resp = signed_post(client, "/webhooks/orders", payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["state"] == "AWAITING_CALL"
    assert body["risk_band"] == "HIGH"

    detail = client.get(f"/api/orders/{body['order_id']}").json()
    assert detail["order"]["address_status"] == "NEEDS_REVIEW"
    event_types = [ev["type"] for ev in detail["events"]]
    assert event_types == ["ORDER_RECEIVED", "ADDRESS_ANALYZED", "RISK_SCORED"]
    assert detail["events"][2]["actor"] == "bigquery-ml"
