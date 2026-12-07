# OWNER: A
"""End-to-end flow tests for the Priya (prevent) and Rahul (recover) demo stories."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.config import get_settings
from app.repo import get_repo
from app.services import voice
from fastapi.testclient import TestClient

from tests.conftest import signed_post

SAMPLE_ORDER_PATH = Path(__file__).resolve().parents[2] / "samples" / "order_priya.json"
_AWAITING_STATES = {"AWAITING_CONFIRMATION", "AWAITING_CALL", "HELD_FOR_REVIEW"}
_CLOSED_NDR_STATUSES = {"CLOSED", "EARLY_RTO_REQUESTED"}


@pytest.fixture(autouse=True)
def _disable_gemini_key(monkeypatch: pytest.MonkeyPatch) -> None:
    """Force empty GEMINI_API_KEY so rule-based fallbacks run without network calls."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _reset(client: TestClient) -> None:
    """Reset demo state via the public endpoint."""
    resp = client.post("/api/demo/reset")
    assert resp.status_code == 200


def _get_detail(client: TestClient, order_id: str) -> dict:
    """Fetch full order detail (order, events, interactions) via HTTP."""
    resp = client.get(f"/api/orders/{order_id}")
    assert resp.status_code == 200
    return resp.json()


def _call_tool(
    client: TestClient,
    tool_name: str,
    order_id: str,
    args: dict,
    interaction_id: str | None = None,
) -> dict:
    """Invoke a typed backend tool via HTTP and return its JSON body."""
    resp = client.post(
        f"/api/tools/{tool_name}",
        json={"order_id": order_id, "interaction_id": interaction_id, "args": args},
    )
    assert resp.status_code == 200
    return resp.json()


def _run_priya_prevent_flow(client: TestClient) -> None:
    """Execute the Priya (RS-1042) prevent flow through public HTTP routes."""
    r1 = _call_tool(client, "confirm_intent", "RS-1042", {"confirmed": True})
    assert r1["ok"] is True

    r2 = _call_tool(
        client,
        "update_address",
        "RS-1042",
        {
            "flat_house": "12",
            "building": "Ganesh Residency",
            "city": "Pune",
            "pincode": "411038",
            "customer_confirmed_readback": True,
        },
    )
    assert r2["ok"] is True

    r3 = _call_tool(client, "send_prepaid_offer", "RS-1042", {"offer_id": "PREPAID100"})
    assert r3["ok"] is True

    detail = _get_detail(client, "RS-1042")
    order = detail["order"]
    events = detail["events"]
    event_types = [ev["type"] for ev in events]

    for expected in ("INTENT_CONFIRMED", "ADDRESS_UPDATED", "PAYMENT_LINK_CREATED"):
        assert expected in event_types
    idx_intent = event_types.index("INTENT_CONFIRMED")
    idx_addr = event_types.index("ADDRESS_UPDATED")
    idx_link = event_types.index("PAYMENT_LINK_CREATED")
    assert idx_intent < idx_addr < idx_link

    assert order["payment"]["status"] == "LINK_SENT"
    assert order["payment"]["status"] != "PAID"

    link_id = order["payment"]["link_id"]
    assert link_id

    pay_resp = client.post(f"/api/pay/{link_id}/complete", json={"outcome": "SUCCESS"})
    assert pay_resp.status_code == 200
    assert pay_resp.json()["payment_status"] == "PAID"

    after = _get_detail(client, "RS-1042")
    after_order = after["order"]
    after_events = after["events"]

    assert after_order["payment"]["status"] == "PAID"
    assert after_order["payment"]["mode"] == "PREPAID"
    assert after_order["payment"]["offer_id"] == "PREPAID100"
    assert any(ev["type"] == "PAYMENT_CONFIRMED" for ev in after_events)

    intent_events = [ev for ev in after_events if ev["type"] == "INTENT_CONFIRMED"]
    addr_events = [ev for ev in after_events if ev["type"] == "ADDRESS_UPDATED"]
    assert intent_events and intent_events[-1]["source"] == "customer_reported"
    assert addr_events and addr_events[-1]["source"] == "customer_reported"
    assert after_order["risk"]["band"] in ("LOW", "MEDIUM")
    assert len(after_order["risk_history"]) >= 3


def _run_rahul_recover_flow(client: TestClient) -> None:
    """Execute the Rahul (RS-1077) NDR recovery flow through public HTTP routes."""
    ndr_resp = client.post(
        "/api/sim/courier",
        json={"order_id": "RS-1077", "status": "NDR", "ndr_reason": "CUSTOMER_UNAVAILABLE"},
    )
    assert ndr_resp.status_code == 200

    detail = _get_detail(client, "RS-1077")
    order = detail["order"]
    events = detail["events"]
    assert order["state"] == "NDR"
    assert order["ndr_case"]["status"] == "OPEN"
    assert order["attempt_count"] == 1
    ndr_events = [ev for ev in events if ev["type"] == "NDR_RECEIVED"]
    assert ndr_events
    assert ndr_events[-1]["simulated"] is True
    assert ndr_events[-1]["source"] == "courier_reported"

    stmt_res = _call_tool(
        client,
        "record_ndr_statement",
        "RS-1077",
        {"courier_visited": "no", "courier_called": "no", "next_slot": "kal 6 baje"},
    )
    assert stmt_res["ok"] is True

    after_stmt = _get_detail(client, "RS-1077")
    stmt_events = [ev for ev in after_stmt["events"] if ev["type"] == "NDR_STATEMENT_RECORDED"]
    assert stmt_events
    assert stmt_events[-1]["source"] == "customer_reported"

    reattempt_res = _call_tool(
        client,
        "request_reattempt",
        "RS-1077",
        {"slot": "kal shaam 6 baje"},
    )
    assert reattempt_res["ok"] is True

    final = _get_detail(client, "RS-1077")
    final_types = [ev["type"] for ev in final["events"]]
    assert "DISPUTE_FILED" in final_types
    assert "REATTEMPT_REQUESTED" in final_types
    assert final_types.index("DISPUTE_FILED") < final_types.index("REATTEMPT_REQUESTED")

    dispute_ev = [ev for ev in final["events"] if ev["type"] == "DISPUTE_FILED"][-1]
    assert "customer-reported" in dispute_ev["title"]
    assert final["order"]["ndr_case"]["status"] == "REATTEMPT_REQUESTED"
    assert final["order"]["ndr_case"]["reattempt_requested_for"] == "kal shaam 6 baje"


def _run_happy_delivery_flow(client: TestClient) -> None:
    """Execute the LOW-risk happy path from READY_TO_SHIP to DELIVERED with 409 check."""
    low_orders = client.get("/api/orders", params={"band": "LOW", "state": "READY_TO_SHIP"}).json()[
        "orders"
    ]
    assert low_orders
    order_id = low_orders[0]["order_id"]

    disp = client.post(f"/api/orders/{order_id}/actions", json={"action": "DISPATCH"})
    assert disp.status_code == 200
    assert disp.json()["order"]["state"] == "SHIPPED"

    events_before = len(_get_detail(client, order_id)["events"])
    bad_jump = client.post(
        "/api/sim/courier",
        json={"order_id": order_id, "status": "DELIVERED"},
    )
    assert bad_jump.status_code == 409
    assert len(_get_detail(client, order_id)["events"]) == events_before

    ofd = client.post(
        "/api/sim/courier",
        json={"order_id": order_id, "status": "OUT_FOR_DELIVERY"},
    )
    assert ofd.status_code == 200
    assert ofd.json()["state"] == "OUT_FOR_DELIVERY"

    delivered = client.post(
        "/api/sim/courier",
        json={"order_id": order_id, "status": "DELIVERED"},
    )
    assert delivered.status_code == 200
    assert delivered.json()["state"] == "DELIVERED"


def test_1_priya_prevent_story(client: TestClient) -> None:
    """Priya RS-1042: confirm intent, fix address, send offer, and pay via callback."""
    _reset(client)
    _run_priya_prevent_flow(client)


def test_2_payment_only_via_callback(client: TestClient) -> None:
    """Tools never mark payment PAID, and FAILED callback leaves status non-paid."""
    _reset(client)

    _call_tool(client, "confirm_intent", "RS-1042", {"confirmed": True})
    assert _get_detail(client, "RS-1042")["order"]["payment"]["status"] != "PAID"

    _call_tool(
        client,
        "update_address",
        "RS-1042",
        {
            "flat_house": "12",
            "building": "Ganesh Residency",
            "city": "Pune",
            "pincode": "411038",
            "customer_confirmed_readback": True,
        },
    )
    assert _get_detail(client, "RS-1042")["order"]["payment"]["status"] != "PAID"

    _call_tool(client, "keep_cod", "RS-1042", {})
    assert _get_detail(client, "RS-1042")["order"]["payment"]["status"] != "PAID"

    _call_tool(client, "send_prepaid_offer", "RS-1042", {"offer_id": "PREPAID100"})
    link_id = _get_detail(client, "RS-1042")["order"]["payment"]["link_id"]
    assert link_id

    fail_resp = client.post(f"/api/pay/{link_id}/complete", json={"outcome": "FAILED"})
    assert fail_resp.status_code == 200
    assert fail_resp.json()["payment_status"] == "FAILED"

    after = _get_detail(client, "RS-1042")
    assert after["order"]["payment"]["status"] != "PAID"
    assert after["order"]["payment"]["status"] == "FAILED"
    cb_events = [ev for ev in after["events"] if ev["type"] == "PAYMENT_CALLBACK"]
    assert cb_events and cb_events[-1]["detail"]["status"] == "FAILED"


def test_3_guardrails_fire(client: TestClient) -> None:
    """Policy guardrails block invalid offer, missing readback, city mismatch, and VERY_HIGH COD."""
    _reset(client)

    bad_offer = _call_tool(client, "send_prepaid_offer", "RS-1042", {"offer_id": "PREPAID500"})
    assert bad_offer["policy_blocked"] is True
    assert any(ev["type"] == "POLICY_BLOCKED" for ev in _get_detail(client, "RS-1042")["events"])

    no_readback = _call_tool(
        client,
        "update_address",
        "RS-1042",
        {"flat_house": "12", "customer_confirmed_readback": False},
    )
    assert no_readback["policy_blocked"] is True
    assert no_readback["block_reason"] == "READBACK_REQUIRED"

    mismatch = _call_tool(
        client,
        "update_address",
        "RS-1042",
        {"city": "Mumbai", "pincode": "411038", "customer_confirmed_readback": True},
    )
    assert mismatch["policy_blocked"] is True
    assert mismatch["block_reason"] == "PINCODE_CITY_MISMATCH"

    repo = get_repo()
    priya = repo.get_order("RS-1042")
    assert priya is not None
    vh = priya.model_copy(deep=True)
    vh.order_id = "RS-9401"
    vh.state = "HELD_FOR_REVIEW"
    assert vh.risk is not None
    vh.risk.band = "VERY_HIGH"
    vh.risk.score = 0.91
    repo.save_order(vh)

    cod_blocked = _call_tool(client, "keep_cod", "RS-9401", {})
    assert cod_blocked["policy_blocked"] is True


def test_4_rahul_recover_story(client: TestClient) -> None:
    """Rahul RS-1077: NDR -> customer statement -> dispute + reattempt requested."""
    _reset(client)
    _run_rahul_recover_flow(client)


def test_5_early_rto_story(client: TestClient) -> None:
    """Two NDRs without customer statement trigger early RTO; with statement it stays in NDR."""
    _reset(client)
    assert client.post(
        "/api/sim/courier",
        json={"order_id": "RS-1077", "status": "NDR", "ndr_reason": "CUSTOMER_UNAVAILABLE"},
    ).status_code == 200
    assert client.post(
        "/api/sim/courier",
        json={"order_id": "RS-1077", "status": "OUT_FOR_DELIVERY"},
    ).status_code == 200
    assert client.post(
        "/api/sim/courier",
        json={"order_id": "RS-1077", "status": "NDR", "ndr_reason": "CUSTOMER_UNAVAILABLE"},
    ).status_code == 200

    detail = _get_detail(client, "RS-1077")
    assert detail["order"]["state"] == "RTO_INITIATED"
    types = [ev["type"] for ev in detail["events"]]
    assert "EARLY_RTO_REQUESTED" in types
    assert "RTO_INITIATED" in types
    assert types.index("EARLY_RTO_REQUESTED") < types.index("RTO_INITIATED")

    _reset(client)
    assert client.post(
        "/api/sim/courier",
        json={"order_id": "RS-1077", "status": "NDR", "ndr_reason": "CUSTOMER_UNAVAILABLE"},
    ).status_code == 200
    _call_tool(
        client,
        "record_ndr_statement",
        "RS-1077",
        {"courier_visited": "yes", "courier_called": "yes", "next_slot": "tomorrow"},
    )
    assert client.post(
        "/api/sim/courier",
        json={"order_id": "RS-1077", "status": "OUT_FOR_DELIVERY"},
    ).status_code == 200
    assert client.post(
        "/api/sim/courier",
        json={"order_id": "RS-1077", "status": "NDR", "ndr_reason": "CUSTOMER_UNAVAILABLE"},
    ).status_code == 200
    assert _get_detail(client, "RS-1077")["order"]["state"] == "NDR"


def test_6_happy_path_to_delivery(client: TestClient) -> None:
    """LOW order dispatches to SHIPPED, rejects direct DELIVERED (409), and delivers cleanly."""
    _reset(client)
    _run_happy_delivery_flow(client)


def test_7_idempotent_and_signed_webhooks(client: TestClient) -> None:
    """Signed order webhook deduplicates by event_id; bad secrets return 401."""
    _reset(client)
    payload = json.loads(SAMPLE_ORDER_PATH.read_text(encoding="utf-8"))
    payload["event_id"] = "evt_e2e_dup_001"
    payload["merchant_order_id"] = "KC-E2E-DUP-1"

    first = signed_post(client, "/webhooks/orders", payload)
    assert first.status_code == 200
    assert first.json()["duplicate"] is False

    second = signed_post(client, "/webhooks/orders", payload)
    assert second.status_code == 200
    assert second.json()["duplicate"] is True
    assert second.json()["order_id"] == first.json()["order_id"]

    orders = client.get("/api/orders", params={"limit": 1000}).json()["orders"]
    matching = [o for o in orders if o["merchant_order_id"] == "KC-E2E-DUP-1"]
    assert len(matching) == 1

    bad_order = signed_post(client, "/webhooks/orders", payload, secret="wrong-secret")
    assert bad_order.status_code == 401

    bad_pay = signed_post(
        client,
        "/webhooks/payment",
        {
            "event_id": "pay_bad_001",
            "link_id": "lnk_none",
            "status": "SUCCESS",
            "amount_inr": 100,
            "ts": "2026-11-20T12:00:00Z",
        },
        secret="wrong-payment-secret",
    )
    assert bad_pay.status_code == 401


def test_8_metrics_agree_with_data(client: TestClient) -> None:
    """Metrics overview matches counts recomputed from /api/orders after running demo flows."""
    _reset(client)
    _run_priya_prevent_flow(client)
    _run_rahul_recover_flow(client)
    _run_happy_delivery_flow(client)

    orders = client.get("/api/orders", params={"limit": 1000}).json()["orders"]
    overview = client.get("/api/metrics/overview").json()

    expected_cod_orders = sum(
        1
        for o in orders
        if o["payment"]["mode"] in ("COD", "PARTIAL_COD") or o["payment"]["offer_id"] is not None
    )
    expected_awaiting = sum(1 for o in orders if o["state"] in _AWAITING_STATES)
    expected_ready = sum(1 for o in orders if o["state"] == "READY_TO_SHIP")
    expected_ndr_open = sum(
        1
        for o in orders
        if o["ndr_case"] is not None and o["ndr_case"]["status"] not in _CLOSED_NDR_STATUSES
    )
    expected_prepaid_conversions = sum(
        1
        for o in orders
        if o["payment"]["offer_id"] is not None and o["payment"]["status"] == "PAID"
    )

    assert overview["cod_orders"] == expected_cod_orders
    assert overview["awaiting"] == expected_awaiting
    assert overview["ready"] == expected_ready
    assert overview["ndr_open"] == expected_ndr_open
    assert overview["prepaid_conversions"] == expected_prepaid_conversions


def test_9_voice_session_contract(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Voice session mints token, runs tools, records transcript, and ends idempotently."""
    _reset(client)
    monkeypatch.setenv("GEMINI_API_KEY", "test-voice-key")
    get_settings.cache_clear()
    monkeypatch.setattr(voice, "_mint_token", lambda: "tok_test")
    monkeypatch.setattr(voice, "generate_text", lambda *args, **kwargs: None)

    sess = client.post(
        "/api/voice/session",
        json={"order_id": "RS-1042", "workflow": "PRE_DISPATCH", "language": "hi"},
    )
    assert sess.status_code == 200
    sess_body = sess.json()
    assert sess_body["token"] == "tok_test"
    interaction_id = sess_body["interaction_id"]

    _call_tool(
        client,
        "confirm_intent",
        "RS-1042",
        {"confirmed": True},
        interaction_id=interaction_id,
    )
    _call_tool(
        client,
        "send_prepaid_offer",
        "RS-1042",
        {"offer_id": "PREPAID100"},
        interaction_id=interaction_id,
    )

    tr = client.post(
        f"/api/voice/{interaction_id}/transcript",
        json={
            "items": [
                {"role": "agent", "text": "Namaste Priya ji.", "ts": "2026-11-20T12:00:01Z"},
                {"role": "customer", "text": "Haan link bhej do.", "ts": "2026-11-20T12:00:05Z"},
            ]
        },
    )
    assert tr.status_code == 200

    end1 = client.post(f"/api/voice/{interaction_id}/end", json={"reason": "completed"})
    assert end1.status_code == 200
    assert end1.json()["outcome"] == "CONFIRMED_PREPAID"

    end2 = client.post(f"/api/voice/{interaction_id}/end", json={"reason": "completed"})
    assert end2.status_code == 200
    assert end2.json()["outcome"] == "CONFIRMED_PREPAID"

    events = _get_detail(client, "RS-1042")["events"]
    call_ended_events = [ev for ev in events if ev["type"] == "CALL_ENDED"]
    assert len(call_ended_events) == 1
