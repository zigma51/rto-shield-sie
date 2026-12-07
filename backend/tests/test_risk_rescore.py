# OWNER: A
"""Unit and integration tests for live risk re-scoring and risk_history."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from app.config import get_settings
from app.repo import get_repo
from app.services import address as address_svc
from app.services import risk
from app.services.demo_templates import DEFAULT_POLICY
from app.services.timeline import now_iso
from app.tools import executor
from fastapi.testclient import TestClient

from tests.conftest import signed_post

SAMPLE_ORDER_PATH = Path(__file__).resolve().parents[2] / "samples" / "order_priya.json"


@pytest.fixture(autouse=True)
def _rules_only_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    """Disable BQML and Gemini network calls so scoring is deterministic rules-only."""
    monkeypatch.setenv("USE_BQML", "false")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setattr(address_svc, "generate_json", lambda *args, **kwargs: None)
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


def _ingest_priya_order(client: TestClient, suffix: str = "1") -> str:
    """Ingest a Priya-like order via signed webhook and return its order_id."""
    payload = json.loads(SAMPLE_ORDER_PATH.read_text(encoding="utf-8"))
    payload["event_id"] = f"evt_rescore_{suffix}"
    payload["merchant_order_id"] = f"KC-RESCORE-{suffix}"
    resp = signed_post(client, "/webhooks/orders", payload)
    assert resp.status_code == 200
    return resp.json()["order_id"]


def test_1_intake_history_created_at_order_received(client: TestClient) -> None:
    """Ingested order has a single ORDER_RECEIVED risk_history entry matching order.risk."""
    order_id = _ingest_priya_order(client, "intake")
    repo = get_repo()
    order = repo.get_order(order_id)
    assert order is not None
    assert order.risk is not None

    assert len(order.risk_history) == 1
    first = order.risk_history[0]
    assert first.trigger == "ORDER_RECEIVED"
    assert first.trigger_label == "Order received"
    assert first.source == "model_inferred"
    assert first.from_score is None
    assert first.from_band is None
    assert first.to_score == order.risk.score
    assert first.to_band == order.risk.band
    assert first.method == order.risk.method
    assert first.ml_score == order.risk.ml_score
    assert first.rules_score == order.risk.rules_score
    assert first.reasons_added == order.risk.reasons
    assert first.reasons_removed == []


def test_2_rescore_no_change_writes_nothing(client: TestClient) -> None:
    """rescore with no signal change returns the old assessment without adding history or events."""
    order_id = _ingest_priya_order(client, "nochange")
    repo = get_repo()
    before_order = repo.get_order(order_id)
    assert before_order is not None and before_order.risk is not None
    events_before = repo.list_events(order_id)

    result = risk.rescore(
        repo,
        order_id,
        "INTENT_CONFIRMED",
        "Intent confirmed",
        "customer_reported",
    )
    assert result == before_order.risk

    after_order = repo.get_order(order_id)
    assert after_order is not None
    assert len(after_order.risk_history) == 1
    events_after = repo.list_events(order_id)
    assert len(events_after) == len(events_before)
    assert not any(ev.type == "RISK_RESCORED" for ev in events_after)


def test_3_priya_update_address_then_confirm_intent_and_state_invariance(
    client: TestClient,
) -> None:
    """update_address then confirm_intent lowers risk, updates reasons, and rescore never mutates state."""
    order_id = _ingest_priya_order(client, "priya")
    repo = get_repo()
    initial = repo.get_order(order_id)
    assert initial is not None and initial.risk is not None
    s0 = initial.risk.score

    # Step 1: update_address with complete address and readback=True
    r_addr = executor.execute(
        repo,
        order_id,
        None,
        "update_address",
        {
            "flat_house": "12",
            "building": "Ganesh Residency",
            "landmark": "Ganesh temple",
            "locality": "Kothrud",
            "city": "Pune",
            "pincode": "411038",
            "customer_confirmed_readback": True,
        },
        "VOICE",
    )
    assert r_addr.ok is True

    after_addr = repo.get_order(order_id)
    assert after_addr is not None and after_addr.risk is not None
    assert len(after_addr.risk_history) == 2
    change_1 = after_addr.risk_history[1]
    assert change_1.trigger == "ADDRESS_UPDATED"
    assert change_1.to_score <= s0
    removed_codes_1 = {r.code for r in change_1.reasons_removed}
    assert "ADDRESS_MISSING_FLAT" in removed_codes_1

    # Direct rescore state invariance check: mutate intent_status without apply_ready_rule
    direct_order = repo.get_order(order_id)
    assert direct_order is not None
    state_before_direct = direct_order.state
    direct_order.intent_status = "CONFIRMED"
    repo.save_order(direct_order)
    risk.rescore(
        repo,
        order_id,
        "INTENT_CONFIRMED",
        "Intent confirmed",
        "customer_reported",
    )
    after_direct = repo.get_order(order_id)
    assert after_direct is not None
    assert after_direct.state == state_before_direct

    # Reset order back to pre-confirm state to exercise the full confirm_intent tool call
    after_addr_copy = after_addr.model_copy(deep=True)
    repo.save_order(after_addr_copy)

    # Step 2: confirm_intent via tool executor
    r_intent = executor.execute(
        repo,
        order_id,
        None,
        "confirm_intent",
        {"confirmed": True},
        "VOICE",
    )
    assert r_intent.ok is True

    after_intent = repo.get_order(order_id)
    assert after_intent is not None and after_intent.risk is not None
    assert len(after_intent.risk_history) == 3
    change_2 = after_intent.risk_history[2]
    assert change_2.trigger == "INTENT_CONFIRMED"
    assert change_2.to_score <= change_1.to_score
    added_codes_2 = {r.code for r in change_2.reasons_added}
    assert "INTENT_CONFIRMED" in added_codes_2


def test_4_payment_confirmed_rescores_to_low_and_readies_order(
    client: TestClient,
) -> None:
    """Completing payment appends PAYMENT_CONFIRMED history, drops band to LOW, and sets READY_TO_SHIP."""
    order_id = _ingest_priya_order(client, "pay_ok")
    repo = get_repo()

    executor.execute(
        repo,
        order_id,
        None,
        "update_address",
        {
            "flat_house": "12",
            "building": "Ganesh Residency",
            "landmark": "Ganesh temple",
            "city": "Pune",
            "pincode": "411038",
            "customer_confirmed_readback": True,
        },
        "VOICE",
    )
    executor.execute(repo, order_id, None, "confirm_intent", {"confirmed": True}, "VOICE")
    offer_res = executor.execute(
        repo, order_id, None, "send_prepaid_offer", {"offer_id": "PREPAID100"}, "VOICE"
    )
    assert offer_res.ok is True

    order_with_link = repo.get_order(order_id)
    assert order_with_link is not None and order_with_link.payment.link_id is not None
    link_id = order_with_link.payment.link_id
    amount_inr = int(offer_res.data["amount_inr"])

    pay_resp = signed_post(
        client,
        "/webhooks/payment",
        {
            "event_id": "evt_pay_rescore_ok",
            "link_id": link_id,
            "status": "SUCCESS",
            "amount_inr": amount_inr,
            "ts": now_iso(),
        },
        secret="dev-pay-secret",
    )
    assert pay_resp.status_code == 200
    assert pay_resp.json()["payment_status"] == "PAID"

    final_order = repo.get_order(order_id)
    assert final_order is not None and final_order.risk is not None
    assert final_order.risk.band == "LOW"
    assert final_order.state == "READY_TO_SHIP"
    assert any(c.trigger == "PAYMENT_CONFIRMED" for c in final_order.risk_history)

    events = repo.list_events(order_id)
    assert any(ev.type == "RISK_RESCORED" for ev in events)


def test_5_payment_failed_adds_reason_and_increases_score(client: TestClient) -> None:
    """FAILED payment callback appends PAYMENT_FAILED reason and increases risk score."""
    order_id = _ingest_priya_order(client, "pay_fail")
    repo = get_repo()
    offer_res = executor.execute(
        repo, order_id, None, "send_prepaid_offer", {"offer_id": "PREPAID100"}, "VOICE"
    )
    assert offer_res.ok is True

    before = repo.get_order(order_id)
    assert before is not None and before.risk is not None and before.payment.link_id is not None
    score_before = before.risk.score

    fail_resp = signed_post(
        client,
        "/webhooks/payment",
        {
            "event_id": "evt_pay_rescore_fail",
            "link_id": before.payment.link_id,
            "status": "FAILED",
            "amount_inr": int(offer_res.data["amount_inr"]),
            "ts": now_iso(),
        },
        secret="dev-pay-secret",
    )
    assert fail_resp.status_code == 200
    assert fail_resp.json()["payment_status"] == "FAILED"

    after = repo.get_order(order_id)
    assert after is not None and after.risk is not None
    assert after.risk.score > score_before
    last_change = after.risk_history[-1]
    assert last_change.trigger == "PAYMENT_FAILED"
    assert "PAYMENT_FAILED" in {r.code for r in last_change.reasons_added}


def test_6_ndr_attempts_no_response_and_statement_removal(client: TestClient) -> None:
    """Two NDRs add NDR_ATTEMPTS then NDR_NO_RESPONSE; recording a statement removes NDR_NO_RESPONSE."""
    repo = get_repo()
    policy = DEFAULT_POLICY.model_copy(deep=True)
    policy.early_rto_enabled = False
    repo.save_policy(policy)

    order_id = _ingest_priya_order(client, "ndr")
    order = repo.get_order(order_id)
    assert order is not None and order.risk is not None
    order.state = "READY_TO_SHIP"
    repo.save_order(order)
    s0 = order.risk.score

    assert (
        client.post(
            "/api/sim/courier",
            json={"order_id": order_id, "status": "SHIPPED"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/sim/courier",
            json={"order_id": order_id, "status": "OUT_FOR_DELIVERY"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/sim/courier",
            json={"order_id": order_id, "status": "NDR", "ndr_reason": "CUSTOMER_UNAVAILABLE"},
        ).status_code
        == 200
    )

    after_ndr1 = repo.get_order(order_id)
    assert after_ndr1 is not None and after_ndr1.risk is not None
    s1 = after_ndr1.risk.score
    assert s1 >= s0
    change_ndr1 = after_ndr1.risk_history[-1]
    assert change_ndr1.trigger == "NDR_RECEIVED"
    assert "NDR_ATTEMPTS" in {r.code for r in after_ndr1.risk.reasons}

    assert (
        client.post(
            "/api/sim/courier",
            json={"order_id": order_id, "status": "OUT_FOR_DELIVERY"},
        ).status_code
        == 200
    )
    assert (
        client.post(
            "/api/sim/courier",
            json={"order_id": order_id, "status": "NDR", "ndr_reason": "PHONE_UNREACHABLE"},
        ).status_code
        == 200
    )

    after_ndr2 = repo.get_order(order_id)
    assert after_ndr2 is not None and after_ndr2.risk is not None
    s2 = after_ndr2.risk.score
    assert s2 >= s1
    change_ndr2 = after_ndr2.risk_history[-1]
    assert change_ndr2.trigger == "NDR_RECEIVED"
    assert "NDR_NO_RESPONSE" in {r.code for r in change_ndr2.reasons_added}

    stmt_res = executor.execute(
        repo,
        order_id,
        None,
        "record_ndr_statement",
        {"courier_visited": "no", "courier_called": "no", "next_slot": "Tomorrow 5pm"},
        "VOICE",
    )
    assert stmt_res.ok is True

    after_stmt = repo.get_order(order_id)
    assert after_stmt is not None and after_stmt.risk is not None
    change_stmt = after_stmt.risk_history[-1]
    assert change_stmt.trigger == "NDR_STATEMENT_RECORDED"
    assert "NDR_NO_RESPONSE" in {r.code for r in change_stmt.reasons_removed}


def test_7_declined_intent_adds_reason_and_preserves_tool_state(
    client: TestClient,
) -> None:
    """confirm_intent(confirmed=False) adds INTENT_DECLINED reason and preserves CANCELLED state."""
    order_id = _ingest_priya_order(client, "decline")
    repo = get_repo()

    res = executor.execute(
        repo,
        order_id,
        None,
        "confirm_intent",
        {"confirmed": False, "reason": "Ordered by mistake"},
        "VOICE",
    )
    assert res.ok is True

    after = repo.get_order(order_id)
    assert after is not None and after.risk is not None
    assert after.state == res.order_state
    last_change = after.risk_history[-1]
    assert last_change.trigger == "INTENT_DECLINED"
    assert "INTENT_DECLINED" in {r.code for r in last_change.reasons_added}


def test_8_failure_isolation_never_breaks_tool_call(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When compute_rules raises inside rescore, rescore returns None and the tool call still succeeds."""
    order_id = _ingest_priya_order(client, "fail_iso")
    repo = get_repo()

    def _boom(*args, **kwargs):
        _ = (args, kwargs)
        raise RuntimeError("simulated scoring failure")

    monkeypatch.setattr(risk, "compute_rules", _boom)

    direct = risk.rescore(
        repo,
        order_id,
        "INTENT_CONFIRMED",
        "Intent confirmed",
        "customer_reported",
    )
    assert direct is None

    tool_res = executor.execute(
        repo,
        order_id,
        None,
        "confirm_intent",
        {"confirmed": True},
        "VOICE",
    )
    assert tool_res.ok is True


def test_9_cod_release_uses_highest_band_when_high_disallowed(
    client: TestClient,
) -> None:
    """Lowering live band below HIGH does not auto-approve COD when policy disallows HIGH COD."""
    repo = get_repo()
    strict_policy = DEFAULT_POLICY.model_copy(
        deep=True,
        update={"allow_cod_bands": ["LOW", "MEDIUM"]},
    )
    repo.save_policy(strict_policy)

    order_id = _ingest_priya_order(client, "strict_cod")

    r_addr = executor.execute(
        repo,
        order_id,
        None,
        "update_address",
        {
            "flat_house": "12",
            "building": "Ganesh Residency",
            "landmark": "Ganesh temple",
            "locality": "Kothrud",
            "city": "Pune",
            "pincode": "411038",
            "customer_confirmed_readback": True,
        },
        "VOICE",
    )
    assert r_addr.ok is True

    r_intent = executor.execute(
        repo,
        order_id,
        None,
        "confirm_intent",
        {"confirmed": True},
        "VOICE",
    )
    assert r_intent.ok is True

    mid = repo.get_order(order_id)
    assert mid is not None and mid.risk is not None
    assert mid.risk.band in ("LOW", "MEDIUM")
    assert mid.state != "READY_TO_SHIP"
    assert mid.payment.status != "COD_APPROVED"

    offer_res = executor.execute(
        repo, order_id, None, "send_prepaid_offer", {"offer_id": "PREPAID100"}, "VOICE"
    )
    assert offer_res.ok is True
    with_link = repo.get_order(order_id)
    assert with_link is not None and with_link.payment.link_id is not None

    pay_resp = signed_post(
        client,
        "/webhooks/payment",
        {
            "event_id": "evt_pay_strict_cod",
            "link_id": with_link.payment.link_id,
            "status": "SUCCESS",
            "amount_inr": int(offer_res.data["amount_inr"]),
            "ts": now_iso(),
        },
        secret="dev-pay-secret",
    )
    assert pay_resp.status_code == 200
    assert pay_resp.json()["payment_status"] == "PAID"

    final_order = repo.get_order(order_id)
    assert final_order is not None
    assert final_order.state == "READY_TO_SHIP"


def _make_low_rules_order_with_stored_medium_risk(client: TestClient, suffix: str) -> str:
    """Create an order whose recomputed rules score is < 0.60 but stored risk is MEDIUM 0.60."""
    order_id = _ingest_priya_order(client, suffix)
    repo = get_repo()
    r_addr = executor.execute(
        repo,
        order_id,
        None,
        "update_address",
        {
            "flat_house": "12",
            "building": "Ganesh Residency",
            "landmark": "Ganesh temple",
            "locality": "Kothrud",
            "city": "Pune",
            "pincode": "411038",
            "customer_confirmed_readback": True,
        },
        "VOICE",
    )
    assert r_addr.ok is True
    order = repo.get_order(order_id)
    assert order is not None and order.risk is not None
    assert order.risk.score < 0.60
    order.risk = order.risk.model_copy(update={"score": 0.60, "band": "MEDIUM"})
    repo.save_order(order)
    return order_id


def test_adverse_ndr_received_cannot_lower_risk(client: TestClient) -> None:
    """NDR_RECEIVED must never lower stored risk score or band when recomputed score is lower."""
    order_id = _make_low_rules_order_with_stored_medium_risk(client, "adverse_ndr")
    repo = get_repo()

    updated = risk.rescore(
        repo,
        order_id,
        "NDR_RECEIVED",
        "NDR received",
        "courier_reported",
    )
    assert updated is not None
    assert updated.score >= 0.60
    assert updated.band != "LOW"

    stored = repo.get_order(order_id)
    assert stored is not None and stored.risk is not None
    assert stored.risk.score >= 0.60
    assert stored.risk.band != "LOW"


def test_non_adverse_address_updated_may_still_lower_risk(client: TestClient) -> None:
    """ADDRESS_UPDATED may still lower risk score when recomputed rules score is lower."""
    order_id = _make_low_rules_order_with_stored_medium_risk(client, "addr_down")
    repo = get_repo()

    updated = risk.rescore(
        repo,
        order_id,
        "ADDRESS_UPDATED",
        "Address updated",
        "customer_reported",
    )
    assert updated is not None
    assert updated.score < 0.60

    stored = repo.get_order(order_id)
    assert stored is not None and stored.risk is not None
    assert stored.risk.score < 0.60

