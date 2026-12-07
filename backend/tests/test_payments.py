# OWNER: A
"""Unit and API tests for payment links, hosted test page, and signed callbacks."""
from app.models import (
    Address,
    Customer,
    LineItem,
    Order,
    Payment,
    RiskAssessment,
    RiskReason,
)
from app.repo import get_repo
from app.repo.base import Repo
from app.services.timeline import now_iso
from app.tools import executor
from fastapi.testclient import TestClient

from tests.conftest import signed_post


def _create_high_order_with_link(
    repo: Repo,
    *,
    order_id: str = "RS-8001",
    offer_id: str = "PREPAID100",
) -> tuple[Order, str, int]:
    """Create a confirmed HIGH-risk COD order and send a prepaid offer link."""
    ts = now_iso()
    order = Order(
        order_id=order_id,
        merchant_id="kesar-demo",
        merchant_order_id=f"KC-{order_id}",
        created_at=ts,
        state="AWAITING_CALL",
        customer=Customer(
            customer_id="cus_pay01",
            name="Priya Deshmukh",
            phone="+919800000001",
            preferred_language="hi",
        ),
        items=[LineItem(sku="KUM-OIL-30", name="Kumkumadi Face Oil 30ml", qty=1, price_inr=1499)],
        order_value_inr=1499,
        payment=Payment(mode="COD", status="PENDING", amount_inr=1499),
        address=Address(
            raw="B-204, Lotus Heights, Kothrud, Pune 411038",
            flat_house="B-204",
            building="Lotus Heights",
            landmark="Ganesh Temple",
            locality="Kothrud",
            city="Pune",
            state="Maharashtra",
            pincode="411038",
            missing_fields=[],
            issues=[],
            completeness_score=1.0,
        ),
        address_status="VERIFIED",
        intent_status="CONFIRMED",
        risk=RiskAssessment(
            score=0.72,
            band="HIGH",
            ml_score=None,
            rules_score=0.72,
            method="rules_only",
            reasons=[RiskReason(code="FIRST_TIME_COD", label="First-time COD", weight=0.25)],
            scored_at=ts,
        ),
        updated_at=ts,
    )
    repo.save_order(order)
    res = executor.execute(
        repo, order_id, None, "send_prepaid_offer", {"offer_id": offer_id}, "VOICE"
    )
    assert res.ok is True
    updated = repo.get_order(order_id)
    assert updated is not None
    assert updated.payment.link_id is not None
    assert updated.payment.status == "LINK_SENT"
    return updated, updated.payment.link_id, int(res.data["amount_inr"])


def test_signed_success_callback_marks_paid_and_triggers_ready_rule(client: TestClient) -> None:
    """Signed SUCCESS callback with matching amount marks PAID, emits PAYMENT_CONFIRMED, and readies order."""
    repo = get_repo()
    order, link_id, amount_inr = _create_high_order_with_link(repo, order_id="RS-8101")
    assert amount_inr == 1399
    assert order.state == "AWAITING_CALL"

    payload = {
        "event_id": "pay_evt_ok_01",
        "link_id": link_id,
        "status": "SUCCESS",
        "amount_inr": amount_inr,
        "ts": now_iso(),
    }
    resp = signed_post(client, "/webhooks/payment", payload, secret="dev-pay-secret")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "payment_status": "PAID"}

    saved = repo.get_order(order.order_id)
    assert saved is not None
    assert saved.payment.status == "PAID"
    assert saved.payment.mode == "PREPAID"
    assert saved.payment.amount_inr == 1399
    assert saved.payment.paid_at is not None
    assert saved.state == "READY_TO_SHIP"

    link = repo.get_payment_link(link_id)
    assert link is not None
    assert link["status"] == "PAID"

    event_types = [e.type for e in repo.list_events(order.order_id)]
    assert "PAYMENT_CALLBACK" in event_types
    assert "PAYMENT_CONFIRMED" in event_types
    assert "READY_TO_SHIP" in event_types


def test_partial_cod_callback_sets_partial_mode(client: TestClient) -> None:
    """PARTIAL_COD offer payment sets payment mode to PARTIAL_COD and status to PAID."""
    repo = get_repo()
    order, link_id, amount_inr = _create_high_order_with_link(
        repo, order_id="RS-8102", offer_id="PARTIAL199"
    )
    assert amount_inr == 199

    resp = signed_post(
        client,
        "/webhooks/payment",
        {
            "event_id": "pay_evt_partial_01",
            "link_id": link_id,
            "status": "SUCCESS",
            "amount_inr": 199,
            "ts": now_iso(),
        },
        secret="dev-pay-secret",
    )
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "payment_status": "PAID"}

    saved = repo.get_order(order.order_id)
    assert saved is not None
    assert saved.payment.status == "PAID"
    assert saved.payment.mode == "PARTIAL_COD"
    assert saved.state == "READY_TO_SHIP"


def test_wrong_amount_stays_link_sent(client: TestClient) -> None:
    """SUCCESS callback with mismatched amount does not mark the order PAID."""
    repo = get_repo()
    order, link_id, _ = _create_high_order_with_link(repo, order_id="RS-8201")

    resp = signed_post(
        client,
        "/webhooks/payment",
        {
            "event_id": "pay_evt_wrong_amt",
            "link_id": link_id,
            "status": "SUCCESS",
            "amount_inr": 100,
            "ts": now_iso(),
        },
        secret="dev-pay-secret",
    )
    assert resp.status_code == 200
    assert resp.json() == {"ok": False, "payment_status": "LINK_SENT"}

    saved = repo.get_order(order.order_id)
    assert saved is not None
    assert saved.payment.status == "LINK_SENT"
    assert saved.state == "AWAITING_CALL"
    event_types = [e.type for e in repo.list_events(order.order_id)]
    assert "PAYMENT_CONFIRMED" not in event_types


def test_failed_callback_marks_failed(client: TestClient) -> None:
    """FAILED callback updates payment and link status to FAILED."""
    repo = get_repo()
    order, link_id, amount_inr = _create_high_order_with_link(repo, order_id="RS-8301")

    resp = signed_post(
        client,
        "/webhooks/payment",
        {
            "event_id": "pay_evt_fail_01",
            "link_id": link_id,
            "status": "FAILED",
            "amount_inr": amount_inr,
            "ts": now_iso(),
        },
        secret="dev-pay-secret",
    )
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "payment_status": "FAILED"}

    saved = repo.get_order(order.order_id)
    assert saved is not None
    assert saved.payment.status == "FAILED"
    link = repo.get_payment_link(link_id)
    assert link is not None
    assert link["status"] == "FAILED"


def test_duplicate_payment_event_id_is_idempotent(client: TestClient) -> None:
    """Replaying the same event_id returns ok=True without appending a second event."""
    repo = get_repo()
    order, link_id, amount_inr = _create_high_order_with_link(repo, order_id="RS-8401")
    payload = {
        "event_id": "pay_evt_dup_01",
        "link_id": link_id,
        "status": "SUCCESS",
        "amount_inr": amount_inr,
        "ts": now_iso(),
    }

    first = signed_post(client, "/webhooks/payment", payload, secret="dev-pay-secret")
    assert first.status_code == 200
    assert first.json()["payment_status"] == "PAID"
    events_after_first = repo.list_events(order.order_id)

    second = signed_post(client, "/webhooks/payment", payload, secret="dev-pay-secret")
    assert second.status_code == 200
    assert second.json() == {"ok": True, "payment_status": None}
    events_after_second = repo.list_events(order.order_id)
    assert len(events_after_second) == len(events_after_first)


def test_payment_webhook_bad_signature_returns_401(client: TestClient) -> None:
    """Invalid payment webhook HMAC signature returns HTTP 401."""
    repo = get_repo()
    _, link_id, amount_inr = _create_high_order_with_link(repo, order_id="RS-8501")

    resp = signed_post(
        client,
        "/webhooks/payment",
        {
            "event_id": "pay_evt_bad_sig",
            "link_id": link_id,
            "status": "SUCCESS",
            "amount_inr": amount_inr,
            "ts": now_iso(),
        },
        secret="wrong-secret",
    )
    assert resp.status_code == 401


def test_payment_page_and_complete_end_to_end(client: TestClient) -> None:
    """GET /pay/{id} serves accessible test page; POST /api/pay/{id}/complete marks order PAID."""
    repo = get_repo()
    order, link_id, amount_inr = _create_high_order_with_link(repo, order_id="RS-8601")

    missing = client.get("/pay/lnk_doesnotexist")
    assert missing.status_code == 404

    page = client.get(f"/pay/{link_id}")
    assert page.status_code == 200
    html_body = page.text
    assert 'lang="en"' in html_body
    assert "<title>Test payment</title>" in html_body
    assert f"Pay ₹{amount_inr} (simulated)" in html_body
    assert "Fail payment" in html_body
    assert 'aria-live="polite"' in html_body

    complete = client.post(f"/api/pay/{link_id}/complete", json={"outcome": "SUCCESS"})
    assert complete.status_code == 200
    assert complete.json() == {"ok": True, "payment_status": "PAID"}

    saved = repo.get_order(order.order_id)
    assert saved is not None
    assert saved.payment.status == "PAID"
    assert saved.state == "READY_TO_SHIP"
