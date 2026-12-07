# OWNER: A
"""Unit and API tests for courier state transitions, NDR cases, early-RTO, and webhooks."""
import json
import uuid

import pytest
from app.config import get_settings
from app.models import (
    Address,
    CourierEvent,
    Customer,
    LineItem,
    NdrReason,
    Order,
    OrderState,
    Payment,
)
from app.repo import get_repo
from app.repo.base import Repo
from app.security import sign
from app.services import courier, timeline
from app.services.demo_templates import DEFAULT_POLICY
from fastapi.testclient import TestClient


def _make_order(repo: Repo, state: OrderState = "READY_TO_SHIP") -> Order:
    """Create and save a synthetic COD order in the requested initial state."""
    order_id = repo.next_order_id()
    now = timeline.now_iso()
    order = Order(
        order_id=order_id,
        merchant_id="kesar-demo",
        merchant_order_id=f"KC-{order_id}",
        created_at=now,
        state=state,
        customer=Customer(
            customer_id=f"cus_{order_id}",
            name="Rahul Verma",
            phone="+919800000002",
            preferred_language="hi",
        ),
        items=[
            LineItem(
                sku="ALOE-GEL-100",
                name="Aloe Saffron Gel 100g",
                qty=1,
                price_inr=899,
            )
        ],
        order_value_inr=899,
        payment=Payment(mode="COD", status="COD_APPROVED", amount_inr=899),
        address=Address(
            raw="Flat 302, Shanti Apartments, 14 MG Road, Indore 452001",
            flat_house="Flat 302",
            building="Shanti Apartments",
            street="14 MG Road",
            city="Indore",
            pincode="452001",
            completeness_score=0.95,
        ),
        address_status="VERIFIED",
        intent_status="CONFIRMED",
        courier_awb="AWB0000001001" if state in {"SHIPPED", "OUT_FOR_DELIVERY", "NDR"} else None,
        updated_at=now,
    )
    repo.save_order(order)
    return order


def _courier_event(
    order_id: str,
    status: str,
    awb: str = "AWB0000001001",
    ndr_reason: NdrReason | None = None,
    event_id: str | None = None,
) -> CourierEvent:
    """Build a valid CourierEvent payload for tests."""
    return CourierEvent(
        event_id=event_id or f"ce_{uuid.uuid4().hex[:10]}",
        order_id=order_id,
        awb=awb,
        status=status,  # type: ignore[arg-type]
        ndr_reason=ndr_reason,
        ts=timeline.now_iso(),
    )


def test_ready_to_ship_shipped_sets_awb_and_event() -> None:
    """SHIPPED from READY_TO_SHIP updates state, sets AWB, and logs courier_reported event."""
    repo = get_repo()
    order = _make_order(repo, state="READY_TO_SHIP")

    updated = courier.handle_courier_event(
        repo,
        _courier_event(order.order_id, "SHIPPED", awb="AWB9988776655"),
        simulated=True,
    )
    assert updated.state == "SHIPPED"
    assert updated.courier_awb == "AWB9988776655"

    events = repo.list_events(order.order_id)
    assert len(events) == 1
    ev = events[0]
    assert ev.type == "SHIPPED"
    assert ev.channel == "COURIER"
    assert ev.source == "courier_reported"
    assert ev.actor == "courier-partner"
    assert ev.simulated is True
    assert ev.detail["awb"] == "AWB9988776655"
    assert "AWB9988776655" in ev.title


def test_happy_path_shipped_ofd_delivered_keeps_payment_status() -> None:
    """SHIPPED -> OUT_FOR_DELIVERY -> DELIVERED succeeds without modifying payment.status."""
    repo = get_repo()
    order = _make_order(repo, state="SHIPPED")
    original_payment_status = order.payment.status

    ofd = courier.handle_courier_event(
        repo,
        _courier_event(order.order_id, "OUT_FOR_DELIVERY"),
        simulated=False,
    )
    assert ofd.state == "OUT_FOR_DELIVERY"

    delivered = courier.handle_courier_event(
        repo,
        _courier_event(order.order_id, "DELIVERED"),
        simulated=False,
    )
    assert delivered.state == "DELIVERED"
    assert delivered.next_action is None
    assert delivered.payment.status == original_payment_status

    event_types = [e.type for e in repo.list_events(order.order_id)]
    assert event_types == ["OUT_FOR_DELIVERY", "DELIVERED"]


def test_first_ndr_opens_case_without_early_rto() -> None:
    """First NDR creates an OPEN NdrCase with one attempt and does not trigger early RTO."""
    repo = get_repo()
    order = _make_order(repo, state="OUT_FOR_DELIVERY")
    digits = order.order_id.rsplit("-", 1)[-1]

    ndr_order = courier.handle_courier_event(
        repo,
        _courier_event(order.order_id, "NDR", ndr_reason="ADDRESS_NOT_FOUND"),
        simulated=False,
    )
    assert ndr_order.state == "NDR"
    assert ndr_order.attempt_count == 1
    assert ndr_order.ndr_case is not None
    assert ndr_order.ndr_case.case_id == f"NDR-{digits}"
    assert ndr_order.ndr_case.status == "OPEN"
    assert ndr_order.ndr_case.early_rto_requested is False
    assert len(ndr_order.ndr_case.attempts) == 1
    assert ndr_order.ndr_case.attempts[0]["attempt_no"] == 1
    assert ndr_order.ndr_case.attempts[0]["reason"] == "ADDRESS_NOT_FOUND"

    events = repo.list_events(order.order_id)
    assert [e.type for e in events] == ["NDR_RECEIVED"]
    assert events[0].detail["ndr_reason"] == "ADDRESS_NOT_FOUND"


def test_second_ndr_without_customer_statement_triggers_early_rto() -> None:
    """Second NDR with no customer_statement fires EARLY_RTO_REQUESTED then RTO_INITIATED."""
    repo = get_repo()
    order = _make_order(repo, state="OUT_FOR_DELIVERY")

    courier.handle_courier_event(
        repo,
        _courier_event(order.order_id, "NDR", ndr_reason="CUSTOMER_UNAVAILABLE"),
        simulated=False,
    )
    courier.handle_courier_event(
        repo,
        _courier_event(order.order_id, "OUT_FOR_DELIVERY"),
        simulated=False,
    )
    second = courier.handle_courier_event(
        repo,
        _courier_event(order.order_id, "NDR", ndr_reason="PHONE_UNREACHABLE"),
        simulated=False,
    )

    assert second.state == "RTO_INITIATED"
    assert second.attempt_count == 2
    assert second.next_action is None
    assert second.ndr_case is not None
    assert second.ndr_case.early_rto_requested is True
    assert second.ndr_case.status == "EARLY_RTO_REQUESTED"

    events = repo.list_events(order.order_id)
    event_types = [e.type for e in events]
    assert event_types == [
        "NDR_RECEIVED",
        "OUT_FOR_DELIVERY",
        "NDR_RECEIVED",
        "EARLY_RTO_REQUESTED",
        "RTO_INITIATED",
    ]
    early_ev = events[3]
    rto_ev = events[4]
    assert early_ev.channel == "SYSTEM"
    assert early_ev.source == "system_observed"
    assert early_ev.actor == "policy-engine"
    assert early_ev.detail == {"attempts": 2}
    assert rto_ev.channel == "COURIER"
    assert rto_ev.source == "system_observed"
    assert rto_ev.actor == "policy-engine"


def test_second_ndr_with_customer_statement_does_not_early_rto() -> None:
    """When customer_statement is present, second NDR reopens the case and skips early RTO."""
    repo = get_repo()
    order = _make_order(repo, state="OUT_FOR_DELIVERY")

    courier.handle_courier_event(
        repo,
        _courier_event(order.order_id, "NDR", ndr_reason="CUSTOMER_UNAVAILABLE"),
        simulated=False,
    )
    stored = repo.get_order(order.order_id)
    assert stored is not None and stored.ndr_case is not None
    stored.ndr_case.customer_statement = {
        "courier_visited": "no",
        "courier_called": "no",
        "next_slot": "tomorrow evening",
        "source": "customer_reported",
    }
    stored.ndr_case.status = "REATTEMPT_REQUESTED"
    stored.ndr_case.reattempt_requested_for = "tomorrow evening"
    repo.save_order(stored)

    ofd = courier.handle_courier_event(
        repo,
        _courier_event(order.order_id, "OUT_FOR_DELIVERY"),
        simulated=False,
    )
    assert ofd.ndr_case is not None
    assert ofd.ndr_case.status == "REATTEMPT_REQUESTED"

    second = courier.handle_courier_event(
        repo,
        _courier_event(order.order_id, "NDR", ndr_reason="CUSTOMER_UNAVAILABLE"),
        simulated=False,
    )
    assert second.state == "NDR"
    assert second.ndr_case is not None
    assert second.ndr_case.status == "OPEN"
    assert second.ndr_case.reattempt_requested_for is None
    assert second.ndr_case.early_rto_requested is False

    event_types = [e.type for e in repo.list_events(order.order_id)]
    assert "EARLY_RTO_REQUESTED" not in event_types
    assert "RTO_INITIATED" not in event_types


def test_early_rto_disabled_policy_never_triggers_early_rto() -> None:
    """When policy.early_rto_enabled is False, repeated NDRs never trigger early RTO."""
    repo = get_repo()
    no_early_rto = DEFAULT_POLICY.model_copy(deep=True)
    no_early_rto.early_rto_enabled = False
    repo.save_policy(no_early_rto)

    order = _make_order(repo, state="OUT_FOR_DELIVERY")
    courier.handle_courier_event(repo, _courier_event(order.order_id, "NDR"), simulated=False)
    courier.handle_courier_event(
        repo,
        _courier_event(order.order_id, "OUT_FOR_DELIVERY"),
        simulated=False,
    )
    second = courier.handle_courier_event(
        repo,
        _courier_event(order.order_id, "NDR"),
        simulated=False,
    )

    assert second.state == "NDR"
    assert second.attempt_count == 2
    assert second.ndr_case is not None
    assert second.ndr_case.early_rto_requested is False
    event_types = [e.type for e in repo.list_events(order.order_id)]
    assert "EARLY_RTO_REQUESTED" not in event_types
    assert "RTO_INITIATED" not in event_types


def test_invalid_transitions_rejected(client: TestClient) -> None:
    """Invalid transitions return 409 via /api/sim/courier and raise InvalidTransition directly."""
    repo = get_repo()
    received_order = _make_order(repo, state="RECEIVED")
    resp = client.post(
        "/api/sim/courier",
        json={"order_id": received_order.order_id, "status": "DELIVERED"},
    )
    assert resp.status_code == 409

    scored_order = _make_order(repo, state="SCORED")
    with pytest.raises(courier.InvalidTransition):
        courier.handle_courier_event(
            repo,
            _courier_event(scored_order.order_id, "SHIPPED"),
            simulated=False,
        )
    assert repo.list_events(scored_order.order_id) == []


def test_webhook_courier_signed_replay_404_and_401(client: TestClient) -> None:
    """POST /webhooks/courier verifies signature, dedupes event_id, and maps 404/401."""
    repo = get_repo()
    settings = get_settings()
    order = _make_order(repo, state="READY_TO_SHIP")

    payload = {
        "event_id": "ce_wh_001",
        "order_id": order.order_id,
        "awb": "AWB1234567890",
        "status": "SHIPPED",
        "ndr_reason": None,
        "ts": timeline.now_iso(),
    }
    raw = json.dumps(payload).encode()
    headers = {
        "Content-Type": "application/json",
        "X-RTO-Signature": sign(raw, settings.webhook_secret),
    }

    first = client.post("/webhooks/courier", content=raw, headers=headers)
    assert first.status_code == 200
    assert first.json() == {"ok": True, "state": "SHIPPED"}

    replay = client.post("/webhooks/courier", content=raw, headers=headers)
    assert replay.status_code == 200
    assert replay.json() == {"ok": True, "state": None}

    missing_payload = {**payload, "event_id": "ce_wh_404", "order_id": "RS-999999"}
    missing_raw = json.dumps(missing_payload).encode()
    missing_resp = client.post(
        "/webhooks/courier",
        content=missing_raw,
        headers={
            "Content-Type": "application/json",
            "X-RTO-Signature": sign(missing_raw, settings.webhook_secret),
        },
    )
    assert missing_resp.status_code == 404

    bad_sig_resp = client.post(
        "/webhooks/courier",
        content=raw,
        headers={
            "Content-Type": "application/json",
            "X-RTO-Signature": sign(raw, "wrong-secret"),
        },
    )
    assert bad_sig_resp.status_code == 401


def test_sim_courier_all_statuses_and_missing_order(client: TestClient) -> None:
    """POST /api/sim/courier handles all five courier statuses and returns 404 for unknown order."""
    repo = get_repo()

    o_ship = _make_order(repo, state="READY_TO_SHIP")
    r_ship = client.post("/api/sim/courier", json={"order_id": o_ship.order_id, "status": "SHIPPED"})
    assert r_ship.status_code == 200
    assert r_ship.json() == {"ok": True, "state": "SHIPPED"}

    o_ofd = _make_order(repo, state="SHIPPED")
    r_ofd = client.post(
        "/api/sim/courier",
        json={"order_id": o_ofd.order_id, "status": "OUT_FOR_DELIVERY"},
    )
    assert r_ofd.status_code == 200
    assert r_ofd.json() == {"ok": True, "state": "OUT_FOR_DELIVERY"}

    o_ndr = _make_order(repo, state="OUT_FOR_DELIVERY")
    r_ndr = client.post(
        "/api/sim/courier",
        json={"order_id": o_ndr.order_id, "status": "NDR", "ndr_reason": "COD_NOT_READY"},
    )
    assert r_ndr.status_code == 200
    assert r_ndr.json() == {"ok": True, "state": "NDR"}

    o_del = _make_order(repo, state="OUT_FOR_DELIVERY")
    r_del = client.post(
        "/api/sim/courier",
        json={"order_id": o_del.order_id, "status": "DELIVERED"},
    )
    assert r_del.status_code == 200
    assert r_del.json() == {"ok": True, "state": "DELIVERED"}

    o_rto = _make_order(repo, state="OUT_FOR_DELIVERY")
    r_rto = client.post(
        "/api/sim/courier",
        json={"order_id": o_rto.order_id, "status": "RTO_INITIATED"},
    )
    assert r_rto.status_code == 200
    assert r_rto.json() == {"ok": True, "state": "RTO_INITIATED"}

    r_missing = client.post(
        "/api/sim/courier",
        json={"order_id": "RS-999999", "status": "SHIPPED"},
    )
    assert r_missing.status_code == 404
