# OWNER: A
"""Unit and end-to-end tests for routing policy, READY rule, and escalation."""
import pytest
from app.models import (
    Address,
    AddressStatus,
    Customer,
    IntentStatus,
    LineItem,
    Order,
    OrderState,
    Payment,
    PaymentMode,
    PaymentStatus,
    RiskAssessment,
    RiskBand,
)
from app.repo import get_repo
from app.services import address as address_svc
from app.services import policy as policy_svc
from app.services import whatsapp
from app.services.demo_templates import DEFAULT_POLICY
from fastapi.testclient import TestClient


def _make_scored_order(
    *,
    order_id: str = "RS-2001",
    band: RiskBand = "HIGH",
    state: OrderState = "SCORED",
    payment_mode: PaymentMode = "COD",
    payment_status: PaymentStatus = "PENDING",
    intent_status: IntentStatus = "UNKNOWN",
    address_status: AddressStatus = "NEEDS_REVIEW",
) -> Order:
    """Create and persist an Order fixture with an attached RiskAssessment."""
    score_by_band = {"LOW": 0.20, "MEDIUM": 0.45, "HIGH": 0.70, "VERY_HIGH": 0.90}
    order = Order(
        order_id=order_id,
        merchant_id="kesar-demo",
        merchant_order_id=f"KC-{order_id}",
        created_at="2026-11-20T06:00:00Z",
        state=state,
        customer=Customer(
            customer_id="cus_policy01",
            name="Priya Deshmukh",
            phone="+919800000001",
            preferred_language="hi",
            prior_orders=0,
            prior_rto=0,
        ),
        items=[
            LineItem(
                sku="KUM-OIL-30",
                name="Kumkumadi Face Oil 30ml",
                qty=1,
                price_inr=1499,
            )
        ],
        order_value_inr=1499,
        payment=Payment(
            mode=payment_mode,
            status=payment_status,
            amount_inr=1499,
        ),
        address=Address(
            raw="Near Ganesh temple, Kothrud, Pune 411038",
            city="Pune",
            pincode="411038",
            completeness_score=0.5,
        ),
        address_status=address_status,
        intent_status=intent_status,
        risk=RiskAssessment(
            score=score_by_band[band],
            band=band,
            ml_score=None,
            rules_score=score_by_band[band],
            method="rules_only",
            reasons=[],
            model_version=None,
            scored_at="2026-11-20T06:00:01Z",
        ),
        updated_at="2026-11-20T06:00:01Z",
    )
    get_repo().save_order(order)
    return order


def test_route_low_cod_approves_and_marks_ready() -> None:
    """LOW + COD routes to READY_TO_SHIP, sets COD_APPROVED, and logs all three events."""
    repo = get_repo()
    order = _make_scored_order(order_id="RS-2010", band="LOW", payment_mode="COD")

    routed = policy_svc.route(repo, order, DEFAULT_POLICY)

    assert routed.state == "READY_TO_SHIP"
    assert routed.payment.status == "COD_APPROVED"
    events = repo.list_events(order.order_id)
    assert [ev.type for ev in events] == ["ROUTED", "COD_APPROVED", "READY_TO_SHIP"]
    assert all(ev.actor == "policy-engine" for ev in events)
    assert all(ev.source == "system_observed" for ev in events)
    assert events[0].title == "Routed to READY_TO_SHIP"
    assert events[0].detail == {"band": "LOW", "state": "READY_TO_SHIP"}


def test_route_low_prepaid_skips_cod_approved() -> None:
    """LOW + PREPAID routes to READY_TO_SHIP without emitting COD_APPROVED."""
    repo = get_repo()
    order = _make_scored_order(
        order_id="RS-2011",
        band="LOW",
        payment_mode="PREPAID",
        payment_status="PAID",
    )

    routed = policy_svc.route(repo, order, DEFAULT_POLICY)

    assert routed.state == "READY_TO_SHIP"
    assert routed.payment.status == "PAID"
    assert [ev.type for ev in repo.list_events(order.order_id)] == ["ROUTED", "READY_TO_SHIP"]


def test_route_medium_calls_whatsapp_opener_and_survives_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MEDIUM routes to AWAITING_CONFIRMATION and tolerates whatsapp.send_opener failure."""
    repo = get_repo()
    called: list[str] = []

    def _failing_opener(r, o) -> None:
        _ = r
        called.append(o.order_id)
        raise RuntimeError("WhatsApp stub failed")

    monkeypatch.setattr(whatsapp, "send_opener", _failing_opener)
    order = _make_scored_order(order_id="RS-2012", band="MEDIUM")

    routed = policy_svc.route(repo, order, DEFAULT_POLICY)

    assert routed.state == "AWAITING_CONFIRMATION"
    assert routed.next_action == "Waiting for WhatsApp confirmation"
    assert called == ["RS-2012"]
    assert [ev.type for ev in repo.list_events(order.order_id)] == ["ROUTED"]


def test_route_high_and_very_high_and_idempotency() -> None:
    """HIGH -> AWAITING_CALL, VERY_HIGH -> HELD_FOR_REVIEW; routing twice is idempotent."""
    repo = get_repo()
    high_order = _make_scored_order(order_id="RS-2013", band="HIGH")
    high_routed = policy_svc.route(repo, high_order, DEFAULT_POLICY)
    assert high_routed.state == "AWAITING_CALL"
    assert high_routed.next_action == "Call customer"
    assert [ev.type for ev in repo.list_events("RS-2013")] == ["ROUTED"]

    # Calling route a second time must not duplicate events or mutate state.
    high_again = policy_svc.route(repo, high_routed, DEFAULT_POLICY)
    assert high_again.state == "AWAITING_CALL"
    assert len(repo.list_events("RS-2013")) == 1

    vh_order = _make_scored_order(order_id="RS-2014", band="VERY_HIGH")
    vh_routed = policy_svc.route(repo, vh_order, DEFAULT_POLICY)
    assert vh_routed.state == "HELD_FOR_REVIEW"
    assert vh_routed.next_action == "Merchant review needed"
    assert [ev.type for ev in repo.list_events("RS-2014")] == ["ROUTED"]


def test_apply_ready_rule_cod_allowed_transitions_to_ready() -> None:
    """Confirmed + verified + COD + allowed band -> READY_TO_SHIP + COD_APPROVED."""
    repo = get_repo()
    order = _make_scored_order(
        order_id="RS-2020",
        band="HIGH",
        state="AWAITING_CALL",
        payment_mode="COD",
        payment_status="PENDING",
        intent_status="CONFIRMED",
        address_status="VERIFIED",
    )

    policy = DEFAULT_POLICY.model_copy(update={"allow_cod_bands": ["LOW", "MEDIUM", "HIGH"]})
    updated = policy_svc.apply_ready_rule(repo, order, policy)

    assert updated.state == "READY_TO_SHIP"
    assert updated.payment.status == "COD_APPROVED"
    assert [ev.type for ev in repo.list_events(order.order_id)] == [
        "COD_APPROVED",
        "READY_TO_SHIP",
    ]


def test_apply_ready_rule_paid_very_high_transitions_to_ready() -> None:
    """Confirmed + corrected + PAID on VERY_HIGH transitions to READY_TO_SHIP."""
    repo = get_repo()
    order = _make_scored_order(
        order_id="RS-2021",
        band="VERY_HIGH",
        state="HELD_FOR_REVIEW",
        payment_mode="PREPAID",
        payment_status="PAID",
        intent_status="CONFIRMED",
        address_status="CORRECTED",
    )

    policy = DEFAULT_POLICY.model_copy(update={"allow_cod_bands": ["LOW", "MEDIUM", "HIGH"]})
    updated = policy_svc.apply_ready_rule(repo, order, policy)

    assert updated.state == "READY_TO_SHIP"
    assert updated.payment.status == "PAID"
    assert [ev.type for ev in repo.list_events(order.order_id)] == ["READY_TO_SHIP"]


def test_apply_ready_rule_declined_cancels_without_invented_event() -> None:
    """intent_status == DECLINED moves to CANCELLED with no new event invented."""
    repo = get_repo()
    order = _make_scored_order(
        order_id="RS-2022",
        band="HIGH",
        state="AWAITING_CALL",
        intent_status="DECLINED",
    )

    policy = DEFAULT_POLICY.model_copy(update={"allow_cod_bands": ["LOW", "MEDIUM", "HIGH"]})
    updated = policy_svc.apply_ready_rule(repo, order, policy)

    assert updated.state == "CANCELLED"
    assert repo.list_events(order.order_id) == []


def test_apply_ready_rule_held_unconfirmed_and_cod_disallowed_stay_unchanged() -> None:
    """HELD_FOR_REVIEW with unconfirmed intent or COD on disallowed band stays unchanged."""
    repo = get_repo()
    unconfirmed = _make_scored_order(
        order_id="RS-2023",
        band="VERY_HIGH",
        state="HELD_FOR_REVIEW",
        intent_status="UNKNOWN",
        address_status="VERIFIED",
    )
    res1 = policy_svc.apply_ready_rule(repo, unconfirmed, DEFAULT_POLICY)
    assert res1.state == "HELD_FOR_REVIEW"
    assert repo.list_events("RS-2023") == []

    disallowed_cod = _make_scored_order(
        order_id="RS-2024",
        band="VERY_HIGH",
        state="HELD_FOR_REVIEW",
        payment_mode="COD",
        payment_status="PENDING",
        intent_status="CONFIRMED",
        address_status="VERIFIED",
    )
    res2 = policy_svc.apply_ready_rule(repo, disallowed_cod, DEFAULT_POLICY)
    assert res2.state == "HELD_FOR_REVIEW"
    assert res2.payment.status == "PENDING"
    assert repo.list_events("RS-2024") == []


def test_escalate_transitions_and_noop_states() -> None:
    """escalate moves AWAITING_CONFIRMATION -> AWAITING_CALL -> HELD_FOR_REVIEW, keeping band."""
    repo = get_repo()
    order = _make_scored_order(
        order_id="RS-2030",
        band="MEDIUM",
        state="AWAITING_CONFIRMATION",
    )

    step1 = policy_svc.escalate(repo, order, DEFAULT_POLICY)
    assert step1.state == "AWAITING_CALL"
    assert step1.risk is not None and step1.risk.band == "MEDIUM"

    step2 = policy_svc.escalate(repo, step1, DEFAULT_POLICY)
    assert step2.state == "HELD_FOR_REVIEW"
    assert step2.risk is not None and step2.risk.band == "MEDIUM"

    # Already HELD_FOR_REVIEW -> no-op
    step3 = policy_svc.escalate(repo, step2, DEFAULT_POLICY)
    assert step3.state == "HELD_FOR_REVIEW"

    events = repo.list_events("RS-2030")
    assert [ev.type for ev in events] == ["ESCALATED", "ESCALATED"]
    assert events[0].detail == {"from": "AWAITING_CONFIRMATION", "to": "AWAITING_CALL"}
    assert events[1].detail == {"from": "AWAITING_CALL", "to": "HELD_FOR_REVIEW"}

    # Other states (READY_TO_SHIP, CANCELLED, SCORED) -> no-op
    for idx, state in enumerate(("READY_TO_SHIP", "CANCELLED", "SCORED"), start=1):
        other = _make_scored_order(order_id=f"RS-203{idx}", band="LOW", state=state)  # type: ignore[arg-type]
        result = policy_svc.escalate(repo, other, DEFAULT_POLICY)
        assert result.state == state
        assert repo.list_events(other.order_id) == []


def test_e2e_demo_new_order_priya_hero_real_address(client: TestClient) -> None:
    """POST /api/demo/new-order PRIYA_HERO yields AWAITING_CALL with RISK_SCORED and ROUTED."""
    try:
        address_svc.analyze("Near Ganesh temple, Kothrud, Pune 411038", "Pune", "411038")
    except NotImplementedError:
        pytest.skip("needs feat/address-intel")

    resp = client.post("/api/demo/new-order", json={"template": "PRIYA_HERO"})
    assert resp.status_code == 200
    order_id = resp.json()["order_id"]

    detail = client.get(f"/api/orders/{order_id}").json()
    assert detail["order"]["state"] == "AWAITING_CALL"
    event_types = [ev["type"] for ev in detail["events"]]
    assert "RISK_SCORED" in event_types
    assert "ROUTED" in event_types


def test_e2e_demo_new_order_priya_hero_with_stubbed_address(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Full HTTP pipeline routes Priya hero to AWAITING_CALL when address analysis runs."""
    monkeypatch.setattr(
        address_svc,
        "analyze",
        lambda raw, city, pincode: Address(
            raw=raw,
            landmark="Ganesh temple",
            locality="Kothrud",
            city=city,
            state="Maharashtra",
            pincode=pincode,
            missing_fields=["flat_house", "building"],
            issues=[],
            completeness_score=0.5,
        ),
    )

    resp = client.post("/api/demo/new-order", json={"template": "PRIYA_HERO"})
    assert resp.status_code == 200
    order_id = resp.json()["order_id"]

    detail = client.get(f"/api/orders/{order_id}").json()
    assert detail["order"]["state"] == "AWAITING_CALL"
    assert detail["order"]["risk"]["band"] == "HIGH"
    event_types = [ev["type"] for ev in detail["events"]]
    assert "RISK_SCORED" in event_types
    assert "ROUTED" in event_types
