# OWNER: A
"""Unit and API tests for tools/executor.py guardrails and policy checks."""
from app.models import (
    Address,
    AddressStatus,
    Customer,
    Interaction,
    LineItem,
    NdrCase,
    Order,
    OrderState,
    Payment,
    PaymentMode,
    PaymentStatus,
    RiskAssessment,
    RiskBand,
    RiskReason,
    ToolResult,
)
from app.repo import get_repo
from app.repo.base import Repo
from app.services.timeline import now_iso
from app.tools import executor
from fastapi.testclient import TestClient


def _make_order(
    repo: Repo,
    *,
    order_id: str = "RS-9001",
    state: OrderState = "AWAITING_CALL",
    band: RiskBand | None = "HIGH",
    payment_mode: PaymentMode = "COD",
    payment_status: PaymentStatus = "PENDING",
    address_status: AddressStatus = "VERIFIED",
    address: Address | None = None,
    ndr_case: NdrCase | None = None,
) -> Order:
    """Create, save, and return a synthetic test Order in repo."""
    ts = now_iso()
    addr = address or Address(
        raw="Flat 302, Shanti Heights, Kothrud, Pune 411038",
        flat_house="302",
        building="Shanti Heights",
        landmark="Ganesh Temple",
        locality="Kothrud",
        city="Pune",
        state="Maharashtra",
        pincode="411038",
        missing_fields=[],
        issues=[],
        completeness_score=1.0,
    )
    band_scores = {"LOW": 0.15, "MEDIUM": 0.45, "HIGH": 0.72, "VERY_HIGH": 0.91}
    risk = (
        RiskAssessment(
            score=band_scores[band],
            band=band,
            ml_score=None,
            rules_score=band_scores[band],
            method="rules_only",
            reasons=[RiskReason(code="FIRST_TIME_COD", label="First-time COD customer", weight=0.25)],
            scored_at=ts,
        )
        if band is not None
        else None
    )
    order = Order(
        order_id=order_id,
        merchant_id="kesar-demo",
        merchant_order_id=f"KC-{order_id}",
        created_at=ts,
        state=state,
        customer=Customer(
            customer_id="cus_test01",
            name="Priya Deshmukh",
            phone="+919800000001",
            preferred_language="hi",
        ),
        items=[LineItem(sku="KUM-OIL-30", name="Kumkumadi Face Oil 30ml", qty=1, price_inr=1499)],
        order_value_inr=1499,
        payment=Payment(mode=payment_mode, status=payment_status, amount_inr=1499),
        address=addr,
        address_status=address_status,
        intent_status="UNKNOWN",
        risk=risk,
        ndr_case=ndr_case,
        updated_at=ts,
    )
    repo.save_order(order)
    return order


def test_confirm_intent_true_and_false() -> None:
    """confirm_intent(true) triggers READY_TO_SHIP + COD_APPROVED; false triggers CANCELLED."""
    repo = get_repo()
    repo.save_policy(
        repo.get_policy("kesar-demo").model_copy(update={"allow_cod_bands": ["LOW", "MEDIUM", "HIGH"]})
    )
    order = _make_order(
        repo,
        order_id="RS-9101",
        state="AWAITING_CALL",
        band="HIGH",
        address_status="VERIFIED",
    )

    res = executor.execute(repo, order.order_id, None, "confirm_intent", {"confirmed": True}, "VOICE")
    assert res.ok is True
    assert res.policy_blocked is False
    assert res.order_state == "READY_TO_SHIP"

    updated = repo.get_order(order.order_id)
    assert updated is not None
    assert updated.state == "READY_TO_SHIP"
    assert updated.payment.status == "COD_APPROVED"
    assert updated.intent_status == "CONFIRMED"
    event_types = [e.type for e in repo.list_events(order.order_id)]
    assert "INTENT_CONFIRMED" in event_types
    assert "COD_APPROVED" in event_types
    assert "READY_TO_SHIP" in event_types

    order2 = _make_order(repo, order_id="RS-9102", state="AWAITING_CALL", band="HIGH")
    res2 = executor.execute(
        repo,
        order2.order_id,
        None,
        "confirm_intent",
        {"confirmed": False, "reason": "Ordered by mistake"},
        "VOICE",
    )
    assert res2.ok is True
    assert res2.order_state == "CANCELLED"
    updated2 = repo.get_order(order2.order_id)
    assert updated2 is not None
    assert updated2.state == "CANCELLED"
    assert updated2.intent_status == "DECLINED"
    events2 = repo.list_events(order2.order_id)
    assert events2[-1].type == "INTENT_DECLINED"
    assert events2[-1].detail == {"reason": "Ordered by mistake"}


def test_update_address_guardrails_and_valid_update() -> None:
    """update_address enforces readback, pincode validity, city match, and updates missing_fields."""
    repo = get_repo()
    incomplete_addr = Address(
        raw="Near Ganesh temple, Kothrud, Pune 411038",
        flat_house=None,
        building=None,
        landmark="Ganesh temple",
        locality="Kothrud",
        city="Pune",
        pincode="411038",
        missing_fields=["flat_house", "building"],
        issues=[],
        completeness_score=0.5,
    )
    order = _make_order(
        repo,
        order_id="RS-9201",
        address_status="INCOMPLETE",
        address=incomplete_addr,
    )

    # Without readback -> blocked, address unchanged
    no_rb = executor.execute(
        repo,
        order.order_id,
        None,
        "update_address",
        {"flat_house": "B-204", "building": "Lotus Heights", "customer_confirmed_readback": False},
        "VOICE",
    )
    assert no_rb.ok is False
    assert no_rb.policy_blocked is True
    assert no_rb.block_reason == "READBACK_REQUIRED"
    after_no_rb = repo.get_order(order.order_id)
    assert after_no_rb is not None
    assert after_no_rb.address.flat_house is None
    assert any(e.type == "POLICY_BLOCKED" for e in repo.list_events(order.order_id))

    # Bad pincode -> blocked PINCODE_INVALID
    bad_pin = executor.execute(
        repo,
        order.order_id,
        None,
        "update_address",
        {"flat_house": "B-204", "pincode": "1234", "customer_confirmed_readback": True},
        "VOICE",
    )
    assert bad_pin.ok is False
    assert bad_pin.policy_blocked is True
    assert bad_pin.block_reason == "PINCODE_INVALID"

    # Pincode-city mismatch -> blocked PINCODE_CITY_MISMATCH
    mismatch = executor.execute(
        repo,
        order.order_id,
        None,
        "update_address",
        {"city": "Mumbai", "pincode": "411038", "customer_confirmed_readback": True},
        "VOICE",
    )
    assert mismatch.ok is False
    assert mismatch.policy_blocked is True
    assert mismatch.block_reason == "PINCODE_CITY_MISMATCH"

    # Valid update -> ADDRESS_UPDATED, missing_fields shrinks, address_status=CORRECTED
    ok_res = executor.execute(
        repo,
        order.order_id,
        None,
        "update_address",
        {
            "flat_house": "B-204",
            "building": "Lotus Heights",
            "customer_confirmed_readback": True,
        },
        "VOICE",
    )
    assert ok_res.ok is True
    assert ok_res.policy_blocked is False
    updated = repo.get_order(order.order_id)
    assert updated is not None
    assert updated.address_status == "CORRECTED"
    assert len(updated.address.missing_fields) < len(incomplete_addr.missing_fields)
    assert updated.address.missing_fields == []
    assert "B-204" in updated.address.raw
    assert updated.address.raw.endswith("Pune 411038")
    events = repo.list_events(order.order_id)
    addr_events = [e for e in events if e.type == "ADDRESS_UPDATED"]
    assert len(addr_events) == 1
    assert addr_events[0].source == "customer_reported"


def test_send_prepaid_offer_guardrails_and_link_creation() -> None:
    """send_prepaid_offer enforces min_band and prepaid status, and never marks PAID."""
    repo = get_repo()

    # MEDIUM + PREPAID100 (min_band HIGH) -> blocked
    med = _make_order(repo, order_id="RS-9301", state="AWAITING_CONFIRMATION", band="MEDIUM")
    med_res = executor.execute(
        repo, med.order_id, None, "send_prepaid_offer", {"offer_id": "PREPAID100"}, "WHATSAPP_SIM"
    )
    assert med_res.ok is False
    assert med_res.policy_blocked is True
    assert med_res.block_reason == "OFFER_NOT_ALLOWED"

    # HIGH + PREPAID100 -> link created, payment.status == LINK_SENT (never PAID)
    high = _make_order(repo, order_id="RS-9302", state="AWAITING_CALL", band="HIGH")
    high_res = executor.execute(
        repo, high.order_id, None, "send_prepaid_offer", {"offer_id": "PREPAID100"}, "VOICE"
    )
    assert high_res.ok is True
    assert high_res.policy_blocked is False
    assert high_res.data["amount_inr"] == 1399
    assert "/pay/lnk_" in high_res.data["link_url"]

    updated_high = repo.get_order(high.order_id)
    assert updated_high is not None
    assert updated_high.payment.status == "LINK_SENT"
    assert updated_high.payment.status != "PAID"
    assert updated_high.payment.link_id is not None
    assert repo.get_payment_link(updated_high.payment.link_id) is not None
    event_types = [e.type for e in repo.list_events(high.order_id)]
    assert event_types == ["OFFER_SENT", "PAYMENT_LINK_CREATED"]

    # PREPAID order -> blocked ALREADY_PREPAID
    prepaid = _make_order(
        repo,
        order_id="RS-9303",
        state="AWAITING_CALL",
        band="LOW",
        payment_mode="PREPAID",
        payment_status="PAID",
    )
    prepaid_res = executor.execute(
        repo, prepaid.order_id, None, "send_prepaid_offer", {"offer_id": "PREPAID100"}, "VOICE"
    )
    assert prepaid_res.ok is False
    assert prepaid_res.policy_blocked is True
    assert prepaid_res.block_reason == "ALREADY_PREPAID"


def test_keep_cod_blocked_on_very_high() -> None:
    """keep_cod is blocked when order band is not in policy.allow_cod_bands."""
    repo = get_repo()
    vh = _make_order(repo, order_id="RS-9401", state="HELD_FOR_REVIEW", band="VERY_HIGH")
    res = executor.execute(repo, vh.order_id, None, "keep_cod", {}, "VOICE")
    assert res.ok is False
    assert res.policy_blocked is True
    assert res.block_reason == "COD_NOT_ALLOWED"
    assert any(e.type == "POLICY_BLOCKED" for e in repo.list_events(vh.order_id))


def test_ndr_tools_no_case_and_dispute_sequence() -> None:
    """NDR tools block without ndr_case and emit statement -> dispute -> reattempt in order."""
    repo = get_repo()
    no_ndr = _make_order(repo, order_id="RS-9501", state="OUT_FOR_DELIVERY", band="MEDIUM", ndr_case=None)
    stmt_blocked = executor.execute(
        repo,
        no_ndr.order_id,
        None,
        "record_ndr_statement",
        {"courier_visited": "no", "courier_called": "no"},
        "VOICE",
    )
    assert stmt_blocked.ok is False
    assert stmt_blocked.policy_blocked is True
    assert stmt_blocked.block_reason == "NO_OPEN_NDR"

    reattempt_blocked = executor.execute(
        repo,
        no_ndr.order_id,
        None,
        "request_reattempt",
        {"slot": "Tomorrow 10am-2pm"},
        "VOICE",
    )
    assert reattempt_blocked.ok is False
    assert reattempt_blocked.policy_blocked is True
    assert reattempt_blocked.block_reason == "NO_OPEN_NDR"

    ndr_order = _make_order(
        repo,
        order_id="RS-9502",
        state="NDR",
        band="MEDIUM",
        ndr_case=NdrCase(
            case_id="NDR-RS-9502",
            order_id="RS-9502",
            status="OPEN",
            attempts=[{"attempt_no": 1, "reason": "CUSTOMER_UNAVAILABLE", "ts": now_iso()}],
        ),
    )
    s_res = executor.execute(
        repo,
        ndr_order.order_id,
        None,
        "record_ndr_statement",
        {"courier_visited": "no", "courier_called": "no", "next_slot": "Tomorrow 10am-1pm"},
        "VOICE",
    )
    assert s_res.ok is True

    r_res = executor.execute(
        repo,
        ndr_order.order_id,
        None,
        "request_reattempt",
        {"slot": "Tomorrow 10am-1pm"},
        "VOICE",
    )
    assert r_res.ok is True

    events = repo.list_events(ndr_order.order_id)
    assert [e.type for e in events] == [
        "NDR_STATEMENT_RECORDED",
        "DISPUTE_FILED",
        "REATTEMPT_REQUESTED",
    ]
    assert events[0].source == "customer_reported"
    assert events[1].source == "customer_reported"
    assert events[1].title == "Attempt disputed (customer-reported)"
    saved = repo.get_order(ndr_order.order_id)
    assert saved is not None and saved.ndr_case is not None
    assert saved.ndr_case.dispute_id == f"DSP-{ndr_order.order_id}"
    assert saved.ndr_case.reattempt_requested_for == "Tomorrow 10am-1pm"


def test_closed_order_unknown_tool_and_invalid_args() -> None:
    """Closed orders block with ORDER_CLOSED; unknown tools and bad args fail without events."""
    repo = get_repo()
    closed = _make_order(repo, order_id="RS-9601", state="DELIVERED", band="LOW")
    closed_res = executor.execute(
        repo, closed.order_id, None, "confirm_intent", {"confirmed": True}, "VOICE"
    )
    assert closed_res.ok is False
    assert closed_res.policy_blocked is True
    assert closed_res.block_reason == "ORDER_CLOSED"

    unknown_res = executor.execute(repo, closed.order_id, None, "nonexistent_tool", {}, "VOICE")
    assert unknown_res.ok is False
    assert unknown_res.policy_blocked is False

    open_order = _make_order(repo, order_id="RS-9602", state="AWAITING_CALL", band="HIGH")
    bad_args = executor.execute(
        repo, open_order.order_id, None, "confirm_intent", {"confirmed": True, "extra": 1}, "VOICE"
    )
    assert bad_args.ok is False
    assert bad_args.policy_blocked is False
    assert bad_args.message_for_agent == "Missing or invalid information."
    assert repo.list_events(open_order.order_id) == []


def test_other_tools_and_api_endpoint(client: TestClient) -> None:
    """Remaining tools succeed and POST /api/tools/confirm_intent returns a valid ToolResult."""
    repo = get_repo()
    repo.save_policy(
        repo.get_policy("kesar-demo").model_copy(update={"allow_cod_bands": ["LOW", "MEDIUM", "HIGH"]})
    )
    order = _make_order(repo, order_id="RS-9701", state="AWAITING_CALL", band="HIGH")
    interaction = Interaction(
        interaction_id="int_wa_01",
        order_id=order.order_id,
        channel="WHATSAPP_SIM",
        workflow="PRE_DISPATCH",
        language="hi",
        started_at=now_iso(),
    )
    repo.save_interaction(interaction)

    avail = executor.execute(
        repo,
        order.order_id,
        None,
        "record_delivery_availability",
        {"preferred_slot": "Evening 6-8pm", "instructions": "Call on gate"},
        "VOICE",
    )
    assert avail.ok is True

    handoff = executor.execute(
        repo,
        order.order_id,
        None,
        "request_human_handoff",
        {"reason": "Customer requested supervisor"},
        "VOICE",
    )
    assert handoff.ok is True
    after_handoff = repo.get_order(order.order_id)
    assert after_handoff is not None
    assert after_handoff.next_action == "Merchant follow-up needed"

    ended = executor.execute(
        repo, order.order_id, None, "end_call", {"summary": "Order discussed."}, "VOICE"
    )
    assert ended.ok is True
    assert ended.message_for_agent == "Call ended."

    resp = client.post(
        "/api/tools/confirm_intent",
        json={
            "order_id": order.order_id,
            "interaction_id": interaction.interaction_id,
            "args": {"confirmed": True},
        },
    )
    assert resp.status_code == 200
    parsed = ToolResult.model_validate(resp.json())
    assert parsed.ok is True
    assert parsed.tool == "confirm_intent"
    assert parsed.order_state == "READY_TO_SHIP"
    intent_events = [e for e in repo.list_events(order.order_id) if e.type == "INTENT_CONFIRMED"]
    assert len(intent_events) == 1
    assert intent_events[0].channel == "WHATSAPP_SIM"
