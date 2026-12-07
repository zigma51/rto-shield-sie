# OWNER: A
"""Tests for W3 voice flow fixes: next_step guidance, reattempt guards, end_call guard, prompts."""
import pytest
from app.config import get_settings
from app.models import Interaction, NdrCase, RiskAssessment
from app.repo import get_repo
from app.services import timeline, voice, whatsapp
from app.services.demo_templates import DEFAULT_POLICY
from app.tools import executor
from fastapi.testclient import TestClient


def _seed_demo(client: TestClient) -> None:
    """Reset and populate the in-memory repository with demo orders RS-1042 and RS-1077."""
    resp = client.post("/api/demo/reset")
    assert resp.status_code == 200


def _trigger_ndr(
    client: TestClient,
    order_id: str = "RS-1077",
    reason: str = "CUSTOMER_UNAVAILABLE",
) -> None:
    """Simulate a courier NDR event for the given order via POST /api/sim/courier."""
    resp = client.post(
        "/api/sim/courier",
        json={"order_id": order_id, "status": "NDR", "ndr_reason": reason},
    )
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "state": "NDR"}


def test_ndr_statement_then_reattempt_updates_next_action_and_keeps_statement_clean(
    client: TestClient,
) -> None:
    """NDR statement -> reattempt on RS-1077 files dispute once, updates next_action, adds next_step."""
    _seed_demo(client)
    _trigger_ndr(client, "RS-1077", "CUSTOMER_UNAVAILABLE")
    repo = get_repo()

    stmt_resp = client.post(
        "/api/tools/record_ndr_statement",
        json={
            "order_id": "RS-1077",
            "interaction_id": None,
            "args": {
                "courier_visited": "no",
                "courier_called": "no",
                "next_slot": "Tomorrow 4-6pm",
            },
        },
    )
    assert stmt_resp.status_code == 200
    stmt_body = stmt_resp.json()
    assert stmt_body["ok"] is True
    assert "next_step" in stmt_body["data"]
    assert "request_reattempt" in stmt_body["data"]["next_step"]

    after_stmt = repo.get_order("RS-1077")
    assert after_stmt is not None
    assert after_stmt.next_action == "Customer contacted; waiting for a reattempt slot"
    assert after_stmt.ndr_case is not None
    assert after_stmt.ndr_case.customer_statement is not None
    assert "next_step" not in after_stmt.ndr_case.customer_statement

    stmt_events = [e for e in repo.list_events("RS-1077") if e.type == "NDR_STATEMENT_RECORDED"]
    assert len(stmt_events) == 1
    assert "next_step" not in stmt_events[0].detail

    reattempt_resp = client.post(
        "/api/tools/request_reattempt",
        json={
            "order_id": "RS-1077",
            "interaction_id": None,
            "args": {"slot": "Tomorrow 4-6pm"},
        },
    )
    assert reattempt_resp.status_code == 200
    reattempt_body = reattempt_resp.json()
    assert reattempt_body["ok"] is True
    assert "next_step" in reattempt_body["data"]
    assert "Tomorrow 4-6pm" in reattempt_body["data"]["next_step"]
    assert "end_call" in reattempt_body["data"]["next_step"]

    after_reattempt = repo.get_order("RS-1077")
    assert after_reattempt is not None
    assert after_reattempt.next_action == "Reattempt requested for Tomorrow 4-6pm; waiting for courier"
    assert after_reattempt.ndr_case is not None
    assert after_reattempt.ndr_case.status == "REATTEMPT_REQUESTED"
    assert after_reattempt.ndr_case.dispute_id == "DSP-RS-1077"

    events = repo.list_events("RS-1077")
    assert [e.type for e in events if e.type == "DISPUTE_FILED"] == ["DISPUTE_FILED"]
    assert [e.type for e in events if e.type == "REATTEMPT_REQUESTED"] == ["REATTEMPT_REQUESTED"]


def test_request_reattempt_before_statement_refused_without_events(client: TestClient) -> None:
    """request_reattempt before record_ndr_statement fails cleanly without adding events."""
    _seed_demo(client)
    _trigger_ndr(client, "RS-1077", "CUSTOMER_UNAVAILABLE")
    repo = get_repo()
    events_before = len(repo.list_events("RS-1077"))

    res = executor.execute(
        repo,
        "RS-1077",
        None,
        "request_reattempt",
        {"slot": "Tomorrow 10am-12pm"},
        "VOICE",
    )
    assert res.ok is False
    assert res.policy_blocked is False
    assert "First ask" in res.message_for_agent
    assert len(repo.list_events("RS-1077")) == events_before


def test_request_reattempt_idempotent_same_slot_and_single_dispute_on_new_slot(
    client: TestClient,
) -> None:
    """Repeating same slot writes no events; a different slot writes one REATTEMPT_REQUESTED only."""
    _seed_demo(client)
    _trigger_ndr(client, "RS-1077", "CUSTOMER_UNAVAILABLE")
    repo = get_repo()

    s_res = executor.execute(
        repo,
        "RS-1077",
        None,
        "record_ndr_statement",
        {"courier_visited": "no", "courier_called": "no"},
        "VOICE",
    )
    assert s_res.ok is True

    first = executor.execute(
        repo,
        "RS-1077",
        None,
        "request_reattempt",
        {"slot": "Tomorrow 4-6pm"},
        "VOICE",
    )
    assert first.ok is True
    count_after_first = len(repo.list_events("RS-1077"))

    # Repeat exact same slot -> ok, same message, no new events
    repeat = executor.execute(
        repo,
        "RS-1077",
        None,
        "request_reattempt",
        {"slot": "Tomorrow 4-6pm"},
        "VOICE",
    )
    assert repeat.ok is True
    assert repeat.message_for_agent == first.message_for_agent
    assert repeat.data["next_step"] == first.data["next_step"]
    assert len(repo.list_events("RS-1077")) == count_after_first

    # Different slot -> updates slot + next_action, adds 1 REATTEMPT_REQUESTED, 0 extra DISPUTE_FILED
    updated_slot = executor.execute(
        repo,
        "RS-1077",
        None,
        "request_reattempt",
        {"slot": "Friday 10am-1pm"},
        "VOICE",
    )
    assert updated_slot.ok is True
    events = repo.list_events("RS-1077")
    assert len(events) == count_after_first + 1
    assert events[-1].type == "REATTEMPT_REQUESTED"
    assert len([e for e in events if e.type == "DISPUTE_FILED"]) == 1
    assert len([e for e in events if e.type == "REATTEMPT_REQUESTED"]) == 2

    order = repo.get_order("RS-1077")
    assert order is not None and order.ndr_case is not None
    assert order.ndr_case.reattempt_requested_for == "Friday 10am-1pm"
    assert order.next_action == "Reattempt requested for Friday 10am-1pm; waiting for courier"


def test_end_call_voice_guard_and_allowed_cases(client: TestClient) -> None:
    """VOICE end_call refuses unmet goals without events and allows met/handoff/declined/WhatsApp."""
    _seed_demo(client)
    repo = get_repo()

    # 1. NDR OPEN -> refused on VOICE, allowed on WHATSAPP_SIM
    _trigger_ndr(client, "RS-1077", "CUSTOMER_UNAVAILABLE")
    before = len(repo.list_events("RS-1077"))
    refused_open = executor.execute(
        repo, "RS-1077", None, "end_call", {"summary": "Done."}, "VOICE"
    )
    assert refused_open.ok is False
    assert refused_open.policy_blocked is False
    assert "what happened with the delivery" in refused_open.message_for_agent
    assert len(repo.list_events("RS-1077")) == before

    wa_open = executor.execute(
        repo, "RS-1077", None, "end_call", {"summary": "Done."}, "WHATSAPP_SIM"
    )
    assert wa_open.ok is True

    # 2. NDR CUSTOMER_CONTACTED -> refused on VOICE
    executor.execute(
        repo,
        "RS-1077",
        None,
        "record_ndr_statement",
        {"courier_visited": "yes", "courier_called": "yes"},
        "VOICE",
    )
    before_contacted = len(repo.list_events("RS-1077"))
    refused_contacted = executor.execute(
        repo, "RS-1077", None, "end_call", {"summary": "Done."}, "VOICE"
    )
    assert refused_contacted.ok is False
    assert refused_contacted.policy_blocked is False
    assert "delivery slot" in refused_contacted.message_for_agent
    assert len(repo.list_events("RS-1077")) == before_contacted

    # Allowed after reattempt requested
    executor.execute(
        repo, "RS-1077", None, "request_reattempt", {"slot": "Tomorrow 5pm"}, "VOICE"
    )
    allowed_reattempt = executor.execute(
        repo, "RS-1077", None, "end_call", {"summary": "Reattempt booked."}, "VOICE"
    )
    assert allowed_reattempt.ok is True

    # 3. Pre-dispatch UNKNOWN intent in AWAITING_CALL / AWAITING_CONFIRMATION / HELD_FOR_REVIEW
    for state in ("AWAITING_CALL", "AWAITING_CONFIRMATION", "HELD_FOR_REVIEW"):
        priya = repo.get_order("RS-1042")
        assert priya is not None
        priya.state = state
        priya.intent_status = "UNKNOWN"
        priya.next_action = "Call customer"
        repo.save_order(priya)
        ev_before = len(repo.list_events("RS-1042"))

        refused_pre = executor.execute(
            repo, "RS-1042", None, "end_call", {"summary": "Done."}, "VOICE"
        )
        assert refused_pre.ok is False
        assert refused_pre.policy_blocked is False
        assert "still wants the order" in refused_pre.message_for_agent
        assert len(repo.list_events("RS-1042")) == ev_before

        # WhatsApp channel end_call unchanged
        wa_pre = executor.execute(
            repo, "RS-1042", None, "end_call", {"summary": "Done."}, "WHATSAPP_SIM"
        )
        assert wa_pre.ok is True

    # Allowed after intent confirmed
    priya = repo.get_order("RS-1042")
    assert priya is not None
    priya.state = "AWAITING_CALL"
    repo.save_order(priya)
    executor.execute(repo, "RS-1042", None, "confirm_intent", {"confirmed": True}, "VOICE")
    allowed_confirmed = executor.execute(
        repo, "RS-1042", None, "end_call", {"summary": "Confirmed."}, "VOICE"
    )
    assert allowed_confirmed.ok is True

    # Allowed after intent declined (even though order transitions to CANCELLED)
    _seed_demo(client)
    decline_res = executor.execute(
        repo,
        "RS-1042",
        None,
        "confirm_intent",
        {"confirmed": False, "reason": "Changed mind"},
        "VOICE",
    )
    assert decline_res.ok is True
    assert decline_res.order_state == "CANCELLED"
    allowed_declined = executor.execute(
        repo, "RS-1042", None, "end_call", {"summary": "Customer declined."}, "VOICE"
    )
    assert allowed_declined.ok is True

    # Allowed after request_human_handoff (both pre-dispatch and NDR OPEN)
    _seed_demo(client)
    executor.execute(
        repo, "RS-1042", None, "request_human_handoff", {"reason": "Wants manager"}, "VOICE"
    )
    allowed_handoff_pre = executor.execute(
        repo, "RS-1042", None, "end_call", {"summary": "Handed off."}, "VOICE"
    )
    assert allowed_handoff_pre.ok is True

    _trigger_ndr(client, "RS-1077", "CUSTOMER_UNAVAILABLE")
    executor.execute(
        repo, "RS-1077", None, "request_human_handoff", {"reason": "Angry customer"}, "VOICE"
    )
    allowed_handoff_ndr = executor.execute(
        repo, "RS-1077", None, "end_call", {"summary": "Handed off NDR."}, "VOICE"
    )
    assert allowed_handoff_ndr.ok is True


def test_all_tools_return_next_step_and_whatsapp_never_leaks_it(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every tool returns data.next_step while WhatsApp replies and prompts never expose it."""
    _seed_demo(client)
    repo = get_repo()

    c_yes = executor.execute(repo, "RS-1042", None, "confirm_intent", {"confirmed": True}, "VOICE")
    assert c_yes.data["next_step"] == (
        "Order confirmed. Continue with the remaining goals, then ask if they need anything else."
    )

    addr_res = executor.execute(
        repo,
        "RS-1042",
        None,
        "update_address",
        {
            "flat_house": "B-204",
            "building": "Lotus Heights",
            "customer_confirmed_readback": True,
        },
        "VOICE",
    )
    assert addr_res.data["next_step"] == (
        "Address saved. Tell the customer it is saved. Continue with the remaining goals."
    )

    offer_res = executor.execute(
        repo, "RS-1042", None, "send_prepaid_offer", {"offer_id": "PREPAID100"}, "VOICE"
    )
    assert offer_res.data["next_step"] == (
        "Link sent. Say it only starts payment and is not complete. "
        "Ask if they have any question, then continue."
    )

    cod_res = executor.execute(repo, "RS-1042", None, "keep_cod", {}, "VOICE")
    assert cod_res.data["next_step"] == (
        "Noted. Confirm cash on delivery, then ask if they need anything else."
    )

    avail_res = executor.execute(
        repo,
        "RS-1042",
        None,
        "record_delivery_availability",
        {"preferred_slot": "Evening 6-8pm"},
        "VOICE",
    )
    assert avail_res.data["next_step"] == "Slot noted. Repeat it back, then continue."

    handoff_res = executor.execute(
        repo, "RS-1042", None, "request_human_handoff", {"reason": "Question"}, "VOICE"
    )
    assert handoff_res.data["next_step"] == (
        "Tell the customer a person from the merchant will follow up, then call end_call."
    )

    _seed_demo(client)
    c_no = executor.execute(
        repo, "RS-1042", None, "confirm_intent", {"confirmed": False}, "VOICE"
    )
    assert c_no.data["next_step"] == "Thank them politely and end the call with end_call."

    # Verify WhatsApp reply prompts and template replies never contain next_step guidance
    _seed_demo(client)
    captured_prompts: list[str] = []
    monkeypatch.setattr(whatsapp, "generate_json", lambda *args, **kwargs: None)

    def _capture_text(prompt: str, **kwargs: object) -> None:
        _ = kwargs
        captured_prompts.append(prompt)
        return None

    monkeypatch.setattr(whatsapp, "generate_text", _capture_text)
    wa_resp = client.post("/api/orders/RS-1042/messages", json={"text": "YES"})
    assert wa_resp.status_code == 200
    body = wa_resp.json()
    assert "Continue with the remaining goals" not in body["reply_text"]
    assert captured_prompts
    assert "Continue with the remaining goals" not in captured_prompts[0]
    assert "next_step" not in captured_prompts[0]


def test_voice_prompts_and_dynamic_ndr_tools(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """NDR prompt/tools follow W3 spec, ADDRESS_NOT_FOUND adds update_address, offers stay scoped."""
    _seed_demo(client)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    get_settings.cache_clear()
    monkeypatch.setattr(voice, "_mint_token", lambda: "tok_test")
    repo = get_repo()

    # 1. NDR CUSTOMER_UNAVAILABLE -> no update_address tool
    _trigger_ndr(client, "RS-1077", "CUSTOMER_UNAVAILABLE")
    sess_unavail = client.post(
        "/api/voice/session",
        json={"order_id": "RS-1077", "workflow": "NDR_RECOVERY", "language": "hi"},
    )
    assert sess_unavail.status_code == 200
    cfg_unavail = sess_unavail.json()["config"]
    instr_unavail = cfg_unavail["systemInstruction"]
    tools_unavail = [d["name"] for d in cfg_unavail["tools"][0]["functionDeclarations"]]

    assert "ONE short question" in instr_unavail
    for idx in range(1, 8):
        assert f"\n{idx}. " in instr_unavail
    assert "send_prepaid_offer" not in instr_unavail
    assert "data.next_step" in instr_unavail
    assert "If end_call is refused" in instr_unavail
    assert "Hello, can you hear me?" in instr_unavail
    assert "update_address" not in tools_unavail
    assert len(instr_unavail) <= 2600

    # 2. NDR ADDRESS_NOT_FOUND -> includes update_address tool and address prompt step
    _seed_demo(client)
    _trigger_ndr(client, "RS-1077", "ADDRESS_NOT_FOUND")
    sess_addr = client.post(
        "/api/voice/session",
        json={"order_id": "RS-1077", "workflow": "NDR_RECOVERY", "language": "hi"},
    )
    assert sess_addr.status_code == 200
    cfg_addr = sess_addr.json()["config"]
    instr_addr = cfg_addr["systemInstruction"]
    tools_addr = [d["name"] for d in cfg_addr["tools"][0]["functionDeclarations"]]

    assert "ONE short question" in instr_addr
    for idx in range(1, 9):
        assert f"\n{idx}. " in instr_addr
    assert "update_address with customer_confirmed_readback=true" in instr_addr
    assert "send_prepaid_offer" not in instr_addr
    assert "update_address" in tools_addr
    assert len(instr_addr) <= 2600

    # 3. PRE_DISPATCH -> lists only allowed offers by risk band
    priya = repo.get_order("RS-1042")
    assert priya is not None
    high_prompt = voice.build_system_instruction(priya, DEFAULT_POLICY, "PRE_DISPATCH", "hi")
    assert "ONE short question" in high_prompt
    assert "PREPAID50" in high_prompt
    assert "PREPAID100" in high_prompt
    assert "PARTIAL199" in high_prompt
    assert len(high_prompt) <= 2600

    med_order = priya.model_copy(deep=True)
    med_order.risk = RiskAssessment(
        score=0.45,
        band="MEDIUM",
        ml_score=None,
        rules_score=0.45,
        method="rules_only",
        reasons=[],
        scored_at="2026-11-20T10:00:00Z",
    )
    med_prompt = voice.build_system_instruction(med_order, DEFAULT_POLICY, "PRE_DISPATCH", "en")
    assert "PREPAID50" in med_prompt
    assert "PREPAID100" not in med_prompt
    assert len(med_prompt) <= 2600

    low_order = priya.model_copy(deep=True)
    low_order.risk = RiskAssessment(
        score=0.15,
        band="LOW",
        ml_score=None,
        rules_score=0.15,
        method="rules_only",
        reasons=[],
        scored_at="2026-11-20T10:00:00Z",
    )
    low_prompt = voice.build_system_instruction(low_order, DEFAULT_POLICY, "PRE_DISPATCH", "en")
    assert "No offers" in low_prompt
    assert "PREPAID50" not in low_prompt
    assert "send_prepaid_offer" not in low_prompt

    # Sanity check direct NDRCase without attempts still works without update_address
    plain_ndr = priya.model_copy(deep=True)
    plain_ndr.ndr_case = NdrCase(case_id="NDR-1", order_id=priya.order_id, status="OPEN")
    plain_cfg = voice._live_config(plain_ndr, DEFAULT_POLICY, "NDR_RECOVERY", "en")
    plain_tools = [d["name"] for d in plain_cfg["tools"][0]["functionDeclarations"]]
    assert "update_address" not in plain_tools


def _make_ndr_interaction(order_id: str = "RS-1077") -> Interaction:
    """Create a minimal NDR_RECOVERY voice interaction with a started_at before now_iso()."""
    return Interaction(
        interaction_id="int_ndr_test",
        order_id=order_id,
        channel="VOICE",
        workflow="NDR_RECOVERY",
        language="hi",
        started_at="2020-01-01T00:00:00Z",
        transcript=[{"role": "customer", "text": "Kal shaam ko bhej dena", "ts": "2020-01-01T00:00:05Z"}],
    )


def test_derive_outcome_reattempt_only_returns_reattempt_requested(client: TestClient) -> None:
    """An NDR call with only REATTEMPT_REQUESTED derives REATTEMPT_REQUESTED."""
    _seed_demo(client)
    _trigger_ndr(client, "RS-1077", "CUSTOMER_UNAVAILABLE")
    repo = get_repo()
    interaction = _make_ndr_interaction("RS-1077")
    timeline.append_event(
        repo,
        "RS-1077",
        type="REATTEMPT_REQUESTED",
        title="Reattempt requested",
        channel="VOICE",
        source="system_observed",
        actor="voice-agent",
    )
    assert voice._derive_outcome(repo, interaction) == "REATTEMPT_REQUESTED"


def test_derive_outcome_statement_only_returns_ndr_statement_recorded(client: TestClient) -> None:
    """An NDR call with only NDR_STATEMENT_RECORDED derives NDR_STATEMENT_RECORDED."""
    _seed_demo(client)
    _trigger_ndr(client, "RS-1077", "CUSTOMER_UNAVAILABLE")
    repo = get_repo()
    interaction = _make_ndr_interaction("RS-1077")
    timeline.append_event(
        repo,
        "RS-1077",
        type="NDR_STATEMENT_RECORDED",
        title="NDR statement recorded",
        channel="VOICE",
        source="customer_reported",
        actor="voice-agent",
    )
    assert voice._derive_outcome(repo, interaction) == "NDR_STATEMENT_RECORDED"


def test_derive_outcome_dispute_plus_reattempt_returns_ndr_disputed(client: TestClient) -> None:
    """An NDR call with both DISPUTE_FILED and REATTEMPT_REQUESTED still derives NDR_DISPUTED."""
    _seed_demo(client)
    _trigger_ndr(client, "RS-1077", "CUSTOMER_UNAVAILABLE")
    repo = get_repo()
    interaction = _make_ndr_interaction("RS-1077")
    timeline.append_event(
        repo,
        "RS-1077",
        type="DISPUTE_FILED",
        title="Dispute filed",
        channel="VOICE",
        source="customer_reported",
        actor="voice-agent",
    )
    timeline.append_event(
        repo,
        "RS-1077",
        type="REATTEMPT_REQUESTED",
        title="Reattempt requested",
        channel="VOICE",
        source="system_observed",
        actor="voice-agent",
    )
    assert voice._derive_outcome(repo, interaction) == "NDR_DISPUTED"


def test_ndr_system_instruction_uses_delivery_opening_not_order_confirmation(
    client: TestClient,
) -> None:
    """NDR_RECOVERY system instruction opens about delivery (hi/en) without order confirmation."""
    _seed_demo(client)
    _trigger_ndr(client, "RS-1077", "CUSTOMER_UNAVAILABLE")
    order = get_repo().get_order("RS-1077")
    assert order is not None

    for lang in ("hi", "en"):
        prompt = voice.build_system_instruction(order, DEFAULT_POLICY, "NDR_RECOVERY", lang)
        assert DEFAULT_POLICY.merchant_name in prompt
        assert "AI assistant" in prompt
        assert "delivery" in prompt.lower()
        assert "order ki confirmation" not in prompt.lower()
        assert len(prompt) <= 2600

    pre_prompt = voice.build_system_instruction(order, DEFAULT_POLICY, "PRE_DISPATCH", "hi")
    assert DEFAULT_POLICY.ai_call_disclosure in pre_prompt
