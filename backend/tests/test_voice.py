# OWNER: B
"""Tests for voice session prompt builder, token minting, transcript append, and end summary."""
import pytest
from app.config import get_settings
from app.models import NdrCase, RiskAssessment, RiskBand
from app.repo import get_repo
from app.services import timeline, voice
from app.services.demo_templates import DEFAULT_POLICY
from fastapi.testclient import TestClient

PRE_DISPATCH_TOOL_NAMES = [
    "confirm_intent",
    "update_address",
    "send_prepaid_offer",
    "keep_cod",
    "record_delivery_availability",
    "request_human_handoff",
    "end_call",
]

NDR_TOOL_NAMES = [
    "record_ndr_statement",
    "request_reattempt",
    "record_delivery_availability",
    "request_human_handoff",
    "end_call",
]


def _set_api_key(monkeypatch: pytest.MonkeyPatch, value: str) -> None:
    """Set GEMINI_API_KEY in env and clear cached settings."""
    monkeypatch.setenv("GEMINI_API_KEY", value)
    get_settings.cache_clear()


def _seed_demo(client: TestClient) -> None:
    """Populate the in-memory repository with seeded demo orders including RS-1042 and RS-1077."""
    resp = client.post("/api/demo/reset")
    assert resp.status_code == 200


@pytest.fixture
def voice_mocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Configure deterministic non-network mocks for token minting and Flash summarization."""
    _set_api_key(monkeypatch, "test-secret-api-key")
    monkeypatch.setattr(voice, "_mint_token", lambda: "tok_test")
    monkeypatch.setattr(
        voice,
        "generate_text",
        lambda *args, **kwargs: "Customer confirmed the order and requested the payment link.",
    )


def test_build_system_instruction_pre_dispatch_low_and_ndr(client: TestClient) -> None:
    """System instruction includes disclosure, first name only, ₹ total, band offers, and rules."""
    _seed_demo(client)
    repo = get_repo()
    priya = repo.get_order("RS-1042")
    assert priya is not None

    hi_prompt = voice.build_system_instruction(priya, DEFAULT_POLICY, "PRE_DISPATCH", "hi")
    assert DEFAULT_POLICY.ai_call_disclosure in hi_prompt
    assert DEFAULT_POLICY.merchant_name in hi_prompt
    assert "Priya" in hi_prompt
    assert "Priya Deshmukh" not in hi_prompt
    assert priya.customer.phone not in hi_prompt
    assert "₹1,499" in hi_prompt
    assert "PREPAID50" in hi_prompt
    assert "PREPAID100" in hi_prompt
    assert "PARTIAL199" in hi_prompt
    assert "payment is received" in hi_prompt.lower()
    assert len(hi_prompt) <= 2600
    assert "#" not in hi_prompt

    low_order = priya.model_copy(deep=True)
    low_order.risk = RiskAssessment(
        score=0.15,
        band="LOW",
        ml_score=None,
        rules_score=0.15,
        method="rules_only",
        reasons=[],
        scored_at="2026-11-20T05:25:50Z",
    )
    low_prompt = voice.build_system_instruction(low_order, DEFAULT_POLICY, "PRE_DISPATCH", "en")
    assert "No offers" in low_prompt
    assert "PREPAID50" not in low_prompt
    assert "PREPAID100" not in low_prompt

    med_order = priya.model_copy(deep=True)
    med_band: RiskBand = "MEDIUM"
    med_order.risk = RiskAssessment(
        score=0.45,
        band=med_band,
        ml_score=None,
        rules_score=0.45,
        method="rules_only",
        reasons=[],
        scored_at="2026-11-20T05:25:50Z",
    )
    med_prompt = voice.build_system_instruction(med_order, DEFAULT_POLICY, "PRE_DISPATCH", "en")
    assert "PREPAID50" in med_prompt
    assert "PREPAID100" not in med_prompt

    rahul = repo.get_order("RS-1077")
    assert rahul is not None
    rahul.state = "NDR"
    rahul.ndr_case = NdrCase(
        case_id="ndr_1077",
        order_id=rahul.order_id,
        status="OPEN",
        attempts=[
            {
                "attempt_no": 1,
                "reason": "CUSTOMER_UNAVAILABLE",
                "courier_event_id": "cev_1",
                "ts": "2026-11-20T11:00:00Z",
            }
        ],
    )
    ndr_prompt = voice.build_system_instruction(rahul, DEFAULT_POLICY, "NDR_RECOVERY", "hi")
    assert "record_ndr_statement" in ndr_prompt
    assert "send_prepaid_offer" not in ndr_prompt
    assert "customer unavailable" in ndr_prompt.lower()
    assert "Rahul" in ndr_prompt
    assert "Rahul Verma" not in ndr_prompt
    assert rahul.customer.phone not in ndr_prompt


def test_create_voice_session_pre_dispatch_and_ndr(
    client: TestClient,
    voice_mocks: None,
) -> None:
    """POST /api/voice/session mints token, writes CALL_STARTED + interaction, and scopes tools."""
    _ = voice_mocks
    _seed_demo(client)
    repo = get_repo()

    resp = client.post(
        "/api/voice/session",
        json={"order_id": "RS-1042", "workflow": "PRE_DISPATCH", "language": "hi"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["token"] == "tok_test"
    assert body["model"] == get_settings().gemini_live_model
    assert "test-secret-api-key" not in resp.text

    decls = body["config"]["tools"][0]["functionDeclarations"]
    assert [d["name"] for d in decls] == PRE_DISPATCH_TOOL_NAMES
    for decl in decls:
        props = decl.get("parameters", {}).get("properties", {})
        assert "order_id" not in props
        assert "order_id" not in decl.get("parameters", {}).get("required", [])

    events = [ev for ev in repo.list_events("RS-1042") if ev.type == "CALL_STARTED"]
    assert len(events) == 1
    assert events[0].channel == "VOICE"
    assert events[0].source == "system_observed"
    assert events[0].simulated is True

    interactions = [i for i in repo.list_interactions("RS-1042") if i.channel == "VOICE"]
    assert len(interactions) == 1
    assert interactions[0].interaction_id == body["interaction_id"]

    ndr_resp = client.post(
        "/api/voice/session",
        json={"order_id": "RS-1077", "workflow": "NDR_RECOVERY", "language": "hi"},
    )
    assert ndr_resp.status_code == 200
    ndr_decls = ndr_resp.json()["config"]["tools"][0]["functionDeclarations"]
    assert [d["name"] for d in ndr_decls] == NDR_TOOL_NAMES


def test_create_voice_session_errors_and_contact_limit(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    voice_mocks: None,
) -> None:
    """Missing order -> 404, missing key -> 503, mint error -> 502, 4th call -> 409 + POLICY_BLOCKED."""
    _ = voice_mocks
    _seed_demo(client)
    repo = get_repo()

    missing = client.post(
        "/api/voice/session",
        json={"order_id": "RS-9999", "workflow": "PRE_DISPATCH", "language": "hi"},
    )
    assert missing.status_code == 404

    for _ in range(3):
        ok = client.post(
            "/api/voice/session",
            json={"order_id": "RS-1042", "workflow": "PRE_DISPATCH", "language": "hi"},
        )
        assert ok.status_code == 200

    blocked = client.post(
        "/api/voice/session",
        json={"order_id": "RS-1042", "workflow": "PRE_DISPATCH", "language": "hi"},
    )
    assert blocked.status_code == 409
    assert blocked.json()["detail"] == "Contact limit reached"

    blocked_events = [ev for ev in repo.list_events("RS-1042") if ev.type == "POLICY_BLOCKED"]
    assert len(blocked_events) == 1
    assert blocked_events[0].actor == "policy-engine"
    assert blocked_events[0].source == "system_observed"
    assert blocked_events[0].channel == "VOICE"
    assert blocked_events[0].detail == {
        "tool": "voice_session",
        "reason": "MAX_CONTACT_ATTEMPTS",
    }

    def _boom() -> str:
        raise RuntimeError("upstream down")

    monkeypatch.setattr(voice, "_mint_token", _boom)
    fail = client.post(
        "/api/voice/session",
        json={"order_id": "RS-1077", "workflow": "NDR_RECOVERY", "language": "hi"},
    )
    assert fail.status_code == 502
    assert fail.json() == {"detail": "Voice service unavailable"}

    _set_api_key(monkeypatch, "")
    no_key = client.post(
        "/api/voice/session",
        json={"order_id": "RS-1077", "workflow": "NDR_RECOVERY", "language": "hi"},
    )
    assert no_key.status_code == 503
    assert no_key.json() == {"detail": "GEMINI_API_KEY not set"}


def test_transcript_append_order_empty_skip_and_404(
    client: TestClient,
    voice_mocks: None,
) -> None:
    """Transcript append stores non-empty items in order, skips empty text, and 404s on unknown id."""
    _ = voice_mocks
    _seed_demo(client)
    repo = get_repo()

    session = client.post(
        "/api/voice/session",
        json={"order_id": "RS-1042", "workflow": "PRE_DISPATCH", "language": "hi"},
    ).json()
    iid = session["interaction_id"]

    resp = client.post(
        f"/api/voice/{iid}/transcript",
        json={
            "items": [
                {"role": "agent", "text": "Namaste Priya", "ts": "2026-11-20T10:00:01Z"},
                {"role": "customer", "text": "   ", "ts": "2026-11-20T10:00:02Z"},
                {"role": "customer", "text": "Haan, confirm hai", "ts": "2026-11-20T10:00:03Z"},
            ]
        },
    )
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "count": 2}

    saved = repo.get_interaction(iid)
    assert saved is not None
    assert [line["text"] for line in saved.transcript] == [
        "Namaste Priya",
        "Haan, confirm hai",
    ]
    assert [line["role"] for line in saved.transcript] == ["agent", "customer"]

    missing = client.post(
        "/api/voice/int_missing/transcript",
        json={"items": [{"role": "agent", "text": "Hi", "ts": "2026-11-20T10:00:00Z"}]},
    )
    assert missing.status_code == 404


def test_end_session_prepaid_idempotent_no_answer_and_fallback(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    voice_mocks: None,
) -> None:
    """End derives outcome from timeline, enforces pending note, is idempotent, and handles fallback."""
    _ = voice_mocks
    _seed_demo(client)
    repo = get_repo()

    # 1. CONFIRMED_PREPAID + idempotency
    s1 = client.post(
        "/api/voice/session",
        json={"order_id": "RS-1042", "workflow": "PRE_DISPATCH", "language": "hi"},
    ).json()
    iid1 = s1["interaction_id"]
    client.post(
        f"/api/voice/{iid1}/transcript",
        json={
            "items": [
                {"role": "customer", "text": "Send the UPI link", "ts": "2026-11-20T10:01:00Z"}
            ]
        },
    )
    timeline.append_event(
        repo,
        "RS-1042",
        type="PAYMENT_LINK_CREATED",
        title="Payment link created for ₹1399",
        channel="PAYMENT",
        source="system_observed",
        actor="policy-engine",
        detail={"link_id": "pay_1", "amount_inr": 1399},
    )

    end1 = client.post(f"/api/voice/{iid1}/end", json={"reason": "agent ended the call"})
    assert end1.status_code == 200
    end1_body = end1.json()
    assert end1_body["outcome"] == "CONFIRMED_PREPAID"
    assert "Payment is pending" in end1_body["summary"]

    ended_events = [ev for ev in repo.list_events("RS-1042") if ev.type == "CALL_ENDED"]
    assert len(ended_events) == 1
    assert ended_events[0].channel == "VOICE"
    assert ended_events[0].source == "system_observed"
    assert ended_events[0].simulated is True

    # Second end call is idempotent and does not append another CALL_ENDED event
    end1_again = client.post(f"/api/voice/{iid1}/end", json={"reason": "merchant hung up"})
    assert end1_again.status_code == 200
    assert end1_again.json() == end1_body
    assert len([ev for ev in repo.list_events("RS-1042") if ev.type == "CALL_ENDED"]) == 1

    # 2. NO_ANSWER + Flash returning None -> fallback summary
    monkeypatch.setattr(voice, "generate_text", lambda *args, **kwargs: None)
    s2 = client.post(
        "/api/voice/session",
        json={"order_id": "RS-1077", "workflow": "NDR_RECOVERY", "language": "hi"},
    ).json()
    iid2 = s2["interaction_id"]
    end2 = client.post(f"/api/voice/{iid2}/end", json={"reason": "timeout"})
    assert end2.status_code == 200
    assert end2.json() == {
        "outcome": "NO_ANSWER",
        "summary": "Call ended (timeout). Outcome: no answer.",
    }

    # 3. Unknown interaction -> 404
    missing = client.post("/api/voice/int_missing/end", json={"reason": "done"})
    assert missing.status_code == 404


def test_voice_test_session_still_requires_api_key(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /api/voice/test-session still returns 503 when GEMINI_API_KEY is unset."""
    _set_api_key(monkeypatch, "")
    resp = client.post("/api/voice/test-session")
    assert resp.status_code == 503
    assert resp.json() == {"detail": "GEMINI_API_KEY not set"}


def test_transcript_caps_at_400_and_paid_claim_scrubbed(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    voice_mocks: None,
) -> None:
    """Transcript retains newest 400 items and CONFIRMED_PREPAID scrubs any 'paid' claim."""
    _ = voice_mocks
    _seed_demo(client)
    repo = get_repo()

    session = client.post(
        "/api/voice/session",
        json={"order_id": "RS-1042", "workflow": "PRE_DISPATCH", "language": "hi"},
    ).json()
    iid = session["interaction_id"]

    batch = [
        {"role": "customer", "text": f"line-{idx}", "ts": f"2026-11-20T10:00:{idx % 60:02d}Z"}
        for idx in range(410)
    ]
    resp = client.post(f"/api/voice/{iid}/transcript", json={"items": batch})
    assert resp.status_code == 200
    assert resp.json() == {"ok": True, "count": 400}

    saved = repo.get_interaction(iid)
    assert saved is not None
    assert saved.transcript[0]["text"] == "line-10"
    assert saved.transcript[-1]["text"] == "line-409"

    timeline.append_event(
        repo,
        "RS-1042",
        type="PAYMENT_LINK_CREATED",
        title="Payment link created for ₹1399",
        channel="PAYMENT",
        source="system_observed",
        actor="policy-engine",
        detail={"link_id": "pay_2", "amount_inr": 1399},
    )
    monkeypatch.setattr(
        voice,
        "generate_text",
        lambda *args, **kwargs: "Customer paid for the order via UPI.",
    )
    ended = client.post(f"/api/voice/{iid}/end", json={"reason": "completed"})
    assert ended.status_code == 200
    body = ended.json()
    assert body["outcome"] == "CONFIRMED_PREPAID"
    assert "paid" not in body["summary"].lower().replace("prepaid", "")
    assert "Payment is pending until the provider confirms." in body["summary"]
