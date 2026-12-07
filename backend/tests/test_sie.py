"""SIE capability tests using a fake client (no network). Live checks: scripts/sie_probe.py."""
import numpy as np
import pytest

from app.services import locality, outbound_guard, sie


class FakeSIE:
    """Deterministic stand-in: similarity = shared lowercase tokens."""

    def _vec(self, text):
        toks = set(text.lower().replace(",", " ").replace("(", " ").replace(")", " ").split())
        return toks

    def extract(self, model, it, labels=None, **kw):
        t = it["text"]
        if labels:
            ents = [{"label": "locality", "text": w} for w in ("kothrud", "baner", "powai") if w in t.lower()]
            return {"entities": ents}
        raise AssertionError("guard must use generate()")

    def chat_completions(self, model, messages, **kw):
        t = messages[-1]["content"].lower()
        out = ("Safety: Unsafe\nCategories: Insult" if "idiot" in t else
               "Safety: Controversial\nCategories: Unethical" if "iffy" in t else "Safety: Safe")
        return {"choices": [{"message": {"role": "assistant", "content": out}}]}

    def encode(self, model, items):
        def one(i):
            return {"dense": np.array([1.0 if k in i["text"].lower() else 0.0 for k in ("kothrud", "baner", "powai")] + [0.1])}
        return one(items) if isinstance(items, dict) else [one(i) for i in items]

    def score(self, model, query, items):
        q = self._vec(query["text"])
        out = [{"item_id": f"item-{n}", "score": 0.99 if q & self._vec(i["text"]) else 0.001} for n, i in enumerate(items)]
        for r, s in enumerate(sorted(out, key=lambda x: -x["score"])):
            s["rank"] = r
        return {"scores": out}


@pytest.fixture(autouse=True)
def fake():
    sie.set_client_for_tests(FakeSIE())
    yield
    sie.set_client_for_tests(None)


def test_matches_messy_hinglish_locality():
    m = locality.match_locality("flat 302 kothrud depot ke paas, pune")
    assert m.status == "MATCHED" and m.best.pincode == "411038"


def test_abstains_when_no_catalogue_entry():
    m = locality.match_locality("plot 9 near the old banyan tree", "Pune")
    assert m.status == "NO_MATCH" and m.best is None


def test_guard_blocks_secret_requests_without_network():
    v = outbound_guard.check_outbound("Please share your OTP to confirm")
    assert v.decision == "BLOCK"


def test_guard_holds_unapproved_money_and_allows_when_approved():
    assert outbound_guard.check_outbound("Refund of ₹499 issued", commits_money=True).decision == "HOLD_FOR_APPROVAL"
    assert outbound_guard.check_outbound("Refund of ₹499 issued", commits_money=True, approved=True).decision == "ALLOW"


def test_guard_blocks_unsafe_model_verdict():
    assert outbound_guard.check_outbound("you idiot").decision == "BLOCK"


def test_desk_holds_high_value_cod_to_risky_pincode_and_asks_when_unclear(monkeypatch):
    from app.services import desk
    monkeypatch.setattr(locality, "match_locality", lambda t, c=None: locality.LocalityMatch(
        status="MATCHED", query=t, confidence=0.99, sie_models=["a", "b", "c"],
        best=locality.Candidate(locality="Rohini", city="New Delhi", pincode="110085", confidence=0.99)))
    r = desk.process_inbound("text", text="mera ghar rohini mein hai", order_value_inr=4800)
    assert r.decision == "HOLD_COD_OFFER_PREPAID" and r.requires_human_approval and r.language == "hinglish"
    monkeypatch.setattr(locality, "match_locality", lambda t, c=None: locality.LocalityMatch(
        status="NO_MATCH", query=t, sie_models=["a", "b", "c"]))
    r = desk.process_inbound("text", text="near banyan tree", order_value_inr=500)
    assert r.decision == "ASK_CUSTOMER" and r.language == "en"


def test_audio_format_detected_from_bytes_not_filename():
    from app.services import transcribe
    assert transcribe.detect_format(b"RIFF....WAVE", "note.ogg") == "wav"
    assert transcribe.detect_format(b"OggS....", "") == "ogg"


def test_guard_logs_controversial_but_blocks_unsafe():
    v = outbound_guard.check_outbound("this is iffy")
    assert v.decision == "ALLOW" and v.sie_score == 0.5 and v.reasons
    assert outbound_guard.check_outbound("you idiot").decision == "BLOCK"
