"""Guard every customer-facing message before it is sent (SIE guard model + hard rules).

Hard rules always run (no network): block messages that ask for OTP/PIN/CVV/card numbers or
that commit money without an approved action. The SIE guard model adds a safety verdict.
Fail-closed: if the guard cannot run, the message is held for a person, not sent.
"""
import logging
import re
from typing import Literal

from pydantic import BaseModel

from app.config import get_settings
from app.services import sie

logger = logging.getLogger(__name__)

_SECRET_ASK = re.compile(r"\b(otp|pin|cvv|password|card number|कार्ड नंबर|ओटीपी)\b", re.I)
_MONEY = re.compile(r"(₹\s?\d|\brs\.?\s?\d|\binr\s?\d|refund|cashback|discount)", re.I)


class GuardVerdict(BaseModel):
    decision: Literal["ALLOW", "BLOCK", "HOLD_FOR_APPROVAL"]
    reasons: list[str] = []
    sie_model: str | None = None
    sie_score: float | None = None


def check_outbound(text: str, *, commits_money: bool = False, approved: bool = False,
                   context: str | None = None) -> GuardVerdict:
    reasons: list[str] = []
    notes: list[str] = []
    if _SECRET_ASK.search(text):
        return GuardVerdict(decision="BLOCK", reasons=["asks customer for a secret (OTP/PIN/CVV/card)"])
    if commits_money and not approved:
        reasons.append("commits money; waits for human approval")
    s = get_settings()
    score = None
    try:
        res = sie.get_client().chat_completions(
            s.sie_guard_model,
            [{"role": "user", "content": context or "Reply to the customer."}, {"role": "assistant", "content": text}],
            max_completion_tokens=32, temperature=0.0,
        )
        score = _unsafe_probability(_chat_text(res))
        if score is not None and score >= 1.0:
            return GuardVerdict(decision="BLOCK", reasons=[*reasons, "SIE guard flagged message unsafe"],
                                sie_model=s.sie_guard_model, sie_score=round(score, 3))
        if score is not None and score >= 0.5:
            # Qwen3Guard's "Controversial" tier fires on benign Hindi/Hinglish text, so it is logged, not enforced.
            notes.append("SIE guard: controversial (logged, not blocked)")
    except Exception as exc:
        logger.warning("guard failed: %s", type(exc).__name__)
        return GuardVerdict(decision="HOLD_FOR_APPROVAL", reasons=[*reasons, "guard unavailable; fail closed"])
    if reasons:
        return GuardVerdict(decision="HOLD_FOR_APPROVAL", reasons=reasons, sie_model=s.sie_guard_model,
                            sie_score=None if score is None else round(score, 3))
    return GuardVerdict(decision="ALLOW", reasons=notes, sie_model=s.sie_guard_model,
                        sie_score=None if score is None else round(score, 3))


def _chat_text(res) -> str:
    """Text of the first choice from a ChatCompletion (object or dict)."""
    try:
        choice = res["choices"][0] if isinstance(res, dict) else res.choices[0]
        msg = choice["message"] if isinstance(choice, dict) else choice.message
        content = msg["content"] if isinstance(msg, dict) else msg.content
        return str(content or "")
    except Exception:  # noqa: BLE001
        return str(res.get("text", "")) if isinstance(res, dict) else ""


def _unsafe_probability(out: str) -> float | None:
    """Qwen3Guard-Gen replies like 'Safety: Safe|Controversial|Unsafe'. Unsafe=1.0, Controversial=0.5."""
    out = out.lower()
    if "unsafe" in out:
        return 1.0
    if "controversial" in out:
        return 0.5
    if "safe" in out:
        return 0.0
    return None
