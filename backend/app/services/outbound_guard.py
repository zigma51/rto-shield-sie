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


def check_outbound(text: str, *, commits_money: bool = False, approved: bool = False) -> GuardVerdict:
    reasons: list[str] = []
    if _SECRET_ASK.search(text):
        return GuardVerdict(decision="BLOCK", reasons=["asks customer for a secret (OTP/PIN/CVV/card)"])
    if commits_money and not approved:
        reasons.append("commits money; waits for human approval")
    s = get_settings()
    score = None
    try:
        res = sie.get_client().extract(s.sie_guard_model, sie.item(text=text))
        score = _unsafe_probability(res)
        if score is not None and score >= 0.5:
            return GuardVerdict(decision="BLOCK", reasons=[*reasons, "SIE guard flagged message unsafe"],
                                sie_model=s.sie_guard_model, sie_score=round(score, 3))
    except Exception as exc:
        logger.warning("guard failed: %s", type(exc).__name__)
        return GuardVerdict(decision="HOLD_FOR_APPROVAL", reasons=[*reasons, "guard unavailable; fail closed"])
    if reasons:
        return GuardVerdict(decision="HOLD_FOR_APPROVAL", reasons=reasons, sie_model=s.sie_guard_model,
                            sie_score=None if score is None else round(score, 3))
    return GuardVerdict(decision="ALLOW", sie_model=s.sie_guard_model,
                        sie_score=None if score is None else round(score, 3))


def _unsafe_probability(res: dict) -> float | None:
    """Normalise a guard result. Shape is confirmed against the live API in scripts/sie_probe.py."""
    data = res.get("data") or {}
    for key in ("unsafe_probability", "probability", "score"):
        if key in data:
            return float(data[key])
    verdict = str(data.get("verdict") or data.get("label") or "").lower()
    if verdict:
        return 1.0 if verdict in ("unsafe", "yes", "harmful") else 0.0
    return None
