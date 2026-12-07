"""Match messy, mixed-script address text to a catalogue locality using SIE.

Pipeline: SIE extract (pull locality/landmark spans) -> SIE encode (bge-m3, multilingual
dense retrieval over the catalogue) -> SIE score (cross-encoder rerank) -> calibrated
decision: MATCHED / AMBIGUOUS (ask the customer) / NO_MATCH (say so, never pick).
"""
import json
import logging
import math
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from app.config import get_settings
from app.services import sie

logger = logging.getLogger(__name__)
_PATH = Path(__file__).resolve().parents[1] / "data" / "localities.json"

MATCH_CONF = 0.60    # sigmoid(rerank logit) needed to accept
MARGIN = 0.75        # logit gap to runner-up needed to accept without asking
RETRIEVE_K = 6


class Candidate(BaseModel):
    locality: str
    city: str
    pincode: str
    confidence: float


class LocalityMatch(BaseModel):
    status: Literal["MATCHED", "AMBIGUOUS", "NO_MATCH", "UNAVAILABLE"]
    query: str
    confidence: float = 0.0
    best: Candidate | None = None
    alternatives: list[Candidate] = []
    reason: str = ""
    sie_models: list[str] = []


@lru_cache(maxsize=1)
def load_catalogue() -> list[dict]:
    return json.loads(_PATH.read_text(encoding="utf-8"))["localities"]


def _doc(e: dict) -> str:
    return f"{e['locality']}, {e['city']} {e['pincode']} ({', '.join(e['aliases'])})"


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _cos(a, b) -> float:
    num = sum(float(x) * float(y) for x, y in zip(a, b))
    da = math.sqrt(sum(float(x) ** 2 for x in a)) or 1.0
    db = math.sqrt(sum(float(y) ** 2 for y in b)) or 1.0
    return num / (da * db)


def extract_query(raw: str) -> str:
    """Use SIE extract to isolate the locality/landmark words; fall back to the raw text."""
    s = get_settings()
    try:
        res = sie.get_client().extract(
            s.sie_extract_model, sie.item(text=raw),
            labels=["locality", "landmark", "city"],
        )
        spans = [e["text"] for e in res.get("entities", []) if e.get("label") in ("locality", "landmark")]
        if spans:
            return " ".join(spans)
    except Exception as exc:  # extraction is a refinement, not a requirement
        logger.warning("locality.extract_query failed: %s", type(exc).__name__)
    return raw


def match_locality(raw: str, city: str | None = None) -> LocalityMatch:
    if not sie.available():
        return LocalityMatch(status="UNAVAILABLE", query=raw, reason="SIE not configured")
    s = get_settings()
    cat = load_catalogue()
    if city:
        c = city.strip().lower()
        c = {"bangalore": "bengaluru", "delhi": "new delhi", "gurgaon": "gurugram"}.get(c, c)
        scoped = [e for e in cat if e["city"].lower() == c]
        cat = scoped or cat
    query = extract_query(raw)
    try:
        client = sie.get_client()
        q = client.encode(s.sie_embed_model, sie.item(text=query))["dense"]
        docs = client.encode(s.sie_embed_model, [sie.item(text=_doc(e)) for e in cat])
        sims = sorted(((_cos(q, d["dense"]), e) for d, e in zip(docs, cat)), key=lambda t: -t[0])
        top = [e for _, e in sims[:RETRIEVE_K]]
        scored = client.score(s.sie_rerank_model, sie.item(text=query), [sie.item(text=_doc(e)) for e in top])
        cands: list[tuple[Candidate, float]] = []
        for pos, r in enumerate(scored["scores"]):
            e = top[_idx(r, pos, top)]
            cands.append((Candidate(locality=e["locality"], city=e["city"], pincode=e["pincode"],
                                    confidence=round(_sigmoid(float(r["score"])), 3)), float(r["score"])))
        cands.sort(key=lambda t: -t[1])
    except Exception as exc:
        logger.warning("locality.match failed: %s", type(exc).__name__)
        return LocalityMatch(status="UNAVAILABLE", query=query, reason=f"SIE call failed: {type(exc).__name__}")

    models = [s.sie_extract_model, s.sie_embed_model, s.sie_rerank_model]
    best, best_logit = cands[0]
    runner = cands[1][1] if len(cands) > 1 else -99.0
    alts = [c for c, _ in cands[1:3]]
    if best.confidence < MATCH_CONF:
        return LocalityMatch(status="NO_MATCH", query=query, confidence=best.confidence, alternatives=[best, *alts[:1]],
                             reason="No catalogue locality is a confident match; asking instead of guessing.",
                             sie_models=models)
    if best_logit - runner < MARGIN:
        return LocalityMatch(status="AMBIGUOUS", query=query, confidence=best.confidence, best=best,
                             alternatives=alts[:1],
                             reason="Two localities score too close; confirm with the customer.", sie_models=models)
    return LocalityMatch(status="MATCHED", query=query, confidence=best.confidence, best=best, alternatives=alts,
                         reason="Top rerank score clears threshold and margin.", sie_models=models)


def _idx(r: dict, pos: int, top: list[dict]) -> int:
    """Map a score entry back to its candidate: item_id if present, else input position."""
    iid = r.get("item_id")
    if isinstance(iid, str) and iid.isdigit():
        iid = int(iid)
    return iid if isinstance(iid, int) and 0 <= iid < len(top) else pos
