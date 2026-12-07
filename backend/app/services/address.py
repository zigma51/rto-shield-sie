# OWNER: B
"""Indian delivery address parsing, validation, and completeness intelligence."""
import json
import logging
import re
from functools import lru_cache
from pathlib import Path

from pydantic import BaseModel

from app.models import Address
from app.services.gemini_text import generate_json

logger = logging.getLogger(__name__)

_PINCODES_PATH = Path(__file__).resolve().parents[1] / "data" / "pincodes.json"

_CITY_ALIASES: dict[str, str] = {
    "bangalore": "bengaluru",
    "bombay": "mumbai",
    "poona": "pune",
    "gurugram": "gurgaon",
    "new delhi": "delhi",
}

_PINCODE_RE = re.compile(r"\b(\d{6})\b")
_PINCODE_EXACT_RE = re.compile(r"^\d{6}$")
_FLAT_RE = re.compile(
    r"\b(?:flat|house|h\.?\s?no\.?|room|plot|rm|flr|floor)\.?\s*(?:no\.?\s*)?[#:-]?\s*([A-Za-z]?-?\d[\w/-]*)",
    re.IGNORECASE,
)
_LEADING_FLAT_RE = re.compile(r"^\s*([A-Za-z]{1,2}-\d[\w/-]*)\b")
_LANDMARK_PREFIX_RE = re.compile(
    r"\b(?:near|nr|opp|opposite|behind|beside)\.?\s+([^,]+)",
    re.IGNORECASE,
)
_LANDMARK_SUFFIX_RE = re.compile(
    r"([^,]+?)\s+(?:ke\s+paas|ke\s+saamne|ke\s+samne)\b",
    re.IGNORECASE,
)
_BUILDING_RE = re.compile(
    r"\b(?:apartments?|society|residency|heights|towers?|chawl|bhavan|building|nagri|complex|villa)\b",
    re.IGNORECASE,
)
_STREET_RE = re.compile(
    r"\b(?:road|rd|lane|gali|marg|street|st)\b\.?",
    re.IGNORECASE,
)

SYSTEM = (
    "You extract structured fields from Indian delivery addresses written in English, Hindi, "
    "Hinglish or Devanagari. Return null for any field not present in the text. Never guess or "
    "invent values. Copy values from the text; do not translate building or landmark names. "
    "Return city and state in English (Roman script). flat_house = flat/house/room/plot number "
    "only (e.g. '302', 'B-204', 'Room 7'). building = building/society/apartment/chawl name. "
    "street = road/lane/gali name or number. landmark = the place used for direction (after "
    "'near', 'opp', 'behind', 'ke paas', 'ke saamne'), without the word 'near'. "
    "locality = area/sector/nagar/colony. pincode = 6 digits."
)


class ExtractedAddress(BaseModel):
    """Structured-output schema for Gemini address extraction."""

    flat_house: str | None = None
    building: str | None = None
    street: str | None = None
    landmark: str | None = None
    locality: str | None = None
    city: str | None = None
    state: str | None = None
    pincode: str | None = None


@lru_cache(maxsize=1)
def load_pincodes() -> dict:
    """Load pincode metadata from backend/app/data/pincodes.json, or return {} if missing."""
    try:
        if not _PINCODES_PATH.exists():
            return {}
        data = json.loads(_PINCODES_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception as exc:
        logger.warning("address.load_pincodes failed: %s", type(exc).__name__)
        return {}


def normalize_city(city: str | None) -> str:
    """Normalize an Indian city name for comparison using lowercase, strip, and aliases."""
    if not city:
        return ""
    cleaned = city.strip().lower()
    return _CITY_ALIASES.get(cleaned, cleaned)


def _clean_opt(value: str | None) -> str | None:
    """Return stripped non-empty string or None."""
    if value is None:
        return None
    stripped = value.strip()
    return stripped or None


def apply_checks(addr: Address) -> Address:
    """Run deterministic pincode, city-mismatch, missing_fields, and completeness checks."""
    flat_house = _clean_opt(addr.flat_house)
    building = _clean_opt(addr.building)
    street = _clean_opt(addr.street)
    landmark = _clean_opt(addr.landmark)
    locality = _clean_opt(addr.locality)
    city = _clean_opt(addr.city)
    state = _clean_opt(addr.state)
    pincode = _clean_opt(addr.pincode)

    issues: list[str] = []
    pincode_valid = bool(pincode and _PINCODE_EXACT_RE.match(pincode))
    if pincode and not pincode_valid:
        issues.append("PINCODE_INVALID")

    if pincode_valid and pincode is not None:
        pincodes = load_pincodes()
        entry = pincodes.get(pincode)
        if isinstance(entry, dict):
            if not state and entry.get("state"):
                state = str(entry["state"]).strip() or None
            entry_city = entry.get("city")
            if city and entry_city and normalize_city(city) != normalize_city(str(entry_city)):
                issues.append("PINCODE_CITY_MISMATCH")

    missing_fields: list[str] = []
    if not flat_house:
        missing_fields.append("flat_house")
    if not building and not street:
        missing_fields.append("building")
    if not landmark:
        missing_fields.append("landmark")
    if not pincode_valid:
        missing_fields.append("pincode")

    completeness_score = round((4 - len(missing_fields)) / 4, 2)

    return Address(
        raw=addr.raw,
        flat_house=flat_house,
        building=building,
        street=street,
        landmark=landmark,
        locality=locality,
        city=city,
        state=state,
        pincode=pincode,
        missing_fields=missing_fields,
        issues=issues,
        completeness_score=completeness_score,
        lat=addr.lat,
        lng=addr.lng,
    )


def _extract_city_from_text(text: str, pincodes: dict) -> str | None:
    """Find the longest known city name in text on word boundaries, case-insensitively."""
    known_cities: set[str] = set(_CITY_ALIASES.keys()) | set(_CITY_ALIASES.values())
    for entry in pincodes.values():
        if isinstance(entry, dict) and entry.get("city"):
            cleaned = str(entry["city"]).strip()
            if cleaned:
                known_cities.add(cleaned)

    for candidate in sorted(known_cities, key=len, reverse=True):
        match = re.search(rf"\b{re.escape(candidate)}\b", text, re.IGNORECASE)
        if match:
            return match.group(0)
    return None


def regex_extract(raw: str, city: str | None = None, pincode: str | None = None) -> Address:
    """Deterministic regex fallback for extracting Indian delivery address fields."""
    text = raw or ""
    segments = [seg.strip() for seg in text.split(",") if seg.strip()]

    pin_match = _PINCODE_RE.search(text)
    extracted_pincode = pin_match.group(1) if pin_match else _clean_opt(pincode)

    extracted_landmark: str | None = None
    lm_match = _LANDMARK_PREFIX_RE.search(text)
    if lm_match:
        candidate = lm_match.group(1).strip()
        candidate = re.sub(r"\s*-?\s*\b\d{6}\b.*$", "", candidate).strip()
        extracted_landmark = _clean_opt(candidate)
    else:
        lm_suffix = _LANDMARK_SUFFIX_RE.search(text)
        if lm_suffix:
            extracted_landmark = _clean_opt(lm_suffix.group(1))

    extracted_flat: str | None = None
    flat_match = _FLAT_RE.search(text)
    if flat_match:
        extracted_flat = _clean_opt(flat_match.group(1))
    else:
        lead_match = _LEADING_FLAT_RE.match(text)
        if lead_match:
            extracted_flat = _clean_opt(lead_match.group(1))

    extracted_building: str | None = None
    extracted_street: str | None = None
    for seg in segments:
        if extracted_building is None and _BUILDING_RE.search(seg):
            extracted_building = seg
        if extracted_street is None and _STREET_RE.search(seg):
            extracted_street = seg

    pincodes = load_pincodes()
    resolved_city = _clean_opt(city)
    if not resolved_city:
        resolved_city = _extract_city_from_text(text, pincodes)
    if not resolved_city and extracted_pincode:
        entry = pincodes.get(extracted_pincode)
        if isinstance(entry, dict) and entry.get("city"):
            resolved_city = _clean_opt(str(entry["city"]))

    return Address(
        raw=raw,
        flat_house=extracted_flat,
        building=extracted_building,
        street=extracted_street,
        landmark=extracted_landmark,
        locality=None,
        city=resolved_city,
        state=None,
        pincode=extracted_pincode,
    )


def analyze(raw: str, city: str | None, pincode: str | None) -> Address:
    """Parse a raw address string into structured fields and completeness score."""
    extracted_addr: Address | None = None
    try:
        prompt = f"Address: {raw}\nHint city: {city or ''}\nHint pincode: {pincode or ''}"
        extracted = generate_json(prompt, ExtractedAddress, system=SYSTEM)
        if isinstance(extracted, ExtractedAddress):
            extracted_addr = Address(
                raw=raw,
                flat_house=extracted.flat_house,
                building=extracted.building,
                street=extracted.street,
                landmark=extracted.landmark,
                locality=extracted.locality,
                city=extracted.city,
                state=extracted.state,
                pincode=extracted.pincode,
            )
    except Exception as exc:
        logger.warning("address.analyze failed: %s", type(exc).__name__)
        extracted_addr = None

    if extracted_addr is None:
        extracted_addr = regex_extract(raw, city, pincode)

    if not _clean_opt(extracted_addr.city) and _clean_opt(city):
        extracted_addr.city = _clean_opt(city)
    if not _clean_opt(extracted_addr.pincode) and _clean_opt(pincode):
        extracted_addr.pincode = _clean_opt(pincode)

    result = apply_checks(extracted_addr)
    return _apply_sie_locality(result, raw, city)


def _apply_sie_locality(addr: Address, raw: str, city: str | None) -> Address:
    """Use SIE locality matching to fill a missing pincode/locality, or flag uncertainty."""
    from app.services import locality, sie

    if not sie.available():
        return addr
    m = locality.match_locality(raw, city or addr.city)
    if m.status == "MATCHED" and m.best:
        if not addr.pincode:
            addr.pincode = m.best.pincode
        if not addr.locality:
            addr.locality = m.best.locality
        if not addr.city:
            addr.city = m.best.city
        return apply_checks(addr)
    if m.status in ("AMBIGUOUS", "NO_MATCH") and "LOCALITY_UNCONFIRMED" not in addr.issues:
        addr.issues = [*addr.issues, "LOCALITY_UNCONFIRMED"]
    return addr


def recompute(address: Address) -> Address:
    """Recompute missing fields, issues, and completeness score for an Address."""
    return apply_checks(address)
