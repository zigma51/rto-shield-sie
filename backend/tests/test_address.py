# OWNER: B
"""Unit and endpoint tests for address parsing, deterministic checks, and fallback."""
import json
from pathlib import Path

from app.config import get_settings
from app.main import app
from app.models import Address
from app.services import address
from fastapi.testclient import TestClient

EVAL_PATH = Path(__file__).resolve().parent / "address_eval.json"


def _load_eval_cases() -> list[dict]:
    """Load the 15-case address evaluation dataset."""
    return json.loads(EVAL_PATH.read_text(encoding="utf-8"))


def test_regex_fallback_cases_1_2_3_12_13(monkeypatch) -> None:
    """When generate_json returns None, regex fallback handles cases 1, 2, 3, 12, 13."""
    monkeypatch.setattr(address, "generate_json", lambda *args, **kwargs: None)
    cases = _load_eval_cases()

    for case_num in (1, 2, 3, 12, 13):
        case = cases[case_num - 1]
        expected = case["expected"]
        result = address.analyze(case["raw"], None, None)

        assert result.raw == case["raw"]
        assert result.pincode == expected["pincode"]
        assert set(result.missing_fields) == set(expected["missing_fields"])

        if expected["flat_house"] is None:
            assert result.flat_house is None
        else:
            assert result.flat_house is not None
            assert expected["flat_house"].lower() in result.flat_house.lower()

        if expected["landmark"] is None:
            assert result.landmark is None
        else:
            assert result.landmark is not None
            assert expected["landmark"].lower() in result.landmark.lower()


def test_apply_checks_city_mismatch_invalid_pincode_and_recompute(monkeypatch) -> None:
    """Deterministic checks flag PINCODE_CITY_MISMATCH, PINCODE_INVALID, and recompute updates score."""
    fake_pincodes = {"411001": {"city": "Pune", "state": "Maharashtra", "rto_tier": 0}}
    monkeypatch.setattr(address, "load_pincodes", lambda: fake_pincodes)

    monkeypatch.setattr(
        address,
        "generate_json",
        lambda *args, **kwargs: address.ExtractedAddress(
            flat_house="12",
            building="Lotus Heights",
            locality="Andheri East",
            city="Mumbai",
            pincode="411001",
        ),
    )
    mismatch = address.analyze(
        "Flat 12, Lotus Heights, Andheri East, Mumbai 411001",
        None,
        None,
    )
    assert "PINCODE_CITY_MISMATCH" in mismatch.issues
    assert mismatch.state == "Maharashtra"
    assert mismatch.missing_fields == ["landmark"]
    assert mismatch.completeness_score == 0.75

    monkeypatch.setattr(
        address,
        "generate_json",
        lambda *args, **kwargs: address.ExtractedAddress(
            landmark="Ganesh temple",
            city="Pune",
            pincode="12345",
        ),
    )
    invalid = address.analyze("Near Ganesh temple, Pune 12345", None, None)
    assert "PINCODE_INVALID" in invalid.issues
    assert invalid.missing_fields == ["flat_house", "building", "pincode"]
    assert invalid.completeness_score == 0.25

    updated = invalid.model_copy(
        update={
            "flat_house": "302",
            "building": "Shanti Apartments",
            "pincode": "411001",
        }
    )
    recomputed = address.recompute(updated)
    assert "flat_house" not in recomputed.missing_fields
    assert "building" not in recomputed.missing_fields
    assert "pincode" not in recomputed.missing_fields
    assert recomputed.missing_fields == []
    assert recomputed.issues == []
    assert recomputed.completeness_score == 1.0
    assert recomputed.completeness_score > invalid.completeness_score


def test_address_analyze_endpoint_fallback(monkeypatch) -> None:
    """POST /api/address/analyze with GEMINI_API_KEY unset returns 200 and valid Address."""
    monkeypatch.setenv("GEMINI_API_KEY", "")
    get_settings.cache_clear()
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/address/analyze",
                json={
                    "raw": "Near Ganesh temple, Kothrud, Pune 411038",
                    "city": "Pune",
                    "pincode": "411038",
                },
            )
        assert resp.status_code == 200
        parsed = Address.model_validate(resp.json())
        assert parsed.raw == "Near Ganesh temple, Kothrud, Pune 411038"
        assert parsed.city == "Pune"
        assert parsed.pincode == "411038"
        assert parsed.landmark == "Ganesh temple"
        assert parsed.missing_fields == ["flat_house", "building"]
        assert parsed.completeness_score == 0.5
    finally:
        get_settings.cache_clear()


def test_regex_fallback_case_11_detects_pincode_city_mismatch(monkeypatch) -> None:
    """Regex fallback extracts city from raw text before pincode lookup so mismatch is caught."""
    monkeypatch.setattr(address, "generate_json", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        address,
        "load_pincodes",
        lambda: {"411001": {"city": "Pune", "state": "Maharashtra", "rto_tier": 0}},
    )
    case_11 = _load_eval_cases()[10]
    result = address.analyze(case_11["raw"], None, None)
    assert result.city == "Mumbai"
    assert "PINCODE_CITY_MISMATCH" in result.issues
