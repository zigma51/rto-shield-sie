# OWNER: A
"""Unit tests for COD risk scoring (rules + BigQuery ML fallback)."""
import pytest
from app.config import Settings
from app.models import Address, Customer, LineItem, Order, Payment
from app.services import address as address_svc
from app.services import risk
from app.services.demo_templates import DEFAULT_POLICY


def _make_order(
    *,
    payment_mode: str = "COD",
    order_value_inr: int = 1499,
    prior_orders: int = 0,
    prior_rto: int = 0,
    missing_fields: list[str] | None = None,
    issues: list[str] | None = None,
    pincode: str | None = "411038",
    city: str | None = "Pune",
    created_at: str = "2026-11-20T06:00:00Z",  # 11:30 IST (daytime)
    completeness_score: float = 1.0,
) -> Order:
    """Build a synthetic Order fixture for risk unit tests."""
    return Order(
        order_id="RS-1001",
        merchant_id="kesar-demo",
        merchant_order_id="KC-1001",
        created_at=created_at,
        state="RECEIVED",
        customer=Customer(
            customer_id="cus_test0001",
            name="Test Customer",
            phone="+919800000099",
            preferred_language="hi",
            prior_orders=prior_orders,
            prior_rto=prior_rto,
        ),
        items=[
            LineItem(
                sku="KUM-OIL-30",
                name="Kumkumadi Face Oil 30ml",
                qty=1,
                price_inr=order_value_inr,
            )
        ],
        order_value_inr=order_value_inr,
        payment=Payment(
            mode=payment_mode,  # type: ignore[arg-type]
            status="PAID" if payment_mode == "PREPAID" else "PENDING",
            amount_inr=order_value_inr,
        ),
        address=Address(
            raw="Sample address",
            city=city,
            pincode=pincode,
            missing_fields=list(missing_fields or []),
            issues=list(issues or []),
            completeness_score=completeness_score,
        ),
        address_status="NEEDS_REVIEW" if (missing_fields or issues) else "VERIFIED",
        intent_status="UNKNOWN",
        updated_at=created_at,
    )


def test_priya_like_scores_high(monkeypatch: pytest.MonkeyPatch) -> None:
    """Priya-like COD first order with missing flat & landmark and tier-1 pin scores HIGH."""
    monkeypatch.setattr(
        address_svc,
        "load_pincodes",
        lambda: {"411038": {"city": "Pune", "state": "Maharashtra", "rto_tier": 1}},
        raising=False,
    )
    order = _make_order(
        payment_mode="COD",
        order_value_inr=1499,
        prior_orders=0,
        prior_rto=0,
        missing_fields=["flat_house", "landmark"],
        pincode="411038",
        completeness_score=0.5,
    )

    rules_score, reasons = risk.compute_rules(order)
    assessment = risk.score(order, DEFAULT_POLICY)

    assert rules_score == 0.70
    assert rules_score >= 0.60
    assert assessment.score == 0.70
    assert assessment.band == "HIGH"
    assert assessment.rules_score == 0.70
    assert assessment.ml_score is None
    assert assessment.method == "rules_only"
    assert assessment.model_version is None
    assert reasons[0].code in {"ADDRESS_MISSING_FLAT", "FIRST_ORDER"}
    assert reasons[0].code == "ADDRESS_MISSING_FLAT"
    assert reasons[0].weight == 0.20


def test_rahul_like_scores_medium(monkeypatch: pytest.MonkeyPatch) -> None:
    """Rahul-like COD first order with complete address and tier-1 pincode scores 0.45 MEDIUM."""
    monkeypatch.setattr(
        address_svc,
        "load_pincodes",
        lambda: {"452001": {"city": "Indore", "state": "Madhya Pradesh", "rto_tier": 1}},
        raising=False,
    )
    order = _make_order(
        payment_mode="COD",
        order_value_inr=899,
        prior_orders=0,
        prior_rto=0,
        missing_fields=[],
        pincode="452001",
        city="Indore",
        completeness_score=1.0,
    )

    assessment = risk.score(order, DEFAULT_POLICY)

    assert assessment.rules_score == 0.45
    assert assessment.score == 0.45
    assert assessment.band == "MEDIUM"
    assert [r.code for r in assessment.reasons] == ["FIRST_ORDER", "HIGH_RTO_AREA"]


def test_loyal_prepaid_clamped_low(monkeypatch: pytest.MonkeyPatch) -> None:
    """Loyal prepaid customer clamps to 0.0 and LOW band, skipping COD-only factors."""
    monkeypatch.setattr(
        address_svc,
        "load_pincodes",
        lambda: {"800001": {"city": "Patna", "state": "Bihar", "rto_tier": 2}},
        raising=False,
    )
    order = _make_order(
        payment_mode="PREPAID",
        order_value_inr=3500,
        prior_orders=8,
        prior_rto=0,
        missing_fields=["flat_house", "landmark"],
        issues=["PINCODE_CITY_MISMATCH"],
        pincode="800001",
        created_at="2026-11-19T20:00:00Z",  # 01:30 IST (late night)
    )

    assessment = risk.score(order, DEFAULT_POLICY)

    assert assessment.rules_score == 0.0
    assert assessment.score == 0.0
    assert assessment.band == "LOW"
    assert [r.code for r in assessment.reasons] == ["LOYAL_CUSTOMER"]
    assert assessment.reasons[0].weight == -0.15


def test_prepaid_allows_prior_rto_only_and_skips_first_order() -> None:
    """PREPAID orders only evaluate PRIOR_RTO and LOYAL_CUSTOMER."""
    first_prepaid = _make_order(payment_mode="PREPAID", prior_orders=0, prior_rto=0)
    score_first, reasons_first = risk.compute_rules(first_prepaid)
    assert score_first == 0.02
    assert reasons_first == []

    rto_prepaid = _make_order(payment_mode="PREPAID", prior_orders=2, prior_rto=2)
    score_rto, reasons_rto = risk.compute_rules(rto_prepaid)
    assert score_rto == 0.42
    assert [r.code for r in reasons_rto] == ["PRIOR_RTO"]
    assert reasons_rto[0].weight == 0.40


def test_rules_weights_cap_and_top_five(monkeypatch: pytest.MonkeyPatch) -> None:
    """All risk rules fire with exact weights, prior_rto caps at +0.40, max 5 reasons."""
    monkeypatch.setattr(
        address_svc,
        "load_pincodes",
        lambda: {"800001": {"city": "Patna", "state": "Bihar", "rto_tier": 2}},
        raising=False,
    )
    order = _make_order(
        payment_mode="COD",
        order_value_inr=3000,
        prior_orders=3,
        prior_rto=3,  # capped at +0.40
        missing_fields=["flat_house", "landmark"],
        issues=["PINCODE_CITY_MISMATCH", "PINCODE_INVALID"],
        pincode="800001",
        created_at="2026-11-19T21:00:00Z",  # 02:30 IST -> LATE_NIGHT
    )

    rules_score, reasons = risk.compute_rules(order)

    assert rules_score == 1.0
    assert len(reasons) == 5
    weights = [abs(r.weight) for r in reasons]
    assert weights == sorted(weights, reverse=True)
    assert reasons[0].code == "PRIOR_RTO"
    assert reasons[0].weight == 0.40


def test_invalid_created_at_skips_late_night() -> None:
    """Unparseable created_at does not crash and simply skips LATE_NIGHT."""
    order = _make_order(
        payment_mode="COD",
        prior_orders=1,
        prior_rto=0,
        created_at="not-a-timestamp",
    )
    rules_score, reasons = risk.compute_rules(order)
    assert rules_score == 0.25
    assert reasons == []


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0.34, "LOW"),
        (0.35, "MEDIUM"),
        (0.60, "HIGH"),
        (0.85, "VERY_HIGH"),
    ],
)
def test_band_for_boundaries(value: float, expected: str) -> None:
    """band_for maps exact boundary values to LOW/MEDIUM/HIGH/VERY_HIGH."""
    assert risk.band_for(value, DEFAULT_POLICY.thresholds) == expected


def test_ml_score_disabled_when_use_bqml_false(monkeypatch: pytest.MonkeyPatch) -> None:
    """ml_score returns None immediately when use_bqml is False."""
    monkeypatch.setattr(
        risk,
        "get_settings",
        lambda: Settings(use_bqml=False, gcp_project="demo-proj"),
    )
    order = _make_order()
    assert risk.ml_score(order) is None


def test_ml_score_returns_none_when_bigquery_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    """ml_score catches BigQuery errors, logs warning, and returns None without raising."""
    monkeypatch.setattr(
        risk,
        "get_settings",
        lambda: Settings(use_bqml=True, gcp_project="demo-proj", bq_dataset="rto_shield"),
    )

    def _boom(*args, **kwargs):
        _ = (args, kwargs)
        raise RuntimeError("BQ unavailable")

    monkeypatch.setattr(risk.bigquery, "Client", _boom)
    order = _make_order()
    assert risk.ml_score(order) is None


def test_score_blends_ml_and_rules_when_bqml_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    """score blends 0.7*ml + 0.3*rules with method bqml+rules when BigQuery returns label 1."""
    monkeypatch.setattr(
        risk,
        "get_settings",
        lambda: Settings(use_bqml=True, gcp_project="demo-proj", bq_dataset="rto_shield"),
    )
    monkeypatch.setattr(
        address_svc,
        "load_pincodes",
        lambda: {"452001": {"city": "Indore", "state": "Madhya Pradesh", "rto_tier": 1}},
        raising=False,
    )

    class _FakeJob:
        def result(self, timeout: float | None = None):
            assert timeout == 3.0
            return [
                {"predicted_label_rto_probs": [{"label": 0, "prob": 0.2}, {"label": 1, "prob": 0.8}]}
            ]

    class _FakeClient:
        def __init__(self, project: str | None = None) -> None:
            assert project == "demo-proj"

        def query(self, query: str, job_config=None, timeout: float | None = None):
            assert "demo-proj.rto_shield.cod_risk_model" in query
            assert timeout == 3.0
            assert len(job_config.query_parameters) == 13
            return _FakeJob()

    monkeypatch.setattr(risk.bigquery, "Client", _FakeClient)
    order = _make_order(
        payment_mode="COD",
        order_value_inr=899,
        prior_orders=0,
        prior_rto=0,
        pincode="452001",
    )

    assessment = risk.score(order, DEFAULT_POLICY)

    assert assessment.ml_score == 0.8
    assert assessment.rules_score == 0.45
    assert assessment.score == round(0.7 * 0.8 + 0.3 * 0.45, 2)  # 0.70
    assert assessment.band == "HIGH"
    assert assessment.method == "bqml+rules"
    assert assessment.model_version == "cod_risk_model"


def test_ml_score_reads_predicted_label_rto_probs(monkeypatch: pytest.MonkeyPatch) -> None:
    """ml_score extracts label 1 probability from predicted_label_rto_probs."""
    monkeypatch.setattr(
        risk,
        "get_settings",
        lambda: Settings(use_bqml=True, gcp_project="demo-proj", bq_dataset="rto_shield"),
    )

    class _FakeJob:
        def result(self, timeout: float | None = None):
            _ = timeout
            return [
                {"predicted_label_rto_probs": [{"label": 0, "prob": 0.3}, {"label": 1, "prob": 0.7}]}
            ]

    class _FakeClient:
        def __init__(self, project: str | None = None) -> None:
            _ = project

        def query(self, query: str, job_config=None, timeout: float | None = None):
            _ = (job_config, timeout)
            assert "SELECT predicted_label_rto_probs FROM ML.PREDICT(" in query
            return _FakeJob()

    monkeypatch.setattr(risk.bigquery, "Client", _FakeClient)
    order = _make_order()
    assert risk.ml_score(order) == 0.7
