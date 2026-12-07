# OWNER: A
"""Smoke and unit tests for FirestoreRepo (requires no GCP credentials)."""
from collections.abc import Iterator

import pytest
from app.models import (
    Address,
    Customer,
    LineItem,
    Order,
    OrderState,
    Payment,
    RiskAssessment,
    RiskBand,
)


def test_firestore_repo_import() -> None:
    """FirestoreRepo module imports cleanly without connecting to GCP."""
    from app.repo.firestore_repo import FirestoreRepo

    assert FirestoreRepo is not None


class _FakeSnapshot:
    """Minimal Firestore document snapshot stub."""

    def __init__(self, data: dict) -> None:
        self._data = data

    def to_dict(self) -> dict:
        return self._data


class _FakeQuery:
    """Fake Firestore query that forbids combining where() with order_by() or limit()."""

    def __init__(
        self,
        docs: list[dict],
        *,
        has_where: bool = False,
        order_field: str | None = None,
        order_desc: bool = False,
        limit_n: int | None = None,
    ) -> None:
        self._docs = docs
        self._has_where = has_where
        self._order_field = order_field
        self._order_desc = order_desc
        self._limit_n = limit_n

    def where(self, *, filter: object) -> "_FakeQuery":
        field_path = getattr(filter, "field_path", None)
        op_string = getattr(filter, "op_string", None)
        value = getattr(filter, "value", None)
        assert op_string == "=="
        filtered = [d for d in self._docs if d.get(field_path) == value]
        return _FakeQuery(filtered, has_where=True)

    def order_by(self, field: str, direction: str | None = None) -> "_FakeQuery":
        if self._has_where:
            raise AssertionError("order_by must not be combined with where (no composite index)")
        return _FakeQuery(
            self._docs,
            has_where=self._has_where,
            order_field=field,
            order_desc=direction == "DESCENDING",
            limit_n=self._limit_n,
        )

    def limit(self, n: int) -> "_FakeQuery":
        if self._has_where:
            raise AssertionError("limit must not be applied on server when state is set")
        return _FakeQuery(
            self._docs,
            has_where=self._has_where,
            order_field=self._order_field,
            order_desc=self._order_desc,
            limit_n=n,
        )

    def stream(self) -> Iterator[_FakeSnapshot]:
        items = list(self._docs)
        if self._order_field is not None:
            items.sort(key=lambda d: d[self._order_field], reverse=self._order_desc)
        if self._limit_n is not None:
            items = items[: self._limit_n]
        return iter(_FakeSnapshot(d) for d in items)


class _FakeFirestoreClient:
    """Minimal fake Firestore client serving in-memory document dicts."""

    def __init__(self, collections: dict[str, list[dict]]) -> None:
        self._collections = collections

    def collection(self, name: str) -> _FakeQuery:
        return _FakeQuery(self._collections.get(name, []))


def _order_dict(
    order_id: str,
    *,
    state: OrderState,
    band: RiskBand,
    created_at: str,
) -> dict:
    order = Order(
        order_id=order_id,
        merchant_id="kesar_co",
        merchant_order_id=f"KC-{order_id}",
        created_at=created_at,
        state=state,
        customer=Customer(customer_id=f"c-{order_id}", name="Test", phone="+919800000001"),
        items=[LineItem(sku="SKU-1", name="Oil", qty=1, price_inr=999)],
        order_value_inr=999,
        payment=Payment(mode="COD", status="PENDING", amount_inr=999),
        address=Address(raw="Flat 1, MG Road, Pune 411001"),
        address_status="VERIFIED",
        risk=RiskAssessment(
            score=0.75 if band == "HIGH" else 0.15,
            band=band,
            ml_score=None,
            rules_score=0.75 if band == "HIGH" else 0.15,
            method="rules",
            reasons=[],
            scored_at=created_at,
        ),
        updated_at=created_at,
    )
    return order.model_dump(mode="json")


def test_firestore_list_orders_state_and_band_without_order_by(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """state + band filters sort newest-first in Python without calling order_by."""
    from app.repo.firestore_repo import FirestoreRepo

    docs = [
        _order_dict("RS-1", state="AWAITING_CALL", band="HIGH", created_at="2026-01-01T10:00:00Z"),
        _order_dict("RS-2", state="AWAITING_CALL", band="LOW", created_at="2026-01-03T10:00:00Z"),
        _order_dict("RS-3", state="AWAITING_CALL", band="HIGH", created_at="2026-01-05T10:00:00Z"),
        _order_dict("RS-4", state="READY_TO_SHIP", band="HIGH", created_at="2026-01-06T10:00:00Z"),
        _order_dict("RS-5", state="AWAITING_CALL", band="HIGH", created_at="2026-01-02T10:00:00Z"),
    ]
    fake_client = _FakeFirestoreClient({"orders": docs})
    monkeypatch.setattr("app.repo.firestore_repo.firestore.Client", lambda project=None: fake_client)

    repo = FirestoreRepo()

    results = repo.list_orders(state="AWAITING_CALL", band="HIGH", limit=10)
    assert [o.order_id for o in results] == ["RS-3", "RS-5", "RS-1"]

    limited = repo.list_orders(state="AWAITING_CALL", band="HIGH", limit=2)
    assert [o.order_id for o in limited] == ["RS-3", "RS-5"]

    unfiltered = repo.list_orders(limit=2)
    assert [o.order_id for o in unfiltered] == ["RS-4", "RS-3"]
