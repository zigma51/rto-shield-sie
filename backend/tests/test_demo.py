# OWNER: A
"""Demo new-order and reset endpoint tests."""
import json
from pathlib import Path

import pytest
from app.repo import get_repo
from app.routers import demo as demo_router
from fastapi.testclient import TestClient


def test_demo_new_order_priya_hero(client: TestClient) -> None:
    """POST /api/demo/new-order PRIYA_HERO creates an order marked is_demo_hero=True."""
    resp = client.post("/api/demo/new-order", json={"template": "PRIYA_HERO"})
    assert resp.status_code == 200
    order_id = resp.json()["order_id"]
    assert order_id.startswith("RS-")

    detail = client.get(f"/api/orders/{order_id}")
    assert detail.status_code == 200
    order = detail.json()["order"]
    assert order["is_demo_hero"] is True
    assert order["customer"]["name"] == "Priya Deshmukh"
    assert order["order_value_inr"] == 1499


def test_demo_new_order_random(client: TestClient) -> None:
    """POST /api/demo/new-order RANDOM creates a non-hero synthetic order."""
    resp = client.post("/api/demo/new-order", json={"template": "RANDOM"})
    assert resp.status_code == 200
    order_id = resp.json()["order_id"]
    order = client.get(f"/api/orders/{order_id}").json()["order"]
    assert order["is_demo_hero"] is False


def test_demo_reset_empties_orders_when_no_seed_file(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """POST /api/demo/reset returns count 0 and clears orders when seed file is absent."""
    monkeypatch.setattr(demo_router, "SEED_ORDERS_PATH", tmp_path / "missing.json")
    client.post("/api/demo/new-order", json={"template": "RANDOM"})
    assert len(client.get("/api/orders").json()["orders"]) == 1

    reset = client.post("/api/demo/reset")
    assert reset.status_code == 200
    assert reset.json()["count"] == 0
    assert client.get("/api/orders").json()["orders"] == []


def test_demo_reset_loads_seed_and_bumps_counter(
    client: TestClient,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """POST /api/demo/reset loads seed_orders.json and advances the id counter past max seeded id."""
    created = client.post("/api/demo/new-order", json={"template": "PRIYA_HERO"}).json()["order_id"]
    detail = client.get(f"/api/orders/{created}").json()
    seeded_order = detail["order"]
    seeded_order["order_id"] = "RS-1077"
    seeded_events = detail["events"]
    for ev in seeded_events:
        ev["order_id"] = "RS-1077"

    seed_file = tmp_path / "seed_orders.json"
    seed_file.write_text(
        json.dumps({"orders": [seeded_order], "events": seeded_events}),
        encoding="utf-8",
    )
    monkeypatch.setattr(demo_router, "SEED_ORDERS_PATH", seed_file)

    reset = client.post("/api/demo/reset")
    assert reset.status_code == 200
    assert reset.json()["count"] == 1
    assert get_repo().next_order_id() == "RS-1078"
