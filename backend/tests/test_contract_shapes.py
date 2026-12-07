# OWNER: A
"""Contract shape tests for core P0 endpoints."""
from fastapi.testclient import TestClient


def test_default_policy_shape(client: TestClient) -> None:
    """GET /api/policy/kesar-demo returns the default policy with three offers."""
    resp = client.get("/api/policy/kesar-demo")
    assert resp.status_code == 200
    body = resp.json()
    assert body["merchant_id"] == "kesar-demo"
    assert body["merchant_name"] == "Kesar & Co. Ayurveda"
    assert len(body["offers"]) == 3
    assert [o["offer_id"] for o in body["offers"]] == [
        "PREPAID50",
        "PREPAID100",
        "PARTIAL199",
    ]


def test_orders_empty_list(client: TestClient) -> None:
    """GET /api/orders returns an empty orders list initially."""
    resp = client.get("/api/orders")
    assert resp.status_code == 200
    assert resp.json() == {"orders": []}


def test_demo_reset_shape(client: TestClient) -> None:
    """POST /api/demo/reset returns count 32 for seed orders."""
    resp = client.post("/api/demo/reset")
    assert resp.status_code == 200
    assert resp.json() == {"count": 32}
