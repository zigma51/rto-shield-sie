# OWNER: A
"""Webhook HMAC verification and idempotency tests."""
import json
from pathlib import Path

from fastapi.testclient import TestClient

from tests.conftest import signed_post

SAMPLE_ORDER_PATH = Path(__file__).resolve().parents[2] / "samples" / "order_priya.json"


def _sample_order(event_id: str = "evt_test_001") -> dict:
    """Load the sample Priya order payload with a custom event_id."""
    data = json.loads(SAMPLE_ORDER_PATH.read_text(encoding="utf-8"))
    data["event_id"] = event_id
    return data


def test_order_webhook_bad_signature(client: TestClient) -> None:
    """Invalid HMAC signature returns HTTP 401."""
    payload = _sample_order("evt_bad_sig")
    resp = signed_post(client, "/webhooks/orders", payload, secret="wrong-secret")
    assert resp.status_code == 401


def test_order_webhook_valid_first_time_and_duplicate(client: TestClient) -> None:
    """Valid signature creates an order (200), and duplicate event_id returns 200 duplicate=True."""
    payload = _sample_order("evt_dup_001")

    first = signed_post(client, "/webhooks/orders", payload)
    assert first.status_code == 200
    first_body = first.json()
    routed_states = {
        "AWAITING_CONFIRMATION",
        "AWAITING_CALL",
        "HELD_FOR_REVIEW",
        "READY_TO_SHIP",
    }
    assert first_body["order_id"].startswith("RS-")
    assert first_body["state"] in routed_states
    assert first_body["duplicate"] is False

    second = signed_post(client, "/webhooks/orders", payload)
    assert second.status_code == 200
    body = second.json()
    assert body["duplicate"] is True
    assert body["order_id"] == first_body["order_id"]
    assert body["state"] in routed_states
    assert body["state"] == first_body["state"]
