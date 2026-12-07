# OWNER: A
"""Merchant action endpoint tests."""
from app.repo import get_repo
from fastapi.testclient import TestClient


def _create_order(client: TestClient) -> str:
    """Create a demo order and return its order_id."""
    resp = client.post("/api/demo/new-order", json={"template": "PRIYA_HERO"})
    assert resp.status_code == 200
    return resp.json()["order_id"]


def test_dispatch_and_conflict(client: TestClient) -> None:
    """DISPATCH transitions READY_TO_SHIP -> SHIPPED with AWB; repeating returns 409."""
    order_id = _create_order(client)
    repo = get_repo()
    order = repo.get_order(order_id)
    assert order is not None
    order.state = "READY_TO_SHIP"
    repo.save_order(order)

    resp = client.post(f"/api/orders/{order_id}/actions", json={"action": "DISPATCH"})
    assert resp.status_code == 200
    updated = resp.json()["order"]
    assert updated["state"] == "SHIPPED"
    assert updated["courier_awb"].startswith("AWB")
    assert len(updated["courier_awb"]) == 13
    assert updated["courier_awb"][3:].isdigit()

    events = client.get(f"/api/orders/{order_id}").json()["events"]
    shipped_events = [ev for ev in events if ev["type"] == "SHIPPED"]
    assert len(shipped_events) == 1
    assert shipped_events[0]["channel"] == "COURIER"
    assert shipped_events[0]["source"] == "courier_reported"
    assert shipped_events[0]["actor"] == "courier-sim"
    assert shipped_events[0]["simulated"] is True

    again = client.post(f"/api/orders/{order_id}/actions", json={"action": "DISPATCH"})
    assert again.status_code == 409
    assert again.json()["detail"] == "Action DISPATCH not allowed in state SHIPPED"


def test_approve_cod_hold_cancel_and_not_found(client: TestClient) -> None:
    """APPROVE_COD, HOLD, CANCEL, FAST_FORWARD_NO_REPLY, and 404 behave per contract."""
    missing = client.post("/api/orders/RS-9999/actions", json={"action": "HOLD"})
    assert missing.status_code == 404

    order_id = _create_order(client)
    repo = get_repo()
    order = repo.get_order(order_id)
    assert order is not None
    order.state = "AWAITING_CALL"
    repo.save_order(order)

    approved = client.post(
        f"/api/orders/{order_id}/actions",
        json={"action": "APPROVE_COD", "note": "Verified on phone"},
    )
    assert approved.status_code == 200
    approved_order = approved.json()["order"]
    assert approved_order["state"] == "READY_TO_SHIP"
    assert approved_order["payment"]["status"] == "COD_APPROVED"
    assert approved_order["intent_status"] == "CONFIRMED"

    held = client.post(f"/api/orders/{order_id}/actions", json={"action": "HOLD"})
    assert held.status_code == 200
    assert held.json()["order"]["state"] == "HELD_FOR_REVIEW"

    cancelled = client.post(f"/api/orders/{order_id}/actions", json={"action": "CANCEL"})
    assert cancelled.status_code == 200
    assert cancelled.json()["order"]["state"] == "CANCELLED"

    hold_terminal = client.post(f"/api/orders/{order_id}/actions", json={"action": "HOLD"})
    assert hold_terminal.status_code == 409

    ff = client.post(
        f"/api/orders/{order_id}/actions",
        json={"action": "FAST_FORWARD_NO_REPLY"},
    )
    assert ff.status_code == 200
    assert ff.json()["order"]["order_id"] == order_id
    assert ff.json()["order"]["state"] == "CANCELLED"

    escalate_order_id = _create_order(client)
    escalate_order = repo.get_order(escalate_order_id)
    assert escalate_order is not None
    escalate_order.state = "AWAITING_CONFIRMATION"
    repo.save_order(escalate_order)
    ff_escalate = client.post(
        f"/api/orders/{escalate_order_id}/actions",
        json={"action": "FAST_FORWARD_NO_REPLY"},
    )
    assert ff_escalate.status_code == 200
    assert ff_escalate.json()["order"]["state"] == "AWAITING_CALL"
