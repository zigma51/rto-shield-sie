# OWNER: A
"""Health endpoint tests."""
from fastapi.testclient import TestClient


def test_health(client: TestClient) -> None:
    """GET /api/health returns 200 with ok=True."""
    resp = client.get("/api/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["ok"] is True
    assert body["repo"] == "memory"
