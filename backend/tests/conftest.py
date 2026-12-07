# OWNER: A
"""Shared pytest fixtures and signed webhook helpers."""
import json
import os
from collections.abc import Iterator

import httpx
import pytest
from fastapi.testclient import TestClient

os.environ["REPO_BACKEND"] = "memory"

from app.config import get_settings
from app.main import app
from app.repo import get_repo
from app.routers.demo import DEFAULT_POLICY
from app.security import sign


@pytest.fixture(autouse=True)
def reset_repo() -> None:
    """Reset the in-memory repository before every test."""
    get_settings.cache_clear()
    get_repo.cache_clear()
    repo = get_repo()
    repo.reset_all()
    repo.save_policy(DEFAULT_POLICY)


@pytest.fixture
def client() -> Iterator[TestClient]:
    """Return a TestClient with FastAPI lifespan events enabled."""
    with TestClient(app) as test_client:
        yield test_client


def signed_post(
    client: TestClient,
    path: str,
    payload: dict,
    secret: str = "dev-secret",
) -> httpx.Response:
    """Serialize payload to JSON bytes, sign with HMAC-SHA256, and POST to path."""
    raw = json.dumps(payload).encode()
    headers = {
        "Content-Type": "application/json",
        "X-RTO-Signature": sign(raw, secret),
    }
    return client.post(path, content=raw, headers=headers)
