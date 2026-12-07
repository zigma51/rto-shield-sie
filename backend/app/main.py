# OWNER: A
"""FastAPI application entry point for RTO Shield AI."""
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.config import get_settings
from app.repo import get_repo
from app.routers import (
    address,
    demo,
    desk,
    messages,
    metrics,
    orders,
    pay,
    policy,
    sie,
    tools,
    voice,
    webhooks,
)

logging.basicConfig(
    level=logging.INFO,
    format='{"severity":"%(levelname)s","logger":"%(name)s","message":"%(message)s"}',
)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Ensure the default merchant policy exists on startup."""
    repo = get_repo()
    if repo.get_policy("kesar-demo") is None:
        repo.save_policy(demo.DEFAULT_POLICY)
    yield


app = FastAPI(title="RTO Shield AI", lifespan=lifespan)


@app.get("/api/health")
def health() -> dict:
    """Return service health and active repository backend."""
    settings = get_settings()
    return {"ok": True, "repo": settings.repo_backend}


app.include_router(webhooks.router)
app.include_router(orders.router)
app.include_router(demo.router)
app.include_router(policy.router)
app.include_router(metrics.router)
app.include_router(tools.router)
app.include_router(pay.router)
app.include_router(address.router)
app.include_router(voice.router)
app.include_router(sie.router)
app.include_router(desk.router)
app.include_router(messages.router)

_dist = Path(__file__).resolve().parents[2] / "frontend" / "dist"
if (_dist / "index.html").is_file():
    if (_dist / "assets").is_dir():
        app.mount("/assets", StaticFiles(directory=_dist / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str) -> FileResponse:
        """Serve the React SPA for non-API routes."""
        if (
            full_path.startswith(("api/", "webhooks/", "pay/"))
            or full_path in {"api", "webhooks", "pay"}
        ):
            raise HTTPException(status_code=404, detail="Not found")
        return FileResponse(_dist / "index.html")
