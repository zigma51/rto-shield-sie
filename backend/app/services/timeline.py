# OWNER: A
"""The only way to write timeline events."""
import uuid
from datetime import UTC, datetime

from app.models import Channel, Source, TimelineEvent
from app.repo.base import Repo


def now_iso() -> str:
    """Current UTC time as ISO-8601 with Z suffix."""
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def append_event(
    repo: Repo,
    order_id: str,
    type: str,
    title: str,
    channel: Channel,
    source: Source,
    actor: str,
    detail: dict | None = None,
    simulated: bool = False,
) -> TimelineEvent:
    """Create, store and return a timeline event; bumps order.updated_at."""
    event = TimelineEvent(
        event_id=f"ev_{uuid.uuid4().hex[:12]}",
        order_id=order_id,
        ts=now_iso(),
        type=type,
        title=title,
        detail=detail or {},
        channel=channel,
        source=source,
        actor=actor,
        simulated=simulated,
    )
    repo.append_event(event)
    order = repo.get_order(order_id)
    if order is not None:
        order.updated_at = event.ts
        repo.save_order(order)
    return event
