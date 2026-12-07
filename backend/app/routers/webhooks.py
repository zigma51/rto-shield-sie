# OWNER: A
"""Signed webhook receivers for orders, courier events, and payment callbacks."""
import logging
from collections.abc import Callable

from fastapi import APIRouter, BackgroundTasks, HTTPException, Request
from pydantic import ValidationError

from app.config import get_settings
from app.models import (
    CourierEvent,
    IncomingOrder,
    OkStateResponse,
    Order,
    OrderWebhookResponse,
    PaymentEvent,
    PaymentWebhookResponse,
)
from app.repo import get_repo
from app.repo.base import Repo
from app.security import verify_signature
from app.services import courier, ingest, pipeline, timeline

logger = logging.getLogger(__name__)
router = APIRouter()


def _run_stub[T](fn: Callable[[], T]) -> T:
    """Execute a stubbed service call and map NotImplementedError to HTTP 501."""
    try:
        return fn()
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc


def _find_by_merchant_order_id(
    repo: Repo,
    merchant_id: str,
    merchant_order_id: str,
) -> Order | None:
    """Find an existing order by (merchant_id, merchant_order_id) via list_orders."""
    by_merchant_order = {
        (o.merchant_id, o.merchant_order_id): o for o in repo.list_orders(limit=500)
    }
    return by_merchant_order.get((merchant_id, merchant_order_id))


def ingest_order(
    repo: Repo,
    raw_body: bytes,
    signature: str | None,
    background_tasks: BackgroundTasks | None,
) -> OrderWebhookResponse:
    """Verify signature, dedupe, persist, and process an incoming merchant order webhook."""
    settings = get_settings()
    if not verify_signature(raw_body, signature, settings.webhook_secret):
        raise HTTPException(status_code=401, detail="Invalid signature")
    try:
        payload = IncomingOrder.model_validate_json(raw_body)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_input=False)) from exc

    is_new_event = repo.check_and_mark_idempotent(payload.event_id, "order")
    existing = _find_by_merchant_order_id(repo, payload.merchant_id, payload.merchant_order_id)
    if not is_new_event or existing is not None:
        if existing is not None:
            timeline.append_event(
                repo,
                existing.order_id,
                type="DUPLICATE_IGNORED",
                title="Duplicate order webhook ignored",
                channel="SYSTEM",
                source="system_observed",
                actor="merchant",
                detail={
                    "event_id": payload.event_id,
                    "merchant_order_id": payload.merchant_order_id,
                },
            )
            logger.info(
                "order_id=%s event_type=DUPLICATE_IGNORED merchant_order_id=%s",
                existing.order_id,
                payload.merchant_order_id,
            )
            return OrderWebhookResponse(
                order_id=existing.order_id,
                state=existing.state,
                risk_band=existing.risk.band if existing.risk else None,
                duplicate=True,
            )
        return OrderWebhookResponse(order_id="", state="RECEIVED", risk_band=None, duplicate=True)

    order = ingest.build_order(repo, payload)
    repo.save_order(order)
    timeline.append_event(
        repo,
        order.order_id,
        type="ORDER_RECEIVED",
        title="Order received from merchant",
        channel="SYSTEM",
        source="system_observed",
        actor="merchant",
        detail={
            "merchant_order_id": payload.merchant_order_id,
            "payment_mode": payload.payment_mode,
            "order_value_inr": payload.order_value_inr,
        },
    )
    logger.info(
        "order_id=%s event_type=ORDER_RECEIVED merchant_order_id=%s",
        order.order_id,
        payload.merchant_order_id,
    )

    if settings.demo_mode or background_tasks is None:
        order = pipeline.process_new_order(repo, order.order_id)
    else:
        background_tasks.add_task(pipeline.process_new_order, repo, order.order_id)

    return OrderWebhookResponse(
        order_id=order.order_id,
        state=order.state,
        risk_band=order.risk.band if order.risk else None,
        duplicate=False,
    )


@router.post("/webhooks/orders", response_model=OrderWebhookResponse)
async def webhook_orders(
    request: Request,
    background_tasks: BackgroundTasks,
) -> OrderWebhookResponse:
    """Receive a signed merchant order webhook with HMAC verification and idempotency."""
    raw_body = await request.body()
    return ingest_order(
        get_repo(),
        raw_body,
        request.headers.get("X-RTO-Signature"),
        background_tasks,
    )


@router.post("/webhooks/courier", response_model=OkStateResponse)
async def webhook_courier(request: Request) -> OkStateResponse:
    """Receive a signed courier status webhook with HMAC verification and idempotency."""
    settings = get_settings()
    raw_body = await request.body()
    if not verify_signature(raw_body, request.headers.get("X-RTO-Signature"), settings.webhook_secret):
        raise HTTPException(status_code=401, detail="Invalid signature")
    try:
        payload = CourierEvent.model_validate_json(raw_body)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_input=False)) from exc

    repo = get_repo()
    if not repo.check_and_mark_idempotent(payload.event_id, "courier"):
        return OkStateResponse(ok=True, state=None)

    try:
        order = courier.handle_courier_event(repo, payload, simulated=False)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Order not found") from exc
    except courier.InvalidTransition as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return OkStateResponse(ok=True, state=order.state)


@router.post("/webhooks/payment", response_model=PaymentWebhookResponse)
async def webhook_payment(request: Request) -> PaymentWebhookResponse:
    """Receive a signed payment callback webhook with HMAC verification and idempotency."""
    settings = get_settings()
    raw_body = await request.body()
    if not verify_signature(
        raw_body,
        request.headers.get("X-RTO-Signature"),
        settings.payment_webhook_secret,
    ):
        raise HTTPException(status_code=401, detail="Invalid signature")
    try:
        payload = PaymentEvent.model_validate_json(raw_body)
    except ValidationError as exc:
        raise HTTPException(status_code=422, detail=exc.errors(include_input=False)) from exc

    repo = get_repo()
    if not repo.check_and_mark_idempotent(payload.event_id, "payment"):
        return PaymentWebhookResponse(ok=True, payment_status=None)

    from app.services import payments

    return payments.apply_callback(repo, payload)
