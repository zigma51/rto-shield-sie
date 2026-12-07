# OWNER: A
"""Single typed action executor: Gemini proposes; typed tools, merchant policy and the audit trail decide."""
import logging
import re
from collections.abc import Callable
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, ValidationError

from app.models import Channel, MerchantPolicy, Order, RiskBand, ToolResult
from app.repo.base import Repo
from app.services import address, payments, risk, timeline
from app.services import policy as policy_service
from app.services.demo_templates import DEFAULT_POLICY

logger = logging.getLogger(__name__)

_CLOSED_STATES: set[str] = {"CANCELLED", "DELIVERED", "RTO_INITIATED"}
_AWAITING_CUSTOMER_STATES: set[str] = {
    "AWAITING_CONFIRMATION",
    "AWAITING_CALL",
    "HELD_FOR_REVIEW",
}
_BAND_ORDER: dict[RiskBand, int] = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "VERY_HIGH": 3}
_READY_TOOLS: set[str] = {"confirm_intent", "update_address", "keep_cod"}
_PINCODE_RE = re.compile(r"^\d{6}$")
_ADDRESS_FIELDS = (
    "flat_house",
    "building",
    "street",
    "landmark",
    "locality",
    "city",
    "pincode",
)


class _ConfirmIntentArgs(BaseModel):
    """Typed arguments for confirm_intent."""

    model_config = ConfigDict(extra="forbid")

    confirmed: StrictBool
    reason: str | None = None


class _UpdateAddressArgs(BaseModel):
    """Typed arguments for update_address."""

    model_config = ConfigDict(extra="forbid")

    flat_house: str | None = None
    building: str | None = None
    street: str | None = None
    landmark: str | None = None
    locality: str | None = None
    city: str | None = None
    pincode: str | None = None
    customer_confirmed_readback: StrictBool


class _SendPrepaidOfferArgs(BaseModel):
    """Typed arguments for send_prepaid_offer."""

    model_config = ConfigDict(extra="forbid")

    offer_id: str = Field(min_length=1)


class _KeepCodArgs(BaseModel):
    """Typed arguments for keep_cod."""

    model_config = ConfigDict(extra="forbid")


class _RecordDeliveryAvailabilityArgs(BaseModel):
    """Typed arguments for record_delivery_availability."""

    model_config = ConfigDict(extra="forbid")

    preferred_slot: str = Field(min_length=1)
    instructions: str | None = None


class _RecordNdrStatementArgs(BaseModel):
    """Typed arguments for record_ndr_statement."""

    model_config = ConfigDict(extra="forbid")

    courier_visited: Literal["yes", "no", "unsure"]
    courier_called: Literal["yes", "no", "unsure"]
    next_slot: str | None = None
    notes: str | None = None


class _RequestReattemptArgs(BaseModel):
    """Typed arguments for request_reattempt."""

    model_config = ConfigDict(extra="forbid")

    slot: str = Field(min_length=1)


class _RequestHumanHandoffArgs(BaseModel):
    """Typed arguments for request_human_handoff."""

    model_config = ConfigDict(extra="forbid")

    reason: str = Field(min_length=1)


class _EndCallArgs(BaseModel):
    """Typed arguments for end_call."""

    model_config = ConfigDict(extra="forbid")

    summary: str = Field(min_length=1)


def _invalid_args(tool_name: str, order: Order) -> ToolResult:
    """Return a non-event failure result for missing or invalid tool arguments."""
    return ToolResult(
        ok=False,
        tool=tool_name,
        message_for_agent="Missing or invalid information.",
        order_state=order.state,
    )


def _parse_args[T: BaseModel](schema: type[T], args: dict) -> T | None:
    """Validate raw tool arguments against schema, returning None on error."""
    if not isinstance(args, dict):
        return None
    try:
        return schema.model_validate(args)
    except ValidationError:
        return None


def _block(
    repo: Repo,
    order: Order,
    tool: str,
    reason_code: str,
    message: str,
    channel: Channel,
) -> ToolResult:
    """Append a POLICY_BLOCKED event and return a blocked ToolResult."""
    timeline.append_event(
        repo,
        order.order_id,
        type="POLICY_BLOCKED",
        title=f"Blocked: {tool}",
        channel=channel,
        source="system_observed",
        actor="policy-engine",
        detail={"tool": tool, "reason": reason_code},
    )
    logger.info(
        "order_id=%s event_type=POLICY_BLOCKED tool=%s reason=%s",
        order.order_id,
        tool,
        reason_code,
    )
    return ToolResult(
        ok=False,
        tool=tool,
        policy_blocked=True,
        block_reason=reason_code,
        message_for_agent=message,
        order_state=order.state,
    )


def _tool_confirm_intent(
    repo: Repo,
    order: Order,
    policy: MerchantPolicy,
    args: dict,
    channel: Channel,
    interaction_id: str | None,
) -> ToolResult:
    """Record customer purchase intent (CONFIRMED or DECLINED)."""
    _ = (policy, interaction_id)
    parsed = _parse_args(_ConfirmIntentArgs, args)
    if parsed is None:
        return _invalid_args("confirm_intent", order)

    if parsed.confirmed:
        order.intent_status = "CONFIRMED"
        repo.save_order(order)
        timeline.append_event(
            repo,
            order.order_id,
            type="INTENT_CONFIRMED",
            title="Customer confirmed order intent",
            channel=channel,
            source="customer_reported",
            actor="customer",
            detail={"confirmed": True},
        )
        logger.info("order_id=%s event_type=INTENT_CONFIRMED", order.order_id)
        risk.rescore(
            repo,
            order.order_id,
            "INTENT_CONFIRMED",
            "Intent confirmed",
            "customer_reported",
        )
    else:
        order.intent_status = "DECLINED"
        repo.save_order(order)
        risk.rescore(
            repo,
            order.order_id,
            "INTENT_DECLINED",
            "Intent declined",
            "customer_reported",
        )
        timeline.append_event(
            repo,
            order.order_id,
            type="INTENT_DECLINED",
            title="Customer declined order",
            channel=channel,
            source="customer_reported",
            actor="customer",
            detail={"reason": parsed.reason},
        )
        logger.info("order_id=%s event_type=INTENT_DECLINED", order.order_id)

    next_step = (
        "Order confirmed. Continue with the remaining goals, then ask if they need anything else."
        if parsed.confirmed
        else "Thank them politely and end the call with end_call."
    )
    return ToolResult(
        ok=True,
        tool="confirm_intent",
        message_for_agent="Recorded. Thank you.",
        data={"confirmed": parsed.confirmed, "next_step": next_step},
        order_state=order.state,
    )


def _tool_update_address(
    repo: Repo,
    order: Order,
    policy: MerchantPolicy,
    args: dict,
    channel: Channel,
    interaction_id: str | None,
) -> ToolResult:
    """Validate readback, pincode, and city match, then save corrected address fields."""
    _ = interaction_id
    parsed = _parse_args(_UpdateAddressArgs, args)
    if parsed is None:
        return _invalid_args("update_address", order)

    if policy.require_address_readback and not parsed.customer_confirmed_readback:
        return _block(
            repo,
            order,
            "update_address",
            "READBACK_REQUIRED",
            "Read the full address back and get a clear yes first.",
            channel,
        )

    provided: dict[str, str] = {}
    for field in _ADDRESS_FIELDS:
        raw_val = getattr(parsed, field)
        if raw_val is not None:
            cleaned = raw_val.strip()
            if cleaned:
                provided[field] = cleaned

    eff_pincode = provided.get("pincode") or (order.address.pincode or "").strip()
    if not _PINCODE_RE.match(eff_pincode):
        return _block(
            repo,
            order,
            "update_address",
            "PINCODE_INVALID",
            "That pincode is not valid; ask again.",
            channel,
        )

    eff_city = provided.get("city") or (order.address.city or "").strip()
    pincodes = address.load_pincodes()
    pin_entry = pincodes.get(eff_pincode)
    if isinstance(pin_entry, dict) and pin_entry.get("city") and eff_city:
        if address.normalize_city(eff_city) != address.normalize_city(str(pin_entry["city"])):
            return _block(
                repo,
                order,
                "update_address",
                "PINCODE_CITY_MISMATCH",
                "Pincode and city don't match; ask again.",
                channel,
            )

    addr = order.address.model_copy(deep=True)
    changed_fields: list[str] = []
    for field, val in provided.items():
        if getattr(addr, field) != val:
            setattr(addr, field, val)
            changed_fields.append(field)

    parts = [
        getattr(addr, f).strip()
        for f in ("flat_house", "building", "street", "landmark", "locality")
        if getattr(addr, f) and getattr(addr, f).strip()
    ]
    city_pin = " ".join(v.strip() for v in (addr.city, addr.pincode) if v and v.strip())
    if city_pin:
        parts.append(city_pin)
    addr.raw = ", ".join(parts)

    updated_addr = address.recompute(addr)
    order.address = updated_addr
    if (
        "flat_house" not in updated_addr.missing_fields
        and "pincode" not in updated_addr.missing_fields
    ):
        order.address_status = "CORRECTED"
    else:
        order.address_status = "NEEDS_REVIEW"

    repo.save_order(order)
    timeline.append_event(
        repo,
        order.order_id,
        type="ADDRESS_UPDATED",
        title="Delivery address updated",
        channel=channel,
        source="customer_reported",
        actor="customer",
        detail={
            "changed_fields": changed_fields,
            "missing_fields": updated_addr.missing_fields,
        },
    )
    logger.info(
        "order_id=%s event_type=ADDRESS_UPDATED status=%s",
        order.order_id,
        order.address_status,
    )
    risk.rescore(
        repo,
        order.order_id,
        "ADDRESS_UPDATED",
        "Address corrected",
        "customer_reported",
    )
    return ToolResult(
        ok=True,
        tool="update_address",
        message_for_agent="Address saved.",
        data={
            "address_status": order.address_status,
            "missing_fields": updated_addr.missing_fields,
            "next_step": (
                "Address saved. Tell the customer it is saved. Continue with the remaining goals."
            ),
        },
        order_state=order.state,
    )


def _tool_send_prepaid_offer(
    repo: Repo,
    order: Order,
    policy: MerchantPolicy,
    args: dict,
    channel: Channel,
    interaction_id: str | None,
) -> ToolResult:
    """Validate merchant-approved offer eligibility and create a simulated payment link."""
    _ = interaction_id
    parsed = _parse_args(_SendPrepaidOfferArgs, args)
    if parsed is None or not parsed.offer_id.strip():
        return _invalid_args("send_prepaid_offer", order)

    offer_id = parsed.offer_id.strip()
    if order.payment.mode == "PREPAID" or order.payment.status == "PAID":
        return _block(
            repo,
            order,
            "send_prepaid_offer",
            "ALREADY_PREPAID",
            "This order is already paid.",
            channel,
        )

    if order.risk is None:
        return _block(
            repo,
            order,
            "send_prepaid_offer",
            "NOT_SCORED",
            "That offer isn't available for this order.",
            channel,
        )

    offer = next((o for o in policy.offers if o.offer_id == offer_id), None)
    if offer is None or _BAND_ORDER[risk.highest_band(order)] < _BAND_ORDER[offer.min_band]:
        return _block(
            repo,
            order,
            "send_prepaid_offer",
            "OFFER_NOT_ALLOWED",
            "That offer isn't available for this order.",
            channel,
        )

    link = payments.create_link(repo, order, offer)
    order.payment.status = "LINK_SENT"
    order.payment.link_id = link["link_id"]
    order.payment.link_url = link["url"]
    order.payment.offer_id = offer.offer_id
    repo.save_order(order)

    timeline.append_event(
        repo,
        order.order_id,
        type="OFFER_SENT",
        title=f"Prepaid offer sent: {offer.offer_id}",
        channel=channel,
        source="system_observed",
        actor="policy-engine",
        detail={"offer_id": offer.offer_id, "label": offer.label},
    )
    timeline.append_event(
        repo,
        order.order_id,
        type="PAYMENT_LINK_CREATED",
        title=f"Payment link created for ₹{link['amount_inr']}",
        channel="PAYMENT",
        source="system_observed",
        actor="policy-engine",
        detail={
            "link_id": link["link_id"],
            "url": link["url"],
            "amount_inr": link["amount_inr"],
        },
    )
    logger.info(
        "order_id=%s event_type=PAYMENT_LINK_CREATED offer_id=%s link_id=%s",
        order.order_id,
        offer.offer_id,
        link["link_id"],
    )
    return ToolResult(
        ok=True,
        tool="send_prepaid_offer",
        message_for_agent=(
            "Payment link sent. Payment is complete only when it is confirmed; "
            "do not say it is paid."
        ),
        data={
            "link_url": link["url"],
            "amount_inr": link["amount_inr"],
            "next_step": (
                "Link sent. Say it only starts payment and is not complete. "
                "Ask if they have any question, then continue."
            ),
        },
        order_state=order.state,
    )


def _tool_keep_cod(
    repo: Repo,
    order: Order,
    policy: MerchantPolicy,
    args: dict,
    channel: Channel,
    interaction_id: str | None,
) -> ToolResult:
    """Record customer preference for COD when permitted by merchant policy."""
    _ = interaction_id
    parsed = _parse_args(_KeepCodArgs, args)
    if parsed is None:
        return _invalid_args("keep_cod", order)

    cod_allowed = (
        order.risk is not None
        and order.risk.band in policy.allow_cod_bands
        and order.payment.mode != "PREPAID"
    )
    if not cod_allowed:
        return _block(
            repo,
            order,
            "keep_cod",
            "COD_NOT_ALLOWED",
            "This order needs prepaid payment or merchant review.",
            channel,
        )

    timeline.append_event(
        repo,
        order.order_id,
        type="COD_PREFERRED",
        title="Customer prefers cash on delivery",
        channel=channel,
        source="customer_reported",
        actor="customer",
        detail={},
    )
    logger.info("order_id=%s event_type=COD_PREFERRED", order.order_id)
    return ToolResult(
        ok=True,
        tool="keep_cod",
        message_for_agent="Noted: cash on delivery.",
        data={"next_step": "Noted. Confirm cash on delivery, then ask if they need anything else."},
        order_state=order.state,
    )


def _tool_record_delivery_availability(
    repo: Repo,
    order: Order,
    policy: MerchantPolicy,
    args: dict,
    channel: Channel,
    interaction_id: str | None,
) -> ToolResult:
    """Record preferred delivery slot and customer instructions on the timeline."""
    _ = (policy, interaction_id)
    parsed = _parse_args(_RecordDeliveryAvailabilityArgs, args)
    if parsed is None or not parsed.preferred_slot.strip():
        return _invalid_args("record_delivery_availability", order)

    slot = parsed.preferred_slot.strip()
    timeline.append_event(
        repo,
        order.order_id,
        type="ADDRESS_UPDATED",
        title="Delivery slot noted",
        channel=channel,
        source="customer_reported",
        actor="customer",
        detail={"preferred_slot": slot, "instructions": parsed.instructions},
    )
    logger.info("order_id=%s event_type=ADDRESS_UPDATED preferred_slot=%s", order.order_id, slot)
    return ToolResult(
        ok=True,
        tool="record_delivery_availability",
        message_for_agent="Delivery preference noted.",
        data={
            "preferred_slot": slot,
            "instructions": parsed.instructions,
            "next_step": "Slot noted. Repeat it back, then continue.",
        },
        order_state=order.state,
    )


def _tool_record_ndr_statement(
    repo: Repo,
    order: Order,
    policy: MerchantPolicy,
    args: dict,
    channel: Channel,
    interaction_id: str | None,
) -> ToolResult:
    """Store a customer-reported NDR statement on an open NDR case."""
    _ = (policy, interaction_id)
    parsed = _parse_args(_RecordNdrStatementArgs, args)
    if parsed is None:
        return _invalid_args("record_ndr_statement", order)

    if order.ndr_case is None or order.ndr_case.status == "CLOSED":
        return _block(
            repo,
            order,
            "record_ndr_statement",
            "NO_OPEN_NDR",
            "There is no failed delivery to discuss.",
            channel,
        )

    now = timeline.now_iso()
    statement = {
        **args,
        "recorded_at": now,
        "source": "customer_reported",
    }
    order.ndr_case.customer_statement = statement
    order.ndr_case.status = "CUSTOMER_CONTACTED"
    order.next_action = "Customer contacted; waiting for a reattempt slot"
    repo.save_order(order)

    title = (
        f"Customer says: courier visited={parsed.courier_visited}, "
        f"called={parsed.courier_called}"
    )
    timeline.append_event(
        repo,
        order.order_id,
        type="NDR_STATEMENT_RECORDED",
        title=title,
        channel=channel,
        source="customer_reported",
        actor="customer",
        detail=statement,
    )
    logger.info("order_id=%s event_type=NDR_STATEMENT_RECORDED", order.order_id)
    risk.rescore(
        repo,
        order.order_id,
        "NDR_STATEMENT_RECORDED",
        "Customer statement recorded",
        "customer_reported",
    )
    return ToolResult(
        ok=True,
        tool="record_ndr_statement",
        message_for_agent="Statement recorded.",
        data={
            **statement,
            "next_step": (
                "Statement recorded as the customer's account, not proof. Now ask what day "
                "and time they will be available and any delivery instructions, repeat the "
                "slot back, then call request_reattempt."
            ),
        },
        order_state=order.state,
    )


def _tool_request_reattempt(
    repo: Repo,
    order: Order,
    policy: MerchantPolicy,
    args: dict,
    channel: Channel,
    interaction_id: str | None,
) -> ToolResult:
    """Request a courier reattempt and file a customer-reported dispute if no visit occurred."""
    _ = (policy, interaction_id)
    parsed = _parse_args(_RequestReattemptArgs, args)
    if parsed is None or not parsed.slot.strip():
        return _invalid_args("request_reattempt", order)

    if order.ndr_case is None or order.ndr_case.status == "CLOSED":
        return _block(
            repo,
            order,
            "request_reattempt",
            "NO_OPEN_NDR",
            "There is no failed delivery to discuss.",
            channel,
        )

    if order.ndr_case.customer_statement is None:
        return ToolResult(
            ok=False,
            tool="request_reattempt",
            policy_blocked=False,
            message_for_agent=(
                "First ask whether the courier visited and called, "
                "record it, then request the reattempt."
            ),
            order_state=order.state,
        )

    slot = parsed.slot.strip()
    next_step = (
        f"Reattempt requested for {slot}. Tell the customer the courier will try "
        "again around then and to keep the phone reachable. Ask if there is anything "
        "else, WAIT for the answer, then call end_call."
    )
    if (
        order.ndr_case.status == "REATTEMPT_REQUESTED"
        and order.ndr_case.reattempt_requested_for == slot
    ):
        return ToolResult(
            ok=True,
            tool="request_reattempt",
            message_for_agent="Reattempt requested.",
            data={
                "slot": slot,
                "dispute_id": order.ndr_case.dispute_id,
                "next_step": next_step,
            },
            order_state=order.state,
        )

    stmt = order.ndr_case.customer_statement
    if stmt.get("courier_visited") == "no" and order.ndr_case.dispute_id is None:
        order.ndr_case.dispute_id = f"DSP-{order.order_id}"
        order.ndr_case.status = "DISPUTE_FILED"
        repo.save_order(order)
        timeline.append_event(
            repo,
            order.order_id,
            type="DISPUTE_FILED",
            title="Attempt disputed (customer-reported)",
            channel=channel,
            source="customer_reported",
            actor="customer",
            detail={
                "dispute_id": order.ndr_case.dispute_id,
                "courier_visited": "no",
            },
        )
        logger.info(
            "order_id=%s event_type=DISPUTE_FILED dispute_id=%s",
            order.order_id,
            order.ndr_case.dispute_id,
        )

    order.ndr_case.reattempt_requested_for = slot
    order.ndr_case.status = "REATTEMPT_REQUESTED"
    order.next_action = f"Reattempt requested for {slot}; waiting for courier"
    repo.save_order(order)
    timeline.append_event(
        repo,
        order.order_id,
        type="REATTEMPT_REQUESTED",
        title=f"Reattempt requested for {slot}",
        channel=channel,
        source="system_observed",
        actor="policy-engine",
        detail={"slot": slot, "dispute_id": order.ndr_case.dispute_id},
    )
    logger.info("order_id=%s event_type=REATTEMPT_REQUESTED slot=%s", order.order_id, slot)
    return ToolResult(
        ok=True,
        tool="request_reattempt",
        message_for_agent="Reattempt requested.",
        data={
            "slot": slot,
            "dispute_id": order.ndr_case.dispute_id,
            "next_step": next_step,
        },
        order_state=order.state,
    )


def _tool_request_human_handoff(
    repo: Repo,
    order: Order,
    policy: MerchantPolicy,
    args: dict,
    channel: Channel,
    interaction_id: str | None,
) -> ToolResult:
    """Flag the order for merchant follow-up and append a HANDOFF_REQUESTED event."""
    _ = (policy, interaction_id)
    parsed = _parse_args(_RequestHumanHandoffArgs, args)
    if parsed is None or not parsed.reason.strip():
        return _invalid_args("request_human_handoff", order)

    reason = parsed.reason.strip()
    order.next_action = "Merchant follow-up needed"
    repo.save_order(order)
    timeline.append_event(
        repo,
        order.order_id,
        type="HANDOFF_REQUESTED",
        title="Human handoff requested",
        channel=channel,
        source="system_observed",
        actor="policy-engine",
        detail={"reason": reason},
    )
    logger.info("order_id=%s event_type=HANDOFF_REQUESTED", order.order_id)
    return ToolResult(
        ok=True,
        tool="request_human_handoff",
        message_for_agent="A team member will follow up.",
        data={
            "reason": reason,
            "next_step": (
                "Tell the customer a person from the merchant will follow up, then call end_call."
            ),
        },
        order_state=order.state,
    )


def _tool_end_call(
    repo: Repo,
    order: Order,
    policy: MerchantPolicy,
    args: dict,
    channel: Channel,
    interaction_id: str | None,
) -> ToolResult:
    """Acknowledge call completion without mutating the order, guarding unmet voice goals."""
    _ = (repo, policy, interaction_id)
    parsed = _parse_args(_EndCallArgs, args)
    if parsed is None or not parsed.summary.strip():
        return _invalid_args("end_call", order)

    if channel == "VOICE" and order.next_action != "Merchant follow-up needed":
        if order.ndr_case is not None:
            if order.ndr_case.status == "OPEN":
                return ToolResult(
                    ok=False,
                    tool="end_call",
                    policy_blocked=False,
                    message_for_agent=(
                        "Not finished: ask what happened with the delivery and "
                        "record it before ending."
                    ),
                    order_state=order.state,
                )
            if order.ndr_case.status == "CUSTOMER_CONTACTED":
                return ToolResult(
                    ok=False,
                    tool="end_call",
                    policy_blocked=False,
                    message_for_agent=(
                        "Not finished: ask for a delivery slot and request the "
                        "reattempt before ending."
                    ),
                    order_state=order.state,
                )
        elif order.intent_status == "UNKNOWN" and order.state in _AWAITING_CUSTOMER_STATES:
            return ToolResult(
                ok=False,
                tool="end_call",
                policy_blocked=False,
                message_for_agent=(
                    "Not finished: ask whether the customer still wants the order and "
                    "record it before ending."
                ),
                order_state=order.state,
            )

    return ToolResult(
        ok=True,
        tool="end_call",
        message_for_agent="Call ended.",
        data={"summary": parsed.summary.strip()},
        order_state=order.state,
    )


_ToolHandler = Callable[
    [Repo, Order, MerchantPolicy, dict, Channel, str | None],
    ToolResult,
]

_HANDLERS: dict[str, _ToolHandler] = {
    "confirm_intent": _tool_confirm_intent,
    "update_address": _tool_update_address,
    "send_prepaid_offer": _tool_send_prepaid_offer,
    "keep_cod": _tool_keep_cod,
    "record_delivery_availability": _tool_record_delivery_availability,
    "record_ndr_statement": _tool_record_ndr_statement,
    "request_reattempt": _tool_request_reattempt,
    "request_human_handoff": _tool_request_human_handoff,
    "end_call": _tool_end_call,
}


def execute(
    repo: Repo,
    order_id: str,
    interaction_id: str | None,
    tool_name: str,
    args: dict,
    channel: Channel,
) -> ToolResult:
    """Validate merchant policy and execute a customer-facing tool action."""
    try:
        handler = _HANDLERS.get(tool_name)
        if handler is None:
            return ToolResult(
                ok=False,
                tool=tool_name,
                policy_blocked=False,
                message_for_agent="Unknown action.",
            )

        order = repo.get_order(order_id)
        if order is None:
            return ToolResult(
                ok=False,
                tool=tool_name,
                policy_blocked=False,
                message_for_agent="Order not found.",
            )

        if order.state in _CLOSED_STATES and tool_name != "end_call":
            return _block(
                repo,
                order,
                tool_name,
                "ORDER_CLOSED",
                "This order is closed. Offer to connect the merchant.",
                channel,
            )

        merchant_policy = repo.get_policy(order.merchant_id) or DEFAULT_POLICY
        result = handler(repo, order, merchant_policy, args, channel, interaction_id)

        if result.ok and tool_name in _READY_TOOLS:
            fresh_order = repo.get_order(order_id) or order
            final_order = policy_service.apply_ready_rule(repo, fresh_order, merchant_policy)
            result.order_state = final_order.state

        return result
    except Exception:
        logger.exception("order_id=%s event_type=TOOL_ERROR tool=%s", order_id, tool_name)
        return ToolResult(
            ok=False,
            tool=tool_name,
            policy_blocked=False,
            message_for_agent="Could not complete that action.",
        )
