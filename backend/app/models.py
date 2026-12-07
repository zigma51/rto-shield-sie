# OWNER: A
"""Pydantic v2 domain and API models matching docs/02_CONTRACTS.md."""
from typing import Literal

from pydantic import BaseModel, Field

# --- Enums (section 1) ---

PaymentMode = Literal["COD", "PREPAID", "PARTIAL_COD"]
PaymentStatus = Literal["PENDING", "LINK_SENT", "PAID", "COD_APPROVED", "FAILED"]
RiskBand = Literal["LOW", "MEDIUM", "HIGH", "VERY_HIGH"]
IntentStatus = Literal["UNKNOWN", "CONFIRMED", "DECLINED"]
AddressStatus = Literal["INCOMPLETE", "NEEDS_REVIEW", "VERIFIED", "CORRECTED"]
OrderState = Literal[
    "RECEIVED",
    "SCORED",
    "AWAITING_CONFIRMATION",
    "AWAITING_CALL",
    "HELD_FOR_REVIEW",
    "READY_TO_SHIP",
    "CANCELLED",
    "SHIPPED",
    "OUT_FOR_DELIVERY",
    "NDR",
    "DELIVERED",
    "RTO_INITIATED",
]
Channel = Literal["SYSTEM", "WHATSAPP_SIM", "VOICE", "DASHBOARD", "COURIER", "PAYMENT"]
Source = Literal[
    "system_observed",
    "customer_reported",
    "courier_reported",
    "merchant_action",
    "model_inferred",
]
Workflow = Literal["PRE_DISPATCH", "NDR_RECOVERY"]
NdrReason = Literal[
    "CUSTOMER_UNAVAILABLE",
    "ADDRESS_NOT_FOUND",
    "CUSTOMER_REFUSED",
    "PHONE_UNREACHABLE",
    "COD_NOT_READY",
]
NdrCaseStatus = Literal[
    "OPEN",
    "CUSTOMER_CONTACTED",
    "DISPUTE_FILED",
    "REATTEMPT_REQUESTED",
    "EARLY_RTO_REQUESTED",
    "CLOSED",
]


# --- Core domain models (section 2) ---


class Address(BaseModel):
    """Structured delivery address and completeness assessment."""

    raw: str
    flat_house: str | None = None
    building: str | None = None
    street: str | None = None
    landmark: str | None = None
    locality: str | None = None
    city: str | None = None
    state: str | None = None
    pincode: str | None = None
    missing_fields: list[str] = Field(default_factory=list)
    issues: list[str] = Field(default_factory=list)
    completeness_score: float = 0.0
    lat: float | None = None
    lng: float | None = None


class Customer(BaseModel):
    """Customer profile attached to an order."""

    customer_id: str
    name: str
    phone: str
    preferred_language: str = "hi"
    prior_orders: int = 0
    prior_rto: int = 0


class LineItem(BaseModel):
    """Single item in an order."""

    sku: str
    name: str
    qty: int
    price_inr: int


class Payment(BaseModel):
    """Payment state for an order."""

    mode: PaymentMode
    status: PaymentStatus = "PENDING"
    amount_inr: int
    link_id: str | None = None
    link_url: str | None = None
    offer_id: str | None = None
    paid_at: str | None = None


class RiskReason(BaseModel):
    """Human-readable factor contributing to COD risk score."""

    code: str
    label: str
    weight: float


class RiskAssessment(BaseModel):
    """COD risk scoring output."""

    score: float
    band: RiskBand
    ml_score: float | None = None
    rules_score: float
    method: str
    reasons: list[RiskReason]
    model_version: str | None = None
    scored_at: str


class NdrCase(BaseModel):
    """Non-delivery report recovery case."""

    case_id: str
    order_id: str
    status: NdrCaseStatus
    attempts: list[dict] = Field(default_factory=list)
    customer_statement: dict | None = None
    dispute_id: str | None = None
    reattempt_requested_for: str | None = None
    early_rto_requested: bool = False


class RiskChange(BaseModel):
    """One entry in an order's risk history."""

    at: str
    trigger: str
    trigger_label: str
    source: Source
    from_score: float | None = None
    from_band: RiskBand | None = None
    to_score: float
    to_band: RiskBand
    method: str
    ml_score: float | None = None
    rules_score: float
    reasons_added: list[RiskReason] = Field(default_factory=list)
    reasons_removed: list[RiskReason] = Field(default_factory=list)


class Order(BaseModel):
    """Single source-of-truth order record."""

    order_id: str
    merchant_id: str
    merchant_order_id: str
    created_at: str
    state: OrderState
    customer: Customer
    items: list[LineItem]
    order_value_inr: int
    payment: Payment
    address: Address
    address_status: AddressStatus
    intent_status: IntentStatus = "UNKNOWN"
    risk: RiskAssessment | None = None
    risk_history: list[RiskChange] = Field(default_factory=list)
    next_action: str | None = None
    ndr_case: NdrCase | None = None
    courier_awb: str | None = None
    attempt_count: int = 0
    is_demo_hero: bool = False
    simulated: bool = True
    updated_at: str


class TimelineEvent(BaseModel):
    """Immutable audit event on an order timeline."""

    event_id: str
    order_id: str
    ts: str
    type: str
    title: str
    detail: dict = Field(default_factory=dict)
    channel: Channel
    source: Source
    actor: str
    simulated: bool = False


class Interaction(BaseModel):
    """Single voice call or WhatsApp-sim conversation thread."""

    interaction_id: str
    order_id: str
    channel: Channel
    workflow: Workflow
    language: str
    started_at: str
    ended_at: str | None = None
    transcript: list[dict] = Field(default_factory=list)
    summary: str | None = None
    outcome: str | None = None


class Offer(BaseModel):
    """Merchant-approved prepaid or partial-COD incentive."""

    offer_id: str
    label: str
    type: str
    value_inr: int
    min_band: RiskBand


class MerchantPolicy(BaseModel):
    """Merchant risk thresholds, offers, and guardrail configuration."""

    merchant_id: str
    merchant_name: str
    thresholds: dict
    allow_cod_bands: list[RiskBand]
    offers: list[Offer]
    max_contact_attempts: int = 3
    quiet_hours: dict
    early_rto_enabled: bool = True
    early_rto_after_attempts: int = 2
    require_address_readback: bool = True
    ai_call_disclosure: str


# --- API request/response models ---


class IncomingCustomer(BaseModel):
    """Customer payload on incoming order webhook."""

    name: str
    phone: str
    preferred_language: str = "hi"


class IncomingAddress(BaseModel):
    """Address payload on incoming order webhook."""

    raw: str
    city: str | None = None
    pincode: str | None = None


class IncomingOrder(BaseModel):
    """Signed webhook payload for new merchant orders."""

    event_id: str
    merchant_id: str
    merchant_order_id: str
    customer: IncomingCustomer
    items: list[LineItem]
    payment_mode: PaymentMode
    order_value_inr: int
    address: IncomingAddress
    created_at: str


class OrderWebhookResponse(BaseModel):
    """Response for POST /webhooks/orders."""

    order_id: str
    state: OrderState
    risk_band: RiskBand | None = None
    duplicate: bool = False


class CourierEvent(BaseModel):
    """Signed webhook payload for courier status events."""

    event_id: str
    order_id: str
    awb: str
    status: Literal["SHIPPED", "OUT_FOR_DELIVERY", "NDR", "DELIVERED", "RTO_INITIATED"]
    ndr_reason: NdrReason | None = None
    ts: str


class PaymentEvent(BaseModel):
    """Signed webhook payload for payment provider callbacks."""

    event_id: str
    link_id: str
    status: Literal["SUCCESS", "FAILED"]
    amount_inr: int
    ts: str


class OkStateResponse(BaseModel):
    """Generic ok + order state response."""

    ok: bool
    state: OrderState | None = None


class PaymentWebhookResponse(BaseModel):
    """Response for payment callback endpoints."""

    ok: bool
    payment_status: PaymentStatus | None = None


class OrdersResponse(BaseModel):
    """Response for GET /api/orders."""

    orders: list[Order]


class OrderDetailResponse(BaseModel):
    """Response for GET /api/orders/{order_id}."""

    order: Order
    events: list[TimelineEvent]
    interactions: list[Interaction]


class OrderActionRequest(BaseModel):
    """Merchant override/action request body."""

    action: Literal["APPROVE_COD", "HOLD", "CANCEL", "DISPATCH", "FAST_FORWARD_NO_REPLY"]
    note: str | None = None


class OrderResponse(BaseModel):
    """Single order wrapper response."""

    order: Order


class MetricsOverview(BaseModel):
    """Live dashboard KPI summary."""

    cod_orders: int = 0
    band_mix: dict[str, int] = Field(default_factory=dict)
    awaiting: int = 0
    ready: int = 0
    prepaid_conversions: int = 0
    ndr_open: int = 0
    interventions: dict[str, int] = Field(default_factory=lambda: {"whatsapp": 0, "voice": 0})


class AddressAnalyzeRequest(BaseModel):
    """Request body for POST /api/address/analyze."""

    raw: str
    city: str | None = None
    pincode: str | None = None


class ResetResponse(BaseModel):
    """Response for POST /api/demo/reset."""

    count: int


class NewOrderRequest(BaseModel):
    """Request body for POST /api/demo/new-order."""

    template: Literal["PRIYA_HERO", "RAHUL_NDR_HERO", "RANDOM"]


class NewOrderResponse(BaseModel):
    """Response for POST /api/demo/new-order."""

    order_id: str


class SimCourierRequest(BaseModel):
    """Request body for POST /api/sim/courier."""

    order_id: str
    status: Literal["SHIPPED", "OUT_FOR_DELIVERY", "NDR", "DELIVERED", "RTO_INITIATED"]
    ndr_reason: NdrReason | None = None


class VoiceSessionRequest(BaseModel):
    """Request body for POST /api/voice/session."""

    order_id: str
    workflow: Workflow
    language: Literal["hi", "en", "mr"] | None = None


class VoiceSessionResponse(BaseModel):
    """Response for POST /api/voice/session."""

    interaction_id: str
    token: str
    model: str
    config: dict


class TranscriptItem(BaseModel):
    """Single transcript utterance."""

    role: Literal["agent", "customer"]
    text: str
    ts: str


class TranscriptAppend(BaseModel):
    """Batch transcript append request."""

    items: list[TranscriptItem]


class VoiceEndRequest(BaseModel):
    """Request body for POST /api/voice/{interaction_id}/end."""

    reason: str


class VoiceEndResponse(BaseModel):
    """Response for POST /api/voice/{interaction_id}/end."""

    summary: str
    outcome: str


class ToolCallRequest(BaseModel):
    """Request body for POST /api/tools/{tool_name}."""

    order_id: str
    interaction_id: str | None = None
    args: dict = Field(default_factory=dict)


class ToolResult(BaseModel):
    """Typed result returned by tools/executor.py."""

    ok: bool
    tool: str
    message_for_agent: str
    data: dict = Field(default_factory=dict)
    policy_blocked: bool = False
    block_reason: str | None = None
    order_state: OrderState | None = None


class MessageRequest(BaseModel):
    """Request body for WhatsApp-sim customer message."""

    text: str


class MessageResponse(BaseModel):
    """Response for WhatsApp-sim customer message."""

    reply_text: str
    actions_taken: list[ToolResult] = Field(default_factory=list)
    interaction_id: str


class PayCompleteRequest(BaseModel):
    """Request body for POST /api/pay/{link_id}/complete."""

    outcome: Literal["SUCCESS", "FAILED"]
