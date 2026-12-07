# OWNER: A
"""Normalize incoming merchant webhooks into internal Order records."""
import functools
import hashlib
import json
from pathlib import Path

from app.models import Address, Customer, IncomingOrder, Order, Payment
from app.repo.base import Repo
from app.services.timeline import now_iso

_CUSTOMER_HISTORY_PATH = Path(__file__).resolve().parents[1] / "data" / "customer_history.json"


@functools.lru_cache
def _load_customer_history() -> dict[str, dict[str, int]]:
    """Load synthetic customer order/RTO history once from disk."""
    if not _CUSTOMER_HISTORY_PATH.is_file():
        return {}
    return json.loads(_CUSTOMER_HISTORY_PATH.read_text(encoding="utf-8"))


def build_order(repo: Repo, inc: IncomingOrder) -> Order:
    """Create a new Order from a validated IncomingOrder webhook payload."""
    order_id = repo.next_order_id()
    customer_id = "cus_" + hashlib.sha256(inc.customer.phone.encode()).hexdigest()[:10]
    history = _load_customer_history().get(inc.customer.phone, {})
    prior_orders = int(history.get("prior_orders", 0))
    prior_rto = int(history.get("prior_rto", 0))

    # PREPAID orders arrive already paid by checkout; this is the only non-webhook
    # PAID and it is system_observed.
    payment = Payment(
        mode=inc.payment_mode,
        status="PAID" if inc.payment_mode == "PREPAID" else "PENDING",
        amount_inr=inc.order_value_inr,
    )
    address = Address(
        raw=inc.address.raw,
        city=inc.address.city,
        pincode=inc.address.pincode,
    )
    customer = Customer(
        customer_id=customer_id,
        name=inc.customer.name,
        phone=inc.customer.phone,
        preferred_language=inc.customer.preferred_language,
        prior_orders=prior_orders,
        prior_rto=prior_rto,
    )
    return Order(
        order_id=order_id,
        merchant_id=inc.merchant_id,
        merchant_order_id=inc.merchant_order_id,
        created_at=inc.created_at,
        state="RECEIVED",
        customer=customer,
        items=list(inc.items),
        order_value_inr=inc.order_value_inr,
        payment=payment,
        address=address,
        address_status="INCOMPLETE",
        intent_status="UNKNOWN",
        is_demo_hero=False,
        simulated=True,
        updated_at=now_iso(),
    )
