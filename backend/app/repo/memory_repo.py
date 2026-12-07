# OWNER: A
"""In-memory repository implementation for local development and tests."""
import copy
import threading

from app.models import Interaction, MerchantPolicy, Order, TimelineEvent
from app.repo.base import Repo


class MemoryRepo(Repo):
    """Thread-safe in-memory repository storing deep copies of all records."""

    def __init__(self) -> None:
        """Initialise empty in-memory collections."""
        self._lock = threading.Lock()
        self._counter = 1000
        self._orders: dict[str, Order] = {}
        self._events: dict[str, list[TimelineEvent]] = {}
        self._interactions: dict[str, Interaction] = {}
        self._policies: dict[str, MerchantPolicy] = {}
        self._idempotency: dict[str, str] = {}
        self._payment_links: dict[str, dict] = {}

    def next_order_id(self) -> str:
        """Return the next sequential order id starting at RS-1001."""
        with self._lock:
            self._counter += 1
            return f"RS-{self._counter}"

    def bump_counter(self, at_least: int) -> None:
        """Ensure the order id counter is at least at_least."""
        with self._lock:
            if at_least > self._counter:
                self._counter = at_least

    def get_order(self, order_id: str) -> Order | None:
        """Return a deep copy of the order, or None if missing."""
        with self._lock:
            order = self._orders.get(order_id)
            return order.model_copy(deep=True) if order is not None else None

    def list_orders(
        self,
        state: str | None = None,
        band: str | None = None,
        limit: int = 50,
    ) -> list[Order]:
        """List orders matching optional filters, sorted newest created_at first."""
        with self._lock:
            orders = list(self._orders.values())
            if state:
                orders = [o for o in orders if o.state == state]
            if band:
                orders = [o for o in orders if o.risk is not None and o.risk.band == band]
            orders.sort(key=lambda o: o.created_at, reverse=True)
            return [o.model_copy(deep=True) for o in orders[:limit]]

    def save_order(self, order: Order) -> None:
        """Store a deep copy of the order."""
        with self._lock:
            self._orders[order.order_id] = order.model_copy(deep=True)

    def append_event(self, event: TimelineEvent) -> None:
        """Append a deep copy of the timeline event."""
        with self._lock:
            self._events.setdefault(event.order_id, []).append(event.model_copy(deep=True))

    def list_events(self, order_id: str) -> list[TimelineEvent]:
        """Return timeline events for order_id sorted oldest ts first."""
        with self._lock:
            events = list(self._events.get(order_id, []))
            events.sort(key=lambda e: e.ts)
            return [e.model_copy(deep=True) for e in events]

    def save_interaction(self, interaction: Interaction) -> None:
        """Store a deep copy of the interaction."""
        with self._lock:
            self._interactions[interaction.interaction_id] = interaction.model_copy(deep=True)

    def get_interaction(self, interaction_id: str) -> Interaction | None:
        """Return a deep copy of the interaction, or None if missing."""
        with self._lock:
            interaction = self._interactions.get(interaction_id)
            return interaction.model_copy(deep=True) if interaction is not None else None

    def list_interactions(self, order_id: str) -> list[Interaction]:
        """Return all interactions for order_id sorted by started_at."""
        with self._lock:
            items = [i for i in self._interactions.values() if i.order_id == order_id]
            items.sort(key=lambda i: i.started_at)
            return [i.model_copy(deep=True) for i in items]

    def get_policy(self, merchant_id: str) -> MerchantPolicy | None:
        """Return a deep copy of the merchant policy, or None if missing."""
        with self._lock:
            policy = self._policies.get(merchant_id)
            return policy.model_copy(deep=True) if policy is not None else None

    def save_policy(self, policy: MerchantPolicy) -> None:
        """Store a deep copy of the merchant policy."""
        with self._lock:
            self._policies[policy.merchant_id] = policy.model_copy(deep=True)

    def check_and_mark_idempotent(self, event_id: str, kind: str) -> bool:
        """Return True and record event_id on first sight; False if already seen."""
        with self._lock:
            if event_id in self._idempotency:
                return False
            self._idempotency[event_id] = kind
            return True

    def save_payment_link(self, link: dict) -> None:
        """Store a deep copy of the payment link dict keyed by link_id."""
        with self._lock:
            self._payment_links[link["link_id"]] = copy.deepcopy(link)

    def get_payment_link(self, link_id: str) -> dict | None:
        """Return a deep copy of the payment link dict, or None if missing."""
        with self._lock:
            link = self._payment_links.get(link_id)
            return copy.deepcopy(link) if link is not None else None

    def reset_all(self) -> None:
        """Clear all operational state while keeping merchant policies intact."""
        with self._lock:
            self._counter = 1000
            self._orders.clear()
            self._events.clear()
            self._interactions.clear()
            self._idempotency.clear()
            self._payment_links.clear()
