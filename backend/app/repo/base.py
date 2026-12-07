# OWNER: A
"""Abstract repository interface for RTO Shield AI."""
from abc import ABC, abstractmethod

from app.models import Interaction, MerchantPolicy, Order, TimelineEvent


class Repo(ABC):
    """Persistence contract implemented by MemoryRepo and FirestoreRepo."""

    @abstractmethod
    def next_order_id(self) -> str:
        """Return the next sequential order id (e.g. RS-1001)."""

    @abstractmethod
    def bump_counter(self, at_least: int) -> None:
        """Ensure the order id counter is at least at_least."""

    @abstractmethod
    def get_order(self, order_id: str) -> Order | None:
        """Fetch an order by id, or None if not found."""

    @abstractmethod
    def list_orders(
        self,
        state: str | None = None,
        band: str | None = None,
        limit: int = 50,
    ) -> list[Order]:
        """List orders filtered by optional state and risk band, newest created_at first."""

    @abstractmethod
    def save_order(self, order: Order) -> None:
        """Create or overwrite an order record."""

    @abstractmethod
    def append_event(self, event: TimelineEvent) -> None:
        """Append an immutable timeline event for an order."""

    @abstractmethod
    def list_events(self, order_id: str) -> list[TimelineEvent]:
        """List timeline events for an order, oldest ts first."""

    @abstractmethod
    def save_interaction(self, interaction: Interaction) -> None:
        """Create or update an interaction record."""

    @abstractmethod
    def get_interaction(self, interaction_id: str) -> Interaction | None:
        """Fetch an interaction by id, or None if not found."""

    @abstractmethod
    def list_interactions(self, order_id: str) -> list[Interaction]:
        """List interactions for an order."""

    @abstractmethod
    def get_policy(self, merchant_id: str) -> MerchantPolicy | None:
        """Fetch a merchant policy by merchant_id, or None if missing."""

    @abstractmethod
    def save_policy(self, policy: MerchantPolicy) -> None:
        """Create or overwrite a merchant policy."""

    @abstractmethod
    def check_and_mark_idempotent(self, event_id: str, kind: str) -> bool:
        """Return True on first sight and record event_id; return False if already seen."""

    @abstractmethod
    def save_payment_link(self, link: dict) -> None:
        """Store or update a simulated payment link record."""

    @abstractmethod
    def get_payment_link(self, link_id: str) -> dict | None:
        """Fetch a payment link record by link_id, or None if missing."""

    @abstractmethod
    def reset_all(self) -> None:
        """Wipe orders, events, interactions, idempotency, payment links, and counter (keep policies)."""
