# OWNER: A
"""Firestore repository implementation backed by Google Cloud Firestore (Native mode)."""
from collections.abc import Iterable

from google.cloud import firestore

from app.config import get_settings
from app.models import Interaction, MerchantPolicy, Order, TimelineEvent
from app.repo.base import Repo
from app.services.timeline import now_iso

_DELETE_BATCH_SIZE = 400
_COUNTER_START = 1000


class FirestoreRepo(Repo):
    """Firestore-backed repository implementing the Repo persistence contract."""

    def __init__(self) -> None:
        """Initialise the Firestore client for the configured GCP project."""
        settings = get_settings()
        self._client = firestore.Client(project=settings.gcp_project or None)

    def next_order_id(self) -> str:
        """Atomically increment counters/orders and return RS-<value>."""
        counter_ref = self._client.collection("counters").document("orders")
        transaction = self._client.transaction()

        @firestore.transactional
        def _increment(tx: firestore.Transaction) -> int:
            snap = counter_ref.get(transaction=tx)
            data = snap.to_dict() if snap.exists else None
            current = int(data.get("value", _COUNTER_START)) if data else _COUNTER_START
            nxt = current + 1
            tx.set(counter_ref, {"value": nxt})
            return nxt

        return f"RS-{_increment(transaction)}"

    def bump_counter(self, at_least: int) -> None:
        """Atomically raise counters/orders value to at least at_least."""
        counter_ref = self._client.collection("counters").document("orders")
        transaction = self._client.transaction()

        @firestore.transactional
        def _bump(tx: firestore.Transaction) -> None:
            snap = counter_ref.get(transaction=tx)
            data = snap.to_dict() if snap.exists else None
            current = int(data.get("value", _COUNTER_START)) if data else _COUNTER_START
            tx.set(counter_ref, {"value": max(current, at_least)})

        _bump(transaction)

    def get_order(self, order_id: str) -> Order | None:
        """Fetch an order document by order_id, or None if missing."""
        snap = self._client.collection("orders").document(order_id).get()
        if not snap.exists:
            return None
        return Order.model_validate(snap.to_dict())

    def list_orders(
        self,
        state: str | None = None,
        band: str | None = None,
        limit: int = 50,
    ) -> list[Order]:
        """List orders with optional state/band filters, newest created_at first."""
        query = self._client.collection("orders")
        if state:
            query = query.where(filter=firestore.FieldFilter("state", "==", state))
            orders = [Order.model_validate(doc.to_dict()) for doc in query.stream()]
            orders.sort(key=lambda o: o.created_at, reverse=True)
        else:
            query = query.order_by("created_at", direction=firestore.Query.DESCENDING)
            fetch_limit = limit * 3 if band else limit
            query = query.limit(fetch_limit)
            orders = [Order.model_validate(doc.to_dict()) for doc in query.stream()]
        if band:
            orders = [o for o in orders if o.risk is not None and o.risk.band == band]
        return orders[:limit]

    def save_order(self, order: Order) -> None:
        """Create or overwrite an order document."""
        self._client.collection("orders").document(order.order_id).set(
            order.model_dump(mode="json")
        )

    def append_event(self, event: TimelineEvent) -> None:
        """Write a timeline event under orders/{order_id}/events/{event_id}."""
        (
            self._client.collection("orders")
            .document(event.order_id)
            .collection("events")
            .document(event.event_id)
            .set(event.model_dump(mode="json"))
        )

    def list_events(self, order_id: str) -> list[TimelineEvent]:
        """List timeline events for an order, oldest ts first."""
        query = (
            self._client.collection("orders")
            .document(order_id)
            .collection("events")
            .order_by("ts", direction=firestore.Query.ASCENDING)
        )
        return [TimelineEvent.model_validate(doc.to_dict()) for doc in query.stream()]

    def save_interaction(self, interaction: Interaction) -> None:
        """Save an interaction under orders/{order_id}/interactions and top-level lookup index."""
        (
            self._client.collection("orders")
            .document(interaction.order_id)
            .collection("interactions")
            .document(interaction.interaction_id)
            .set(interaction.model_dump(mode="json"))
        )
        self._client.collection("interactions").document(interaction.interaction_id).set(
            {"order_id": interaction.order_id}
        )

    def get_interaction(self, interaction_id: str) -> Interaction | None:
        """Fetch an interaction by id using the top-level interactions index."""
        index_snap = self._client.collection("interactions").document(interaction_id).get()
        if not index_snap.exists:
            return None
        index_data = index_snap.to_dict() or {}
        order_id = index_data.get("order_id")
        if not order_id:
            return None
        snap = (
            self._client.collection("orders")
            .document(order_id)
            .collection("interactions")
            .document(interaction_id)
            .get()
        )
        if not snap.exists:
            return None
        return Interaction.model_validate(snap.to_dict())

    def list_interactions(self, order_id: str) -> list[Interaction]:
        """List interactions for an order sorted by started_at ascending."""
        query = (
            self._client.collection("orders")
            .document(order_id)
            .collection("interactions")
            .order_by("started_at", direction=firestore.Query.ASCENDING)
        )
        return [Interaction.model_validate(doc.to_dict()) for doc in query.stream()]

    def get_policy(self, merchant_id: str) -> MerchantPolicy | None:
        """Fetch a merchant policy from merchants/{merchant_id}."""
        snap = self._client.collection("merchants").document(merchant_id).get()
        if not snap.exists:
            return None
        return MerchantPolicy.model_validate(snap.to_dict())

    def save_policy(self, policy: MerchantPolicy) -> None:
        """Create or overwrite a merchant policy in merchants/{merchant_id}."""
        self._client.collection("merchants").document(policy.merchant_id).set(
            policy.model_dump(mode="json")
        )

    def check_and_mark_idempotent(self, event_id: str, kind: str) -> bool:
        """Transactionally record event_id in idempotency/; return False if already present."""
        doc_ref = self._client.collection("idempotency").document(event_id)
        transaction = self._client.transaction()

        @firestore.transactional
        def _mark(tx: firestore.Transaction) -> bool:
            snap = doc_ref.get(transaction=tx)
            if snap.exists:
                return False
            tx.create(doc_ref, {"kind": kind, "received_at": now_iso()})
            return True

        return _mark(transaction)

    def save_payment_link(self, link: dict) -> None:
        """Save a payment link record in payment_links/{link_id}."""
        self._client.collection("payment_links").document(link["link_id"]).set(dict(link))

    def get_payment_link(self, link_id: str) -> dict | None:
        """Fetch a payment link record by link_id, or None if missing."""
        snap = self._client.collection("payment_links").document(link_id).get()
        if not snap.exists:
            return None
        return snap.to_dict()

    def _delete_refs_in_batches(self, refs: Iterable[firestore.DocumentReference]) -> None:
        """Delete document references in WriteBatch chunks of 400."""
        batch = self._client.batch()
        count = 0
        for ref in refs:
            batch.delete(ref)
            count += 1
            if count >= _DELETE_BATCH_SIZE:
                batch.commit()
                batch = self._client.batch()
                count = 0
        if count > 0:
            batch.commit()

    def reset_all(self) -> None:
        """Delete orders (with subcollections), interactions, idempotency, payment_links, and counter."""
        refs: list[firestore.DocumentReference] = []
        for order_ref in self._client.collection("orders").list_documents():
            for subcollection in order_ref.collections():
                refs.extend(subcollection.list_documents())
            refs.append(order_ref)

        for collection_name in ("interactions", "idempotency", "payment_links"):
            refs.extend(self._client.collection(collection_name).list_documents())

        refs.append(self._client.collection("counters").document("orders"))
        self._delete_refs_in_batches(refs)
