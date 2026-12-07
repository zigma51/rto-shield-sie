# OWNER: A
"""Repository selection."""
from functools import lru_cache

from app.config import get_settings
from app.repo.base import Repo


@lru_cache
def get_repo() -> Repo:
    """Return the singleton repository for the configured backend."""
    if get_settings().repo_backend == "firestore":
        from app.repo.firestore_repo import FirestoreRepo

        return FirestoreRepo()
    from app.repo.memory_repo import MemoryRepo

    return MemoryRepo()
