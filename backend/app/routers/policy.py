# OWNER: A
"""Merchant policy read and update endpoints."""
from fastapi import APIRouter, HTTPException

from app.models import MerchantPolicy
from app.repo import get_repo

router = APIRouter()


@router.get("/api/policy/{merchant_id}", response_model=MerchantPolicy)
def get_policy(merchant_id: str) -> MerchantPolicy:
    """Fetch a merchant's policy configuration."""
    repo = get_repo()
    policy = repo.get_policy(merchant_id)
    if policy is None:
        raise HTTPException(status_code=404, detail="Policy not found")
    return policy


@router.put("/api/policy/{merchant_id}", response_model=MerchantPolicy)
def put_policy(merchant_id: str, policy: MerchantPolicy) -> MerchantPolicy:
    """Save a merchant's policy configuration."""
    repo = get_repo()
    updated = policy.model_copy(update={"merchant_id": merchant_id})
    repo.save_policy(updated)
    return updated
