# OWNER: B
"""Address parsing and completeness analysis endpoint."""
from fastapi import APIRouter

from app.models import Address, AddressAnalyzeRequest
from app.services import address

router = APIRouter()


@router.post("/api/address/analyze", response_model=Address)
def analyze_address(req: AddressAnalyzeRequest) -> Address:
    """Parse and score an Indian delivery address."""
    return address.analyze(req.raw, req.city, req.pincode)
