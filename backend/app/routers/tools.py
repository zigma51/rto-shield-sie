# OWNER: A
"""Typed agent tool execution endpoint."""
from fastapi import APIRouter

from app.models import Channel, ToolCallRequest, ToolResult
from app.repo import get_repo
from app.tools import executor

router = APIRouter()


@router.post("/api/tools/{tool_name}", response_model=ToolResult)
def call_tool(tool_name: str, req: ToolCallRequest) -> ToolResult:
    """Invoke a named backend tool through tools/executor.py."""
    repo = get_repo()
    channel: Channel = "VOICE"
    if req.interaction_id:
        interaction = repo.get_interaction(req.interaction_id)
        if interaction is not None:
            channel = interaction.channel
    return executor.execute(
        repo=repo,
        order_id=req.order_id,
        interaction_id=req.interaction_id,
        tool_name=tool_name,
        args=req.args,
        channel=channel,
    )
