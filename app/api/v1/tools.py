from __future__ import annotations
from fastapi import APIRouter, HTTPException

from app.agent.tools import ALL_TOOLS
from app.api.schemas import ToolCallRequest, ToolCallResponse, ToolInfo

router = APIRouter(prefix="/tools", tags=["tools"])

_TOOL_MAP = {t.name: t for t in ALL_TOOLS}


@router.get("", response_model=list[ToolInfo])
def list_tools() -> list[ToolInfo]:
    return [
        ToolInfo(name=t.name, description=(t.description or "").strip()[:500], kind="langchain")
        for t in ALL_TOOLS
    ]


@router.post("/{tool_name}/call", response_model=ToolCallResponse)
def call_tool(tool_name: str, req: ToolCallRequest) -> ToolCallResponse:
    tool = _TOOL_MAP.get(tool_name)
    if tool is None:
        raise HTTPException(status_code=404, detail=f"tool not found: {tool_name}")
    try:
        result = tool.invoke(req.args)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
    return ToolCallResponse(tool=tool_name, output=str(result))
