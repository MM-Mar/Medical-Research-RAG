from __future__ import annotations
from fastapi import APIRouter
from fastapi.responses import JSONResponse

from app.infra.logger import logger

router = APIRouter(tags=["mcp"])


def build_mcp_asgi_app():
    """把 MCP 2.x 的 SSE ASGI 应用挂载到 FastAPI 下。"""
    from app.mcp.server import mcp

    return mcp.sse_app()


@router.get("/mcp/info")
async def mcp_info() -> JSONResponse:
    from app.mcp.server import mcp

    try:
        tools = await mcp.list_tools()
        tool_names = [t.name for t in tools]
    except Exception as e:
        logger.warning(f"mcp list_tools failed: {e}")
        tool_names = []
    return JSONResponse({
        "name": "MedicalResearchRAG",
        "transport": "sse",
        "sse_endpoint": "/mcp/sse",
        "message_endpoint": "/mcp/messages/",
        "tools": tool_names,
    })
