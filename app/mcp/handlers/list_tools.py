from __future__ import annotations
from typing import Any

from app.mcp.tool_registry import tool_registry


async def handle_list_tools() -> list[dict[str, Any]]:
    return await tool_registry.list()


async def handle_call_tool(name: str, arguments: dict[str, Any] | None = None) -> Any:
    return await tool_registry.call(name, arguments)
