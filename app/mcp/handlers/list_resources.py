from __future__ import annotations
from typing import Any

from app.mcp.tool_registry import resource_registry


async def handle_list_resources() -> list[dict[str, Any]]:
    return await resource_registry.list()


async def handle_read_resource(uri: str) -> Any:
    return await resource_registry.read(uri)
