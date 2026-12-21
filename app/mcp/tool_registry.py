from __future__ import annotations
from typing import Any, Callable

from app.mcp.server import mcp


class MCPToolRegistry:
    """MCP Tool 注册表（只读视图，实际注册在 MCPServer 实例上）。"""

    async def list(self) -> list[dict[str, Any]]:
        tools = await mcp.list_tools()
        return [
            {"name": t.name, "description": t.description or "", "kind": "mcp-tool"}
            for t in tools
        ]

    async def call(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        return await mcp.call_tool(name, arguments or {})


class MCPResourceRegistry:
    """MCP Resource 注册表 —— 2 个模板资源。"""

    async def list(self) -> list[dict[str, Any]]:
        templates = await mcp.list_resource_templates()
        resources = await mcp.list_resources()
        items = [
            {"uri_template": t.uri_template, "name": t.name, "description": t.description or ""}
            for t in templates
        ]
        items.extend(
            {"uri": r.uri, "name": r.name, "description": r.description or ""}
            for r in resources
        )
        return items

    async def read(self, uri: str) -> Any:
        return await mcp.read_resource(uri)


class MCPPromptRegistry:
    """MCP Prompt 注册表 —— 纳排条件解析 Prompt。"""

    async def list(self) -> list[dict[str, Any]]:
        prompts = await mcp.list_prompts()
        return [
            {"name": p.name, "description": p.description or ""}
            for p in prompts
        ]

    async def get(self, name: str, arguments: dict[str, Any] | None = None) -> Any:
        return await mcp.get_prompt(name, arguments or {})


def register_tool(func: Callable) -> Callable:
    """动态注册 MCP Tool 的辅助函数。"""
    return mcp.add_tool(func)


def register_resource(uri: str, **kwargs: Any) -> Callable:
    return mcp.resource(uri, **kwargs)


def register_prompt(name: str | None = None, **kwargs: Any) -> Callable:
    return mcp.prompt(name=name, **kwargs)


tool_registry = MCPToolRegistry()
resource_registry = MCPResourceRegistry()
prompt_registry = MCPPromptRegistry()
