from __future__ import annotations

import pytest


@pytest.mark.asyncio
async def test_mcp_tool_registry_lists_and_calls():
    from app.mcp.tool_registry import tool_registry

    tools = await tool_registry.list()
    names = [t["name"] for t in tools]
    assert "query_medical_knowledge" in names
    assert "check_medical_guard" in names

    result = await tool_registry.call("check_medical_guard", {"question": "帕金森的剂量是多少"})
    text = str(result)
    assert "high_risk" in text


@pytest.mark.asyncio
async def test_mcp_resource_registry():
    from app.mcp.tool_registry import resource_registry

    items = await resource_registry.list()
    templates = [i["uri_template"] for i in items if "uri_template" in i]
    assert "medical://{term}/terms" in templates
    assert "medical://disease/{name}/genetic-links" in templates

    result = await resource_registry.read("medical://PD/terms")
    assert "帕金森" in str(result)


@pytest.mark.asyncio
async def test_mcp_prompt_registry():
    from app.mcp.tool_registry import prompt_registry

    prompts = await prompt_registry.list()
    assert any(p["name"] == "eligibility_criteria_parser" for p in prompts)

    result = await prompt_registry.get(
        "eligibility_criteria_parser", {"raw_text": "年龄 18-75 岁"}
    )
    assert "纳排条件" in str(result)


@pytest.mark.asyncio
async def test_mcp_counts_match_plan():
    """PLAN 要求: 3+ Tool + 2 Resource + 1 Prompt。"""
    from app.mcp.server import mcp

    assert len(await mcp.list_tools()) >= 3
    assert len(await mcp.list_resource_templates()) == 2
    assert len(await mcp.list_prompts()) >= 1


@pytest.mark.asyncio
async def test_mcp_handlers():
    from app.mcp.handlers import (
        handle_list_resources,
        handle_list_tools,
        handle_read_resource,
    )

    assert await handle_list_tools()
    assert await handle_list_resources()
    assert "帕金森" in str(await handle_read_resource("medical://PD/terms"))
