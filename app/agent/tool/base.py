from __future__ import annotations
from typing import Any, Callable

from app.agent.skill import get_skill_registry
from app.agent.tool import get_tool_registry
from app.infra.logger import logger


class AgentToolBase:
    """AgentTool 抽象基类 —— 对标 Java AgentTool。"""

    name: str = ""
    description: str = ""
    read_only: bool = True

    async def execute(self, **kwargs: Any) -> Any:
        raise NotImplementedError


class ToolInvoker:
    """工具调用器：执行前检查技能遮蔽（未加载技能的工具拒绝调用）。"""

    def __init__(self, trace: Any | None = None) -> None:
        self.trace = trace
        self.registry = get_tool_registry()

    def invoke(self, tool_name: str, args: dict[str, Any], loaded_skills: set[str] | None = None) -> Any:
        masked = get_skill_registry().masked_tools(loaded_skills or set())
        if tool_name in masked:
            raise PermissionError(
                f"工具 {tool_name} 需要先加载技能 {masked[tool_name]}"
            )
        tool = self.registry.get(tool_name)
        if tool is None:
            raise KeyError(f"tool not found: {tool_name}")
        span = None
        if self.trace is not None:
            span = self.trace.start_span(f"tool:{tool_name}", node=tool_name)
        try:
            result = tool.invoke(args) if hasattr(tool, "invoke") else tool(**args)
            if self.trace is not None and span is not None:
                self.trace.end_span(span)
            return result
        except Exception as e:
            if self.trace is not None and span is not None:
                self.trace.end_span(span, error=str(e))
            logger.warning(f"tool {tool_name} failed: {e}")
            raise
