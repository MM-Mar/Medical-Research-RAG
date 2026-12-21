from __future__ import annotations
from typing import Any

from app.agent.skill import AgentSkill, get_skill_registry
from app.agent.tools import ALL_TOOLS
from app.infra.logger import logger


class ToolRegistry:
    """Tool 注册中心 —— 对标 Java ToolRegistry。"""

    def __init__(self) -> None:
        self._tools: dict[str, Any] = {}

    def register(self, tool: Any, name: str | None = None) -> None:
        key = name or getattr(tool, "name", None)
        if not key:
            raise ValueError("tool 缺少 name")
        self._tools[key] = tool

    def register_many(self, tools: list[Any]) -> None:
        for t in tools:
            self.register(t)

    def get(self, name: str) -> Any | None:
        return self._tools.get(name)

    def list_all(self) -> list[Any]:
        return list(self._tools.values())

    def names(self) -> list[str]:
        return list(self._tools.keys())

    def available_tools(self, loaded_skill_codes: set[str] | None = None) -> list[Any]:
        """按已加载技能遮蔽未解锁的工具。"""
        masked = get_skill_registry().masked_tools(loaded_skill_codes or set())
        return [t for name, t in self._tools.items() if name not in masked]


_registry: ToolRegistry | None = None


def get_tool_registry() -> ToolRegistry:
    global _registry
    if _registry is None:
        _registry = ToolRegistry()
        _registry.register_many(ALL_TOOLS)
    return _registry


def register_medical_skill() -> AgentSkill:
    """注册内置医学检索技能手册（解锁 query_medical_knowledge / search_literature）。"""
    skill = AgentSkill(
        skill_code="medical-literature",
        name="医学文献检索",
        description="查询神经退行性疾病文献证据、基因-疾病关联与术语别名",
        content=(
            "1. 先用 get_medical_term_aliases 确认术语标准名\n"
            "2. 用 query_medical_knowledge 检索证据\n"
            "3. 引用必须保留 PMID 或文档名"
        ),
        tool_ids=["query_medical_knowledge", "search_literature", "get_medical_term_aliases"],
    )
    registry = get_skill_registry()
    if registry.find_by_code(skill.skill_code) is None:
        registry.register(skill)
        logger.info("registered builtin skill: medical-literature")
    return skill
