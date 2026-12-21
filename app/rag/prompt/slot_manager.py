from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any


@dataclass
class AgentPromptSlot:
    """Agent Prompt 槽位 —— 对标 Java AgentPromptSlot。

    不同编排模式（workflow / agent）启用不同槽位，避免把 Agent 人设注入流程模式。
    """

    name: str
    description: str
    groups: list[str] = field(default_factory=list)
    slots: list[str] = field(default_factory=list)
    template_path: str | None = None


WORKFLOW = "workflow"
AGENT = "agent"

SLOTS: dict[str, AgentPromptSlot] = {
    "SYSTEM_CHAT": AgentPromptSlot("SYSTEM_CHAT", "闲聊应答", [WORKFLOW, AGENT], template_path="system_chat"),
    "AGENT_MAIN": AgentPromptSlot("AGENT_MAIN", "Agent 人设", [AGENT], template_path="agent_main"),
    "AGENT_CONTEXT_COMPACTION": AgentPromptSlot(
        "AGENT_CONTEXT_COMPACTION", "上下文压缩", [AGENT], ["{summary_max_chars}"], "context_compaction"
    ),
    "KNOWLEDGE_TOOL_DESCRIPTION": AgentPromptSlot(
        "KNOWLEDGE_TOOL_DESCRIPTION", "知识库工具声明", [AGENT], template_path="knowledge_tool"
    ),
}


class SlotManager:
    """按编排模式解析可用槽位并渲染 —— 对标 Java AgentPromptResolver。"""

    def __init__(self, slots: dict[str, AgentPromptSlot] | None = None) -> None:
        self.slots = slots or SLOTS

    def resolve(self, mode: str) -> list[AgentPromptSlot]:
        return [s for s in self.slots.values() if mode in s.groups]

    def render(self, slot_name: str, mode: str, values: dict[str, Any] | None = None) -> str:
        slot = self.slots.get(slot_name)
        if slot is None or mode not in slot.groups:
            return ""
        from app.rag.prompt.loader import get_prompt_loader

        if not slot.template_path:
            return ""
        try:
            return get_prompt_loader().render(slot.template_path, values or {})
        except FileNotFoundError:
            return ""


_manager: SlotManager | None = None


def get_slot_manager() -> SlotManager:
    global _manager
    if _manager is None:
        _manager = SlotManager()
    return _manager
