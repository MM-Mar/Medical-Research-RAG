from __future__ import annotations
from typing import Any

from app.core.entities import ChatMessage, ChatRole
from app.rag.memory.conversation_memory import (
    ConversationMemorySummaryService as _SummaryService,
)


class SummaryService(_SummaryService):
    """持久化摘要服务别名 —— 对标 Java ConversationMemorySummaryService。"""

    def build_system_message(self, summary: str | None) -> ChatMessage | None:
        if not summary:
            return None
        return ChatMessage(role=ChatRole.SYSTEM, content=f"[历史对话摘要] {summary.strip()}")


class EntityMemory:
    """实体记忆 —— 记录会话中归一化出的医学实体（disease/gene/drug...）。"""

    def __init__(self) -> None:
        self._entities: dict[str, dict[str, Any]] = {}

    def remember(self, conversation_id: str, term: Any) -> None:
        if not conversation_id:
            return
        key = getattr(term, "standard", None) or str(term)
        entity_type = getattr(term, "entity_type", "unknown")
        self._entities.setdefault(conversation_id, {})[key] = {
            "standard": key,
            "entity_type": entity_type,
            "alias": getattr(term, "alias", key),
        }

    def recall(self, conversation_id: str) -> list[dict[str, Any]]:
        return list(self._entities.get(conversation_id, {}).values())

    def clear(self, conversation_id: str | None = None) -> None:
        if conversation_id is None:
            self._entities.clear()
        else:
            self._entities.pop(conversation_id, None)


_entity_memory: EntityMemory | None = None


def get_entity_memory() -> EntityMemory:
    global _entity_memory
    if _entity_memory is None:
        _entity_memory = EntityMemory()
    return _entity_memory
