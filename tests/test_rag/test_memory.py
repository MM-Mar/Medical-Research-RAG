from __future__ import annotations

from app.core.entities import ChatMessage, ChatRole, ResolvedTerm
from app.rag.memory import (
    ConversationMemoryService,
    ConversationMemoryStore,
    ConversationMemorySummaryService,
)
from app.rag.memory.summary_service import EntityMemory


def _msg(role, content):
    return ChatMessage(role=role, content=content)


def test_memory_store_max_history():
    store = ConversationMemoryStore(max_history=3)
    for i in range(5):
        store.append("c1", "u1", _msg(ChatRole.USER, f"q{i}"))
    history = store.load_history("c1", "u1")
    assert len(history) == 3
    assert history[-1].content == "q4"


def test_memory_load_attaches_summary_system_message():
    service = ConversationMemoryService()
    for i in range(8):
        service.append("c2", "u1", _msg(ChatRole.USER, f"问题{i}"))
    messages = service.load("c2", "u1")
    assert messages[0].role == ChatRole.SYSTEM
    assert "摘要" in messages[0].content


def test_memory_append_turn():
    service = ConversationMemoryService()
    service.append_turn("c3", "u1", "帕金森症状", "运动症状")
    messages = service.load("c3", "u1")
    roles = [m.role for m in messages]
    assert ChatRole.USER in roles
    assert ChatRole.ASSISTANT in roles


def test_memory_empty_conversation():
    service = ConversationMemoryService()
    assert service.load("", "u1") == []
    assert service.load("missing", "u1") == []


def test_summary_below_threshold_returns_none():
    summary = ConversationMemorySummaryService(trigger_turns=10)
    assert summary.compress_if_needed("c4", "u1", [_msg(ChatRole.USER, "q")]) is None


def test_entity_memory():
    mem = EntityMemory()
    term = ResolvedTerm(
        alias="pd", standard="帕金森", entity_type="disease", source="dictionary", confidence=1.0
    )
    mem.remember("c5", term)
    recalled = mem.recall("c5")
    assert recalled[0]["standard"] == "帕金森"
    mem.clear("c5")
    assert mem.recall("c5") == []
