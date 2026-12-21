from __future__ import annotations
from typing import Any

from app.core.entities import ChatMessage, ChatRole


class ConversationMemoryStore:
    """会话记忆存储 —— 对标 Java ConversationMemoryStore（Jdbc 实现的内存版）。

    按 conversation_id 保存消息，支持最近 N 条加载；可替换为数据库/Redis 实现。
    """

    def __init__(self, max_history: int = 20) -> None:
        self.max_history = max_history
        self._history: dict[str, list[ChatMessage]] = {}

    def load_history(self, conversation_id: str, user_id: str | None = None) -> list[ChatMessage]:
        if not conversation_id:
            return []
        messages = self._history.get(conversation_id, [])
        return list(messages[-self.max_history :])

    def append(self, conversation_id: str, user_id: str | None, message: ChatMessage) -> str:
        if not conversation_id:
            return ""
        self._history.setdefault(conversation_id, []).append(message)
        return f"{conversation_id}:{len(self._history[conversation_id])}"

    def clear(self, conversation_id: str | None = None) -> None:
        if conversation_id is None:
            self._history.clear()
        else:
            self._history.pop(conversation_id, None)


class ConversationMemorySummaryService:
    """对话摘要服务 —— 对标 Java ConversationMemorySummaryService。

    当历史消息超过阈值时，用 LLM 压缩为摘要；无 LLM 时退化为截断拼接。
    """

    def __init__(self, trigger_turns: int = 6, llm: Any | None = None) -> None:
        self.trigger_turns = trigger_turns
        self._llm = llm
        self._summaries: dict[str, str] = {}

    def load_latest_summary(self, conversation_id: str, user_id: str | None = None) -> str | None:
        return self._summaries.get(conversation_id)

    def compress_if_needed(
        self,
        conversation_id: str,
        user_id: str | None,
        history: list[ChatMessage],
    ) -> str | None:
        turns = len(history)
        if turns < self.trigger_turns:
            return self.load_latest_summary(conversation_id, user_id)

        transcript = "\n".join(
            f"{m.role.value}: {m.content}" for m in history if m.content
        )
        summary = self._summarize(transcript)
        if summary:
            self._summaries[conversation_id] = summary
        return summary

    def _summarize(self, transcript: str) -> str:
        if self._llm is not None:
            try:
                return self._llm.invoke_prompt(
                    system="你是对话摘要助手，请用简洁中文总结以下医学问答对话的要点。",
                    user=transcript[:4000],
                )
            except Exception:
                pass
        return transcript[-500:]


class ConversationMemoryService:
    """会话记忆服务门面 —— 对标 Java DefaultConversationMemoryService。"""

    def __init__(
        self,
        store: ConversationMemoryStore | None = None,
        summary_service: ConversationMemorySummaryService | None = None,
    ) -> None:
        self.store = store or ConversationMemoryStore()
        self.summary_service = summary_service or ConversationMemorySummaryService()

    def load(self, conversation_id: str, user_id: str | None = None) -> list[ChatMessage]:
        """加载摘要 + 历史消息，摘要作为 system 消息置顶。"""
        if not conversation_id:
            return []
        history = self.store.load_history(conversation_id, user_id)
        summary = self.summary_service.compress_if_needed(conversation_id, user_id, history)
        result: list[ChatMessage] = []
        if summary:
            result.append(
                ChatMessage(role=ChatRole.SYSTEM, content=f"[历史对话摘要] {summary}")
            )
        result.extend(history)
        return result

    def append(self, conversation_id: str, user_id: str | None, message: ChatMessage) -> str:
        return self.store.append(conversation_id, user_id, message)

    def append_turn(
        self,
        conversation_id: str,
        user_id: str | None,
        question: str,
        answer: str,
    ) -> None:
        self.append(conversation_id, user_id, ChatMessage(role=ChatRole.USER, content=question))
        self.append(conversation_id, user_id, ChatMessage(role=ChatRole.ASSISTANT, content=answer))

    def clear(self, conversation_id: str | None = None) -> None:
        self.store.clear(conversation_id)


_memory_service: ConversationMemoryService | None = None


def get_memory_service() -> ConversationMemoryService:
    global _memory_service
    if _memory_service is None:
        _memory_service = ConversationMemoryService()
    return _memory_service
