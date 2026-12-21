from __future__ import annotations
import json
from typing import Any

from app.core.entities import GuardResult


class FakeRagGraph:
    """模拟 RAG 图，按问题返回固定事件，用于 API 层测试（不调用真实 LLM）。"""

    def __init__(self, events: list[dict[str, Any]], final: dict[str, Any] | None = None) -> None:
        self._events = events
        self._final = final or {}

    async def astream_events(self, state: dict, config: dict, version: str = "v2"):
        for e in self._events:
            yield e

    async def aget_state(self, config: dict):
        class _Snap:
            values = self._final

        return _Snap()


class FakeRagService:
    def __init__(self, answer: str = "测试答案", guard: GuardResult | None = None) -> None:
        self.answer = answer
        self.guard = guard or GuardResult(decision="pass")
        self.graph = FakeRagGraph(
            events=[
                {
                    "event": "on_chain_start",
                    "name": "normalize_and_classify",
                    "data": {},
                    "metadata": {"langgraph_node": "normalize_and_classify"},
                },
                {
                    "event": "on_chain_end",
                    "name": "normalize_and_classify",
                    "data": {"output": {"normalized_question": "帕金森", "resolved_terms": []}},
                    "metadata": {"langgraph_node": "normalize_and_classify"},
                },
                {
                    "event": "on_chain_end",
                    "name": "MedicalResearchRAG",
                    "data": {
                        "output": {
                            "answer": answer,
                            "citations": [{"index": 1, "source_display": "doc"}],
                            "guard_result": self.guard,
                            "thread_id": "t",
                        }
                    },
                    "metadata": {},
                },
            ],
            final={
                "answer": answer,
                "citations": [{"index": 1, "source_display": "doc"}],
                "guard_result": self.guard,
            },
        )

    def query(self, question: str, thread_id: str | None = None, user_id: str | None = None) -> dict:
        return {
            "answer": self.answer,
            "citations": [{"index": 1, "source_display": "doc"}],
            "guard_result": self.guard,
        }

    async def aquery(
        self, question: str, thread_id: str | None = None, user_id: str | None = None
    ) -> dict:
        return self.query(question, thread_id, user_id)


def parse_sse(raw: str) -> list[tuple[str | None, str]]:
    """解析 SSE 文本为 [(event, data_str)]。"""
    out: list[tuple[str | None, str]] = []
    for block in raw.replace("\r\n", "\n").split("\n\n"):
        if not block.strip():
            continue
        event = None
        data_lines: list[str] = []
        for line in block.split("\n"):
            if line.startswith("event:"):
                event = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].lstrip())
        if event is not None:
            out.append((event, "\n".join(data_lines)))
    return out


def make_events(final_state: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        {
            "event": "on_chain_end",
            "name": "MedicalResearchRAG",
            "data": {"output": final_state},
            "metadata": {},
        }
    ]


__all__ = ["FakeRagGraph", "FakeRagService", "parse_sse", "make_events", "json"]
