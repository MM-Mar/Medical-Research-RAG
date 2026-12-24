from __future__ import annotations
import json
from dataclasses import dataclass, field
from typing import Any

from app.infra.logger import logger


@dataclass
class TraceSpan:
    name: str
    node: str | None = None
    start_ts: float = 0.0
    end_ts: float | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    @property
    def latency_ms(self) -> float | None:
        if self.end_ts is None:
            return None
        return (self.end_ts - self.start_ts) * 1000

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "node": self.node,
            "start_ts": self.start_ts,
            "end_ts": self.end_ts,
            "latency_ms": round(self.latency_ms, 2) if self.latency_ms is not None else None,
            "attributes": self.attributes,
            "error": self.error,
        }


class AgentTrace:
    """Agent 执行轨迹 —— 对标 Java AgentRunTracer / RagTraceContext。

    记录 run_id、每个节点的 span、轮次计数与执行路径。
    """

    def __init__(self, run_id: str, thread_id: str | None = None, user_id: str | None = None) -> None:
        self.run_id = run_id
        self.thread_id = thread_id
        self.user_id = user_id
        self.spans: list[TraceSpan] = []
        self.rounds: int = 0
        self.path: list[str] = []
        self.attributes: dict[str, Any] = {}

    def start_span(self, name: str, node: str | None = None, **attributes: Any) -> TraceSpan:
        import time

        span = TraceSpan(name=name, node=node, start_ts=time.time(), attributes=attributes)
        self.spans.append(span)
        self.path.append(name)
        return span

    def end_span(self, span: TraceSpan, error: str | None = None, **attributes: Any) -> None:
        import time

        span.end_ts = time.time()
        span.error = error
        span.attributes.update(attributes)

    def record(self, name: str, node: str | None = None, **attributes: Any) -> None:
        span = self.start_span(name, node, **attributes)
        self.end_span(span)

    def next_round(self) -> int:
        self.rounds += 1
        return self.rounds

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "thread_id": self.thread_id,
            "user_id": self.user_id,
            "rounds": self.rounds,
            "path": list(self.path),
            "spans": [s.to_dict() for s in self.spans],
            "attributes": dict(self.attributes),
        }


class AgentTraceStore:
    """Trace 内存存储（可按需替换为数据库 / LangSmith）。"""

    def __init__(self, max_traces: int = 200) -> None:
        self.max_traces = max_traces
        self._traces: list[AgentTrace] = []

    def add(self, trace: AgentTrace) -> None:
        self._traces.append(trace)
        if len(self._traces) > self.max_traces:
            self._traces = self._traces[-self.max_traces :]

    def list_recent(self, limit: int = 20) -> list[AgentTrace]:
        return list(self._traces[-limit:])

    def get(self, run_id: str) -> AgentTrace | None:
        for trace in reversed(self._traces):
            if trace.run_id == run_id:
                return trace
        return None

    def clear(self) -> None:
        self._traces.clear()


_trace_store: AgentTraceStore | None = None


def get_trace_store() -> AgentTraceStore:
    global _trace_store
    if _trace_store is None:
        _trace_store = AgentTraceStore()
    return _trace_store


def new_trace(thread_id: str | None = None, user_id: str | None = None) -> AgentTrace:
    import uuid

    trace = AgentTrace(run_id=uuid.uuid4().hex, thread_id=thread_id, user_id=user_id)
    get_trace_store().add(trace)
    logger.debug(f"[trace] new run {trace.run_id}")
    return trace
