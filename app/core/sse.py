from __future__ import annotations

import json
import time
import uuid
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any


@dataclass
class SSEEvent:
    event: str | None = None
    data: str | None = None
    id: str | None = None
    retry: int | None = None

    def format(self) -> str:
        lines: list[str] = []
        if self.id:
            lines.append(f"id: {self.id}")
        if self.event:
            lines.append(f"event: {self.event}")
        if self.data:
            for line in self.data.split("\n"):
                lines.append(f"data: {line}")
        if self.retry is not None:
            lines.append(f"retry: {self.retry}")
        return "\n".join(lines) + "\n\n"


def sse_event(
    event: str,
    data: Any | None = None,
    event_id: str | None = None,
) -> str:
    if data is not None and not isinstance(data, str):
        data = json.dumps(data, ensure_ascii=False, default=str)
    return SSEEvent(event=event, data=data, id=event_id).format()


@dataclass
class TraceNode:
    name: str
    start_ts: float = field(default_factory=time.time)
    end_ts: float | None = None
    input_summary: str | None = None
    output_summary: str | None = None
    error: str | None = None
    children: list["TraceNode"] = field(default_factory=list)

    @property
    def latency_ms(self) -> float | None:
        if self.end_ts is None:
            return None
        return (self.end_ts - self.start_ts) * 1000


@dataclass
class RagTraceContext:
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    thread_id: str | None = None
    user_id: str | None = None
    nodes: list[TraceNode] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)
    ended_at: float | None = None

    def enter(self, name: str, input_summary: str | None = None) -> TraceNode:
        node = TraceNode(name=name, input_summary=input_summary)
        self.nodes.append(node)
        return node

    def exit(self, node: TraceNode, output_summary: str | None = None, error: str | None = None) -> None:
        node.end_ts = time.time()
        node.output_summary = output_summary
        node.error = error
        self.ended_at = time.time()

    def record(self, name: str, input_summary: str | None = None, output_summary: str | None = None) -> None:
        node = self.enter(name, input_summary)
        self.exit(node, output_summary)

    @property
    def total_latency_ms(self) -> float | None:
        if self.ended_at is None:
            return None
        return (self.ended_at - self.started_at) * 1000


_trace_var: ContextVar[RagTraceContext | None] = ContextVar("_rag_trace", default=None)


def get_current_trace() -> RagTraceContext | None:
    return _trace_var.get()


def set_current_trace(trace: RagTraceContext | None) -> None:
    _trace_var.set(trace)