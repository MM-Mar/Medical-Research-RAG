from __future__ import annotations

import time
from typing import Any

from app.agent.trace.execution_trace import get_trace_store, new_trace
from app.infra.logger import logger
from app.rag.service.stream_pipeline import AGENT_NODE_NAMES, RAG_NODE_NAMES

# 一次 RAG 查询在图里经过的节点（按执行顺序）
_RAG_PIPELINE_NODES = [
    "normalize_and_classify",
    "guard_check",
    "rewrite_query",
    "retrieve_channels",
    "fuse_and_rerank",
    "generate_answer",
]


def record_rag_trace(
    question: str,
    result: dict[str, Any],
    thread_id: str | None = None,
    user_id: str | None = None,
    latency_ms: float | None = None,
) -> dict[str, Any]:
    """把一次 RAG 查询的执行路径落到本地 Trace 存储（LangSmith 不可用时的 Phase 1 探针）。

    记录：run_id / thread_id / 查询 / 各节点执行路径 / guard 决策 / 证据数 / 引用数 / 延迟。
    """
    trace = new_trace(thread_id=thread_id, user_id=user_id)
    trace.record("rag.query", node="query", question=question[:120])

    guard = result.get("guard_result")
    decision = getattr(guard, "decision", "pass") if guard is not None else "pass"
    if decision != "pass":
        trace.record("rag.deny", node="guard_check", decision=decision)
    else:
        for node in _RAG_PIPELINE_NODES:
            trace.record(node, node=node)

    reranked = result.get("reranked_chunks", []) or []
    citations = result.get("citations", []) or []
    trace.record(
        "rag.finish",
        node="answer",
        guard_decision=decision,
        evidence_count=len(reranked),
        citation_count=len(citations),
        latency_ms=round(latency_ms, 2) if latency_ms is not None else None,
    )
    trace.attributes.update(
        {
            "question": question[:200],
            "guard_decision": decision,
            "answer_length": len(result.get("answer", "") or ""),
        }
    )
    logger.debug(f"[trace] recorded rag trace run_id={trace.run_id} guard={decision}")
    return trace.to_dict()


def list_traces(limit: int = 20) -> list[dict[str, Any]]:
    """列出最近执行轨迹（本地存储；LangSmith 开启时同时返回其状态）。"""
    store = get_trace_store()
    traces = store.list_recent(limit)
    return [t.to_dict() for t in traces]


def get_trace(run_id: str) -> dict[str, Any] | None:
    """按 run_id 查询单条轨迹（不存在返回 None）。"""
    trace = get_trace_store().get(run_id)
    return trace.to_dict() if trace is not None else None


def clear_traces() -> None:
    get_trace_store().clear()


__all__ = ["AGENT_NODE_NAMES", "RAG_NODE_NAMES", "clear_traces", "get_trace", "list_traces", "record_rag_trace"]
