from __future__ import annotations
import json
import time
from typing import Any, AsyncIterator
from app.infra.logger import logger

# RAG 图里真正对用户可见的节点（排除条件边判定函数和根图）
RAG_NODE_NAMES = {
    "normalize_and_classify",
    "guard_check",
    "rewrite_query",
    "retrieve_channels",
    "fuse_and_rerank",
    "generate_answer",
}

AGENT_NODE_NAMES = {
    "coordinator",
    "researcher",
    "critic",
    "finalize",
    "final_direct",
}

# 只有该节点产生的 LLM token 才对外输出（避免泄露意图分类/查询改写等中间思考）
TOKEN_NODE = "generate_answer"


def _sse(event: str, data: Any) -> dict[str, str]:
    """sse-starlette 要求的 dict 格式；data 为 JSON 字符串。"""
    if isinstance(data, str):
        payload = data
    else:
        payload = json.dumps(data, ensure_ascii=False, default=str)
    return {"event": event, "data": payload}


def _summarize_node(node: str, output: Any) -> dict[str, Any]:
    if not isinstance(output, dict):
        return {}
    if node == "guard_check":
        guard = output.get("guard_result")
        decision = getattr(guard, "decision", None) if guard is not None else None
        return {"decision": decision or "pass"}
    if node == "normalize_and_classify":
        return {
            "normalized_question": output.get("normalized_question", ""),
            "terms": len(output.get("resolved_terms", []) or []),
        }
    if node == "rewrite_query":
        return {"sub_queries": output.get("sub_queries", []) or []}
    if node == "retrieve_channels":
        return {
            "vector_chunks": len(output.get("vector_chunks", []) or []),
            "keyword_chunks": len(output.get("keyword_chunks", []) or []),
            "graph_chunks": len(output.get("graph_chunks", []) or []),
        }
    if node == "fuse_and_rerank":
        return {
            "fused": len(output.get("fused_chunks", []) or []),
            "reranked": len(output.get("reranked_chunks", []) or []),
        }
    if node == "generate_answer":
        return {"answer_length": len(output.get("answer", "") or "")}
    return {}


def _build_final(state: dict[str, Any]) -> dict[str, Any]:
    guard = state.get("guard_result")
    guard_decision = getattr(guard, "decision", None) if guard is not None else "pass"
    guard_message = getattr(guard, "message", None) if guard is not None else None
    return {
        "answer": state.get("answer", "") or "",
        "citations": state.get("citations", []) or [],
        "guard_decision": guard_decision or "pass",
        "guard_message": guard_message,
        "thread_id": state.get("thread_id"),
    }


async def stream_rag_events(
    graph: Any,
    state: dict[str, Any],
    config: dict[str, Any],
) -> AsyncIterator[dict[str, str]]:
    """把 LangGraph astream_events 转成 7 类 SSE 事件（sse-starlette dict 格式）。"""
    root_name = "MedicalResearchRAG"
    final_state: dict[str, Any] = {}
    emitted_any_token = False

    try:
        async for event in graph.astream_events(state, config, version="v2"):
            kind = event.get("event")
            name = event.get("name")
            data = event.get("data") or {}
            metadata = event.get("metadata") or {}
            node = metadata.get("langgraph_node")

            if kind == "on_chain_start" and name in RAG_NODE_NAMES and node == name:
                yield _sse("node_start", {"node": name, "timestamp": time.time()})

            elif kind == "on_chain_end" and name in RAG_NODE_NAMES and node == name:
                output = data.get("output") or {}
                yield _sse("node_end", {
                    "node": name,
                    "summary": _summarize_node(name, output),
                    "timestamp": time.time(),
                })

            elif kind == "on_chat_model_stream" and node == TOKEN_NODE:
                chunk = data.get("chunk")
                token = getattr(chunk, "content", "") if chunk is not None else ""
                if isinstance(token, str) and token:
                    emitted_any_token = True
                    yield _sse("token", token)

            elif kind == "on_chain_end" and name == root_name and node is None:
                out = data.get("output")
                if isinstance(out, dict):
                    final_state = out

        if not final_state:
            try:
                snapshot = await graph.aget_state(config)
                final_state = dict(snapshot.values) if snapshot and snapshot.values else {}
            except Exception:
                final_state = {}

        final_payload = _build_final(final_state)
        if not emitted_any_token and final_payload["answer"]:
            # 没有走流式 token 的场景（如 Guard 拦截），把完整答案作为单个 token 下发
            yield _sse("token", final_payload["answer"])
        yield _sse("final", final_payload)

    except Exception as e:
        logger.error(f"stream_rag_events failed: {e}")
        yield _sse("error", {"message": str(e), "node": "stream"})


async def stream_agent_events(
    graph: Any,
    state: dict[str, Any],
    config: dict[str, Any],
) -> AsyncIterator[dict[str, str]]:
    """多 Agent 图的 SSE 事件流。"""
    root_name = "MedicalMultiAgent"
    final_state: dict[str, Any] = {}
    try:
        async for event in graph.astream_events(state, config, version="v2"):
            kind = event.get("event")
            name = event.get("name")
            data = event.get("data") or {}
            metadata = event.get("metadata") or {}
            node = metadata.get("langgraph_node")

            if kind == "on_chain_start" and name in AGENT_NODE_NAMES and node == name:
                yield _sse("node_start", {"node": name, "timestamp": time.time()})

            elif kind == "on_chain_end" and name in AGENT_NODE_NAMES and node == name:
                yield _sse("node_end", {"node": name, "summary": {}, "timestamp": time.time()})

            elif kind == "on_tool_start":
                yield _sse("tool_start", {"tool": name, "input": data.get("input")})

            elif kind == "on_tool_end":
                output = data.get("output")
                summary = str(getattr(output, "content", output))[:300]
                yield _sse("tool_end", {"tool": name, "output_summary": summary})

            elif kind == "on_chain_end" and name == root_name and node is None:
                out = data.get("output")
                if isinstance(out, dict):
                    final_state = out

        answer = final_state.get("final_answer", "") or final_state.get("researcher_findings", "") or ""
        if answer:
            yield _sse("token", answer)
        yield _sse("final", {
            "answer": answer,
            "citations": final_state.get("researcher_citations", []) or [],
            "guard_decision": "pass",
            "guard_message": None,
            "thread_id": final_state.get("thread_id"),
        })
    except Exception as e:
        logger.error(f"stream_agent_events failed: {e}")
        yield _sse("error", {"message": str(e), "node": "agent"})
