from __future__ import annotations

import pytest

from app.rag.service.stream_pipeline import (
    AGENT_NODE_NAMES,
    RAG_NODE_NAMES,
    TOKEN_NODE,
    _build_final,
    _sse,
    _summarize_node,
    stream_agent_events,
    stream_rag_events,
)
from app.core.entities import GuardResult


def test_sse_helper_json_and_string():
    out = _sse("node_start", {"node": "x"})
    assert out["event"] == "node_start"
    assert '"node": "x"' in out["data"]
    out2 = _sse("token", "abc")
    assert out2["data"] == "abc"


def test_summarize_node_all_branches():
    assert _summarize_node("guard_check", {"guard_result": GuardResult(decision="pass")}) == {"decision": "pass"}
    assert _summarize_node("normalize_and_classify", {"normalized_question": "q", "resolved_terms": []})["terms"] == 0
    assert _summarize_node("rewrite_query", {"sub_queries": ["a"]}) == {"sub_queries": ["a"]}
    s = _summarize_node("retrieve_channels", {"vector_chunks": [1, 2], "keyword_chunks": [1], "graph_chunks": []})
    assert s == {"vector_chunks": 2, "keyword_chunks": 1, "graph_chunks": 0}
    assert _summarize_node("fuse_and_rerank", {"fused_chunks": [1], "reranked_chunks": []}) == {"fused": 1, "reranked": 0}
    assert _summarize_node("generate_answer", {"answer": "abc"}) == {"answer_length": 3}
    assert _summarize_node("unknown", {}) == {}
    assert _summarize_node("guard_check", "not-a-dict") == {}


def test_build_final():
    out = _build_final(
        {
            "answer": "A",
            "citations": [{"index": 1}],
            "guard_result": GuardResult(decision="out_of_domain", message="m"),
            "thread_id": "t",
        }
    )
    assert out["guard_decision"] == "out_of_domain"
    assert out["guard_message"] == "m"
    assert out["thread_id"] == "t"


class _FakeGraph:
    def __init__(self, events):
        self._events = events

    async def astream_events(self, state, config, version="v2"):
        for e in self._events:
            yield e

    async def aget_state(self, config):
        class _Snap:
            values = {}

        return _Snap()


class _Chunk:
    def __init__(self, content):
        self.content = content


@pytest.mark.asyncio
async def test_stream_rag_events_full():
    events = [
        {
            "event": "on_chain_start",
            "name": "normalize_and_classify",
            "data": {},
            "metadata": {"langgraph_node": "normalize_and_classify"},
        },
        {
            "event": "on_chain_end",
            "name": "normalize_and_classify",
            "data": {"output": {"normalized_question": "q", "resolved_terms": []}},
            "metadata": {"langgraph_node": "normalize_and_classify"},
        },
        {
            "event": "on_chain_start",
            "name": "generate_answer",
            "data": {},
            "metadata": {"langgraph_node": "generate_answer"},
        },
        {
            "event": "on_chat_model_stream",
            "name": "ChatDeepSeek",
            "data": {"chunk": _Chunk("你好")},
            "metadata": {"langgraph_node": "generate_answer"},
        },
        {
            "event": "on_chat_model_stream",
            "name": "ChatDeepSeek",
            "data": {"chunk": _Chunk("世界")},
            "metadata": {"langgraph_node": "generate_answer"},
        },
        {
            "event": "on_chain_end",
            "name": "generate_answer",
            "data": {"output": {"answer": "你好世界"}},
            "metadata": {"langgraph_node": "generate_answer"},
        },
        {
            "event": "on_chain_end",
            "name": "MedicalResearchRAG",
            "data": {
                "output": {
                    "answer": "你好世界",
                    "citations": [],
                    "guard_result": GuardResult(decision="pass"),
                    "thread_id": "t1",
                }
            },
            "metadata": {},
        },
    ]
    out = [e async for e in stream_rag_events(_FakeGraph(events), {"question": "q"}, {"configurable": {"thread_id": "t1"}})]
    names = [e["event"] for e in out]
    assert names.count("node_start") == 2
    assert names.count("node_end") == 2
    tokens = [e["data"] for e in out if e["event"] == "token"]
    assert tokens == ["你好", "世界"]
    assert names[-1] == "final"


@pytest.mark.asyncio
async def test_stream_rag_events_error():
    class _Broken:
        async def astream_events(self, state, config, version="v2"):
            raise RuntimeError("boom")
            yield  # pragma: no cover

    out = [e async for e in stream_rag_events(_Broken(), {"question": "q"}, {})]
    assert out[-1]["event"] == "error"
    assert "boom" in out[-1]["data"]


@pytest.mark.asyncio
async def test_stream_rag_events_guard_fallback_token():
    events = [
        {
            "event": "on_chain_end",
            "name": "MedicalResearchRAG",
            "data": {
                "output": {
                    "answer": "拒答文本",
                    "citations": [],
                    "guard_result": GuardResult(decision="high_risk", message="拒答文本"),
                }
            },
            "metadata": {},
        }
    ]
    out = [e async for e in stream_rag_events(_FakeGraph(events), {"question": "q"}, {})]
    tokens = [e["data"] for e in out if e["event"] == "token"]
    assert tokens == ["拒答文本"]
    assert out[-1]["event"] == "final"


@pytest.mark.asyncio
async def test_stream_agent_events():
    events = [
        {
            "event": "on_chain_start",
            "name": "coordinator",
            "data": {},
            "metadata": {"langgraph_node": "coordinator"},
        },
        {
            "event": "on_chain_end",
            "name": "coordinator",
            "data": {"output": {}},
            "metadata": {"langgraph_node": "coordinator"},
        },
        {
            "event": "on_tool_start",
            "name": "query_medical_knowledge",
            "data": {"input": {"question": "q"}},
            "metadata": {},
        },
        {
            "event": "on_tool_end",
            "name": "query_medical_knowledge",
            "data": {"output": "tool out"},
            "metadata": {},
        },
        {
            "event": "on_chain_end",
            "name": "MedicalMultiAgent",
            "data": {"output": {"final_answer": "最终", "researcher_citations": [{"index": 1}]}},
            "metadata": {},
        },
    ]
    out = [e async for e in stream_agent_events(_FakeGraph(events), {}, {})]
    names = [e["event"] for e in out]
    assert "node_start" in names
    assert "tool_start" in names
    assert "tool_end" in names
    assert names[-1] == "final"
    assert any(e["data"] == "最终" for e in out if e["event"] == "token")


@pytest.mark.asyncio
async def test_stream_agent_events_error():
    class _Broken:
        async def astream_events(self, state, config, version="v2"):
            raise RuntimeError("agent boom")
            yield  # pragma: no cover

    out = [e async for e in stream_agent_events(_Broken(), {}, {})]
    assert out[-1]["event"] == "error"


def test_node_sets():
    assert TOKEN_NODE == "generate_answer"
    assert "retrieve_channels" in RAG_NODE_NAMES
    assert "critic" in AGENT_NODE_NAMES
