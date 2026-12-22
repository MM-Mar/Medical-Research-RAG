from __future__ import annotations

import pytest

from app.agent.trace.execution_trace import get_trace_store
from app.rag.service import trace_hooks


@pytest.fixture(autouse=True)
def _reset_traces():
    get_trace_store().clear()
    yield
    get_trace_store().clear()


def test_record_rag_trace_pass():
    result = {
        "guard_result": None,
        "reranked_chunks": [object(), object()],
        "citations": [{"index": 1}],
        "answer": "帕金森病答案",
    }
    trace = trace_hooks.record_rag_trace("帕金森病症状", result, thread_id="t1", user_id="u1", latency_ms=123.4)
    assert trace["thread_id"] == "t1"
    assert trace["attributes"]["guard_decision"] == "pass"
    assert trace["attributes"]["answer_length"] == len("帕金森病答案")
    assert trace["path"][0] == "rag.query"
    assert "normalize_and_classify" in trace["path"]
    assert "generate_answer" in trace["path"]
    assert trace["path"][-1] == "rag.finish"
    assert len(trace["spans"]) >= 3


def test_record_rag_trace_guard_denied():
    from app.core.entities import GuardResult

    result = {
        "guard_result": GuardResult(decision="high_risk", message="拒答"),
        "reranked_chunks": [],
        "citations": [],
        "answer": "拒答",
    }
    trace = trace_hooks.record_rag_trace("剂量", result, thread_id="t2")
    assert trace["attributes"]["guard_decision"] == "high_risk"
    assert "rag.deny" in trace["path"]
    # 被 Guard 拦截时不应记录检索/生成节点
    assert "retrieve_channels" not in trace["path"]


def test_list_and_clear_traces():
    for i in range(3):
        trace_hooks.record_rag_trace(f"q{i}", {"answer": "a"}, thread_id=f"t{i}")
    traces = trace_hooks.list_traces(limit=2)
    assert len(traces) == 2
    trace_hooks.clear_traces()
    assert trace_hooks.list_traces() == []


def test_admin_traces_endpoint_returns_local_traces(client):
    trace_hooks.record_rag_trace("q", {"answer": "a"}, thread_id="t1")
    r = client.get("/api/v1/admin/traces")
    assert r.status_code == 200
    body = r.json()
    assert body["total"] == 1
    assert body["traces"][0]["thread_id"] == "t1"
    assert "langsmith" in body
