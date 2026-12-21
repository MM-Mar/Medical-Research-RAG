from __future__ import annotations
import json

from app.core.entities import GuardResult
from tests.test_api.fakes import FakeRagGraph, parse_sse


def _sse_stream(monkeypatch, graph):
    from app.api import deps

    class _Svc:
        def __init__(self, g):
            self.graph = g

    monkeypatch.setattr(deps, "_rag_service", _Svc(graph))


def test_stream_guard_blocked(client, monkeypatch):
    guard = GuardResult(decision="out_of_domain", message="仅回答神经疾病问题")
    graph = FakeRagGraph(
        events=[
            {
                "event": "on_chain_end",
                "name": "MedicalResearchRAG",
                "data": {
                    "output": {
                        "answer": "仅回答神经疾病问题",
                        "citations": [],
                        "guard_result": guard,
                        "thread_id": "t1",
                    }
                },
                "metadata": {},
            }
        ]
    )
    _sse_stream(monkeypatch, graph)

    with client.stream(
        "POST", "/api/v1/chat/stream", json={"query": "天气", "use_agent": False}
    ) as r:
        raw = "".join(r.iter_text())

    events = parse_sse(raw)
    final = json.loads([d for e, d in events if e == "final"][0])
    assert final["guard_decision"] == "out_of_domain"
    assert final["answer"] == "仅回答神经疾病问题"
    tokens = [d for e, d in events if e == "token"]
    assert "".join(tokens) == "仅回答神经疾病问题"


def test_stream_tokens_from_generate_node_only(client, monkeypatch):
    class _Chunk:
        def __init__(self, c):
            self.content = c

    graph = FakeRagGraph(
        events=[
            {
                "event": "on_chat_model_stream",
                "name": "ChatDeepSeek",
                "data": {"chunk": _Chunk("INTENT")},
                "metadata": {"langgraph_node": "normalize_and_classify"},
            },
            {
                "event": "on_chat_model_stream",
                "name": "ChatDeepSeek",
                "data": {"chunk": _Chunk("正")},
                "metadata": {"langgraph_node": "generate_answer"},
            },
            {
                "event": "on_chat_model_stream",
                "name": "ChatDeepSeek",
                "data": {"chunk": _Chunk("文")},
                "metadata": {"langgraph_node": "generate_answer"},
            },
            {
                "event": "on_chain_end",
                "name": "MedicalResearchRAG",
                "data": {
                    "output": {
                        "answer": "正文",
                        "citations": [],
                        "guard_result": GuardResult(decision="pass"),
                    }
                },
                "metadata": {},
            },
        ]
    )
    _sse_stream(monkeypatch, graph)

    with client.stream(
        "POST", "/api/v1/chat/stream", json={"query": "帕金森", "use_agent": False}
    ) as r:
        raw = "".join(r.iter_text())

    events = parse_sse(raw)
    tokens = [d for e, d in events if e == "token"]
    assert tokens == ["正", "文"]
    final = json.loads([d for e, d in events if e == "final"][0])
    assert final["answer"] == "正文"


def test_stream_error_event(client, monkeypatch):
    class _BrokenGraph:
        async def astream_events(self, state, config, version="v2"):
            raise RuntimeError("boom")
            yield  # pragma: no cover

    _sse_stream(monkeypatch, _BrokenGraph())

    with client.stream(
        "POST", "/api/v1/chat/stream", json={"query": "帕金森", "use_agent": False}
    ) as r:
        raw = "".join(r.iter_text())

    events = parse_sse(raw)
    errs = [json.loads(d) for e, d in events if e == "error"]
    assert errs and "boom" in errs[0]["message"]
