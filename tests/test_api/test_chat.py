from __future__ import annotations
import json

import pytest

from tests.test_api.fakes import FakeRagService, parse_sse


@pytest.fixture()
def fake_rag(monkeypatch):
    from app.api import deps

    svc = FakeRagService(answer="基于证据的测试答案 [1]", guard=None)
    monkeypatch.setattr(deps, "_rag_service", svc)
    return svc


def test_health(client):
    r = client.get("/api/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert "rag_graph" in body["components"]


def test_chat_non_stream(client, fake_rag):
    r = client.post("/api/v1/chat", json={"query": "帕金森症状", "use_agent": False})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == "基于证据的测试答案 [1]"
    assert body["guard_decision"] == "pass"
    assert len(body["citations"]) == 1
    assert body["thread_id"]


def test_chat_validation(client):
    r = client.post("/api/v1/chat", json={"query": ""})
    assert r.status_code == 422


def test_chat_stream_events(client, fake_rag):
    with client.stream(
        "POST", "/api/v1/chat/stream", json={"query": "帕金森症状", "use_agent": False}
    ) as r:
        assert r.status_code == 200
        assert "text/event-stream" in r.headers["content-type"]
        raw = "".join(r.iter_text())

    events = parse_sse(raw)
    names = [e for e, _ in events]
    assert "node_start" in names
    assert "node_end" in names
    assert "final" in names
    # 没有流式 token 时，完整答案作为单个 token 下发
    tokens = [d for e, d in events if e == "token"]
    assert tokens and "".join(tokens) == "基于证据的测试答案 [1]"
    final = json.loads([d for e, d in events if e == "final"][0])
    assert final["answer"] == "基于证据的测试答案 [1]"
    assert final["guard_decision"] == "pass"
