from __future__ import annotations

import pytest

from app.api import deps


@pytest.fixture()
def fake_services(monkeypatch):
    class _Rag:
        def query(self, q, thread_id=None, user_id=None):
            return {
                "answer": "RAG 回答",
                "citations": [{"index": 1}],
                "guard_result": None,
            }

        async def aquery(self, q, thread_id=None, user_id=None):
            return self.query(q, thread_id, user_id)

    monkeypatch.setattr(deps, "_rag_service", _Rag())
    return _Rag()


def test_run_chat_rag(fake_services):
    out = deps.run_chat("q", "t1", "u1", use_agent=False)
    assert out["answer"] == "RAG 回答"
    assert out["guard_decision"] == "pass"
    assert out["citations"] == [{"index": 1}]


@pytest.mark.asyncio
async def test_arun_chat_rag(fake_services):
    out = await deps.arun_chat("q", "t2", "u1", use_agent=False)
    assert out["answer"] == "RAG 回答"


def test_run_chat_agent(monkeypatch):
    class _Agent:
        def query(self, q, thread_id=None):
            return {
                "final_answer": "Agent 回答",
                "researcher_citations": [{"index": 2}],
                "guard_decision": "pass",
                "guard_message": None,
            }

    monkeypatch.setattr(deps, "_agent_service", _Agent())
    out = deps.run_chat("q", "t3", None, use_agent=True)
    assert out["answer"] == "Agent 回答"
    assert out["citations"] == [{"index": 2}]


def test_get_services_singleton(monkeypatch):
    from app.rag.service.graph import RAGService

    monkeypatch.setattr(deps, "_rag_service", None)
    svc = deps.get_rag_service()
    assert isinstance(svc, RAGService)
    assert deps.get_rag_service() is svc


def test_remember_turn_swallows_errors(monkeypatch):
    import app.rag.memory as mem_mod

    class _Boom:
        def append_turn(self, *a, **k):
            raise RuntimeError("mem down")

    monkeypatch.setattr(mem_mod, "get_memory_service", lambda: _Boom())
    deps._remember_turn("t1", None, "q", {"answer": "a"})
