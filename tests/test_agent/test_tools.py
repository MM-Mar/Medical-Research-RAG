from __future__ import annotations

import pytest

from app.agent import tools as agent_tools


class _FakeRag:
    def __init__(self, answer="RAG 答案", citations=None, guard=None):
        self.answer = answer
        self.citations = citations or []
        self.guard = guard

    def query(self, question, thread_id=None, user_id=None):
        return {"answer": self.answer, "citations": self.citations, "guard_result": self.guard}


def test_query_medical_knowledge_tool(monkeypatch):
    monkeypatch.setattr(
        agent_tools,
        "_get_rag",
        lambda: _FakeRag(citations=[{"index": 1, "source_display": "docA", "pmids": ["123"]}]),
    )
    out = agent_tools.query_medical_knowledge.invoke({"question": "帕金森症状"})
    assert "RAG 答案" in out
    assert "docA" in out
    assert "123" in out


def test_query_medical_knowledge_guard(monkeypatch):
    from app.core.entities import GuardResult

    monkeypatch.setattr(
        agent_tools,
        "_get_rag",
        lambda: _FakeRag(guard=GuardResult(decision="high_risk", message="拒答")),
    )
    out = agent_tools.query_medical_knowledge.invoke({"question": "剂量"})
    assert "Guard high_risk" in out


def test_query_medical_knowledge_error(monkeypatch):
    class _Boom:
        def query(self, *a, **k):
            raise RuntimeError("db down")

    monkeypatch.setattr(agent_tools, "_get_rag", lambda: _Boom())
    out = agent_tools.query_medical_knowledge.invoke({"question": "q"})
    assert "查询失败" in out


def test_search_literature_tool(monkeypatch):
    monkeypatch.setattr(
        agent_tools,
        "_get_rag",
        lambda: _FakeRag(citations=[{"pmids": ["111", "222"]}]),
    )
    out = agent_tools.search_literature.invoke({"disease": "帕金森", "gene": "LRRK2"})
    assert "111" in out


def test_get_medical_term_aliases_found():
    out = agent_tools.get_medical_term_aliases.invoke({"term": "PD"})
    assert "帕金森" in out


def test_get_medical_term_aliases_not_found():
    out = agent_tools.get_medical_term_aliases.invoke({"term": "zzzz-not-a-term"})
    assert "未找到" in out
