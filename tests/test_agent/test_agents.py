from __future__ import annotations

import pytest

from app.agent.coordinator import CoordinatorAgent
from app.agent.critic import CriticAgent
from app.agent.researcher import ResearcherAgent
from app.agent.state import AgentState


class _FakeLLM:
    def __init__(self, content: str = "", fail: bool = False):
        self.content = content
        self.fail = fail

    def invoke(self, messages):
        if self.fail:
            raise RuntimeError("llm down")

        class _R:
            content = self.content

        return _R()


def test_coordinator_analyze():
    coord = CoordinatorAgent()
    coord._llm = _FakeLLM("PLAN_TYPE: 多跳推理\nNEEDS_TOOLS: 是\nPLAN: 查图谱")
    out = coord.analyze({"current_query": "LRRK2 与帕金森"})
    assert out["needs_research"] is True
    assert "PLAN_TYPE" in out["coordinator_plan"]


def test_coordinator_no_tools():
    coord = CoordinatorAgent()
    coord._llm = _FakeLLM("PLAN_TYPE: 闲聊\nNEEDS_TOOLS: 否\nPLAN: 直接回答")
    out = coord.analyze({"current_query": "你好"})
    assert out["needs_research"] is False


def test_coordinator_llm_failure_fallback():
    coord = CoordinatorAgent()
    coord._llm = _FakeLLM(fail=True)
    out = coord.analyze({"current_query": "q"})
    assert out["needs_research"] is True


def test_researcher_uses_rag_singleton(monkeypatch):
    from app.api import deps

    class _Rag:
        def query(self, q, thread_id=None, user_id=None):
            return {
                "answer": "RAG 答案",
                "citations": [{"index": 1}],
                "guard_result": None,
            }

    monkeypatch.setattr(deps, "_rag_service", _Rag())
    researcher = ResearcherAgent()
    researcher._llm = _FakeLLM("FINDINGS: 发现")
    out = researcher.research({"current_query": "帕金森症状", "coordinator_plan": "PLAN"})
    assert "RAG 直接查询" in out["researcher_findings"]
    assert len(out["researcher_citations"]) == 1


def test_researcher_guard_block(monkeypatch):
    from app.api import deps
    from app.core.entities import GuardResult

    class _Rag:
        def query(self, q, thread_id=None, user_id=None):
            return {
                "answer": "",
                "citations": [],
                "guard_result": GuardResult(decision="high_risk", message="高风险"),
            }

    monkeypatch.setattr(deps, "_rag_service", _Rag())
    researcher = ResearcherAgent()
    researcher._llm = _FakeLLM("FINDINGS")
    out = researcher.research({"current_query": "剂量", "coordinator_plan": ""})
    assert "Guard high_risk" in out["researcher_findings"]


def test_critic_finalize():
    critic = CriticAgent()
    critic._llm = _FakeLLM("DECISION: finalize\nFEEDBACK: 好\nFINAL_ANSWER: 最终答案")
    out = critic.review({"current_query": "q", "researcher_findings": "f", "researcher_citations": [{}]})
    assert out["critic_decision"] == "finalize"
    assert out["final_answer"] == "最终答案"
    assert out["needs_critic"] is False


def test_critic_revise():
    critic = CriticAgent()
    critic._llm = _FakeLLM("DECISION: revise\nFEEDBACK: 证据不足\nFINAL_ANSWER: ")
    out = critic.review({"current_query": "q", "researcher_findings": "f", "researcher_citations": []})
    assert out["critic_decision"] == "revise"
    assert out["needs_critic"] is True


def test_critic_guard_block_short_circuit():
    critic = CriticAgent()
    critic._llm = _FakeLLM(fail=True)
    out = critic.review({"current_query": "q", "researcher_findings": "[Guard high_risk] 拒答"})
    assert out["critic_decision"] == "finalize"
    assert "Guard" in out["final_answer"]


def test_critic_llm_failure_fallback():
    critic = CriticAgent()
    critic._llm = _FakeLLM(fail=True)
    out = critic.review({"current_query": "q", "researcher_findings": "findings", "researcher_citations": []})
    assert out["critic_decision"] == "finalize"
    assert out["final_answer"] == "findings"


@pytest.mark.asyncio
async def test_multi_agent_graph_routing(monkeypatch):
    from app.agent import multi_agent_graph as mg

    class _Coord:
        def analyze(self, state):
            return {"coordinator_plan": "PLAN", "needs_research": True, "current_query": state["current_query"]}

    class _Res:
        def research(self, state):
            return {"researcher_findings": "F", "researcher_citations": []}

    class _Critic:
        def review(self, state):
            return {"critic_decision": "finalize", "critic_feedback": "", "final_answer": "ANSWER", "needs_critic": False}

    monkeypatch.setattr(mg, "CoordinatorAgent", _Coord)
    monkeypatch.setattr(mg, "ResearcherAgent", _Res)
    monkeypatch.setattr(mg, "CriticAgent", _Critic)

    svc = mg.AgentService()
    result = svc.query("帕金森症状", thread_id="agent-test-1")
    assert result["final_answer"] == "ANSWER"
