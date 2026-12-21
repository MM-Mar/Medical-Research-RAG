from __future__ import annotations

import pytest

from app.agent.skill import AgentSkill, AgentSkillRegistry
from app.agent.tool import ToolRegistry, get_tool_registry
from app.agent.trace import AgentTrace, get_trace_store, new_trace
from app.agent.confirm import HumanInLoop


def test_skill_registry_register_and_find():
    registry = AgentSkillRegistry()
    skill = AgentSkill(
        skill_code="s1", name="技能一", description="d", content="c", tool_ids=["t1"]
    )
    registry.register(skill)
    assert registry.find_by_code("s1") is not None
    assert [s.skill_code for s in registry.list_enabled()] == ["s1"]


def test_skill_masking():
    registry = AgentSkillRegistry()
    registry.register_many(
        [
            AgentSkill(skill_code="s1", name="A", tool_ids=["t1", "t2"]),
            AgentSkill(skill_code="s2", name="B", tool_ids=["t2"]),
        ]
    )
    masked = registry.masked_tools(set())
    # 与 Java 对齐：putIfAbsent 语义，先注册的技能占位
    assert masked == {"t1": "s1", "t2": "s1"}
    # 加载 s1 后 t1 解锁；t2 仍被 s2 遮蔽（s2 未加载）
    masked = registry.masked_tools({"s1"})
    assert "t1" not in masked or masked.get("t1") != "s1"


def test_skill_masking_loaded_unlocks():
    registry = AgentSkillRegistry()
    registry.register(AgentSkill(skill_code="s1", name="A", tool_ids=["t1"]))
    assert registry.masked_tools({"s1"}) == {}


def test_tool_registry():
    from app.agent.tools import query_medical_knowledge

    registry = ToolRegistry()
    registry.register(query_medical_knowledge)
    assert "query_medical_knowledge" in registry.names()
    assert registry.get("query_medical_knowledge") is not None
    assert registry.get("nope") is None


def test_tool_registry_available_tools_masks_unloaded_skills():
    from app.agent.skill import get_skill_registry
    from app.agent.tool.registry import register_medical_skill

    register_medical_skill()
    registry = get_tool_registry()
    loaded = {s.skill_code for s in get_skill_registry().list_enabled()}
    names = [t.name for t in registry.available_tools(loaded)]
    assert "query_medical_knowledge" in names
    names_masked = [t.name for t in registry.available_tools(set())]
    assert "query_medical_knowledge" not in names_masked


def test_agent_trace_spans_and_path():
    trace = new_trace(thread_id="t1", user_id="u1")
    span = trace.start_span("node:a", node="a")
    trace.end_span(span, result="ok")
    trace.record("node:b", node="b")
    assert trace.path == ["node:a", "node:b"]
    assert span.latency_ms is not None
    data = trace.to_dict()
    assert data["thread_id"] == "t1"
    assert len(data["spans"]) == 2
    assert len(get_trace_store().list_recent(5)) >= 1


def test_trace_next_round():
    trace = AgentTrace(run_id="r1")
    assert trace.next_round() == 1
    assert trace.next_round() == 2
    assert trace.rounds == 2


def test_human_in_loop_confirm():
    hil = HumanInLoop()
    req = hil.request_confirmation("delete", "删除文档", {"id": "1"})
    assert req.status == "pending"
    assert len(hil.pending()) == 1
    hil.approve(req.confirm_id)
    assert hil.get(req.confirm_id).status == "approved"
    assert hil.pending() == []

    req2 = hil.request_confirmation("submit", "提交", {})
    hil.deny(req2.confirm_id)
    assert hil.get(req2.confirm_id).status == "denied"
    assert "取消" in HumanInLoop.denial_message()


def test_tool_invoker_masks():
    from app.agent.skill import get_skill_registry
    from app.agent.tool.base import ToolInvoker
    from app.agent.tool.registry import register_medical_skill

    register_medical_skill()
    invoker = ToolInvoker()
    with pytest.raises(PermissionError):
        invoker.invoke("query_medical_knowledge", {"question": "x"}, loaded_skills=set())

    loaded = {s.skill_code for s in get_skill_registry().list_enabled()}
    result = invoker.invoke("get_medical_term_aliases", {"term": "PD"}, loaded_skills=loaded)
    assert "帕金森" in str(result)
