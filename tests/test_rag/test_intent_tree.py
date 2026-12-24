from __future__ import annotations

import re

import pytest

from app.rag.guidance.guidance_service import GuidanceDecision, IntentGuidanceService
from app.rag.intent.intent_tree import (
    IntentNode,
    IntentScore,
    IntentTreeRegistry,
    default_medical_intent_tree,
)
from app.rag.intent.tree_classifier import (
    IntentResolver,
    TreeIntentClassifier,
    _strip_fence,
    parse_intent_scores,
)


# ---------------------------------------------------------------------------
# 意图树数据结构
# ---------------------------------------------------------------------------


def test_default_tree_has_three_levels():
    roots = default_medical_intent_tree()
    assert len(roots) == 1
    root = roots[0]
    assert root.level == "DOMAIN"
    assert root.is_leaf() is False
    assert all(c.level == "CATEGORY" for c in root.children)
    leaves = [n for c in root.children for n in c.children]
    assert leaves and all(n.level == "TOPIC" for n in leaves)


def test_default_tree_includes_system_node():
    registry = IntentTreeRegistry(roots=default_medical_intent_tree())
    system_nodes = [n for n in registry.leaf_nodes() if n.is_system()]
    assert len(system_nodes) >= 1
    assert system_nodes[0].prompt_template


def test_leaf_kb_nodes_bind_doc_ids():
    """每个 KB 叶子的 doc_ids 必须非空，否则作用域收窄会查空。"""
    registry = IntentTreeRegistry(roots=default_medical_intent_tree())
    kb_leaves = [n for n in registry.leaf_nodes() if n.is_kb()]
    assert kb_leaves
    for node in kb_leaves:
        assert node.doc_ids, f"{node.id} 缺少 doc_ids 绑定"


def test_registry_path_of_root_to_leaf():
    registry = IntentTreeRegistry(roots=default_medical_intent_tree())
    node = registry.get_node("parkinson-symptoms")
    assert node is not None
    assert [n.id for n in registry.path_of(node)] == ["neuro", "parkinson", "parkinson-symptoms"]


def test_registry_get_unknown_node_returns_none():
    registry = IntentTreeRegistry(roots=default_medical_intent_tree())
    assert registry.get_node("not-exist") is None


def test_node_to_prompt_line_contains_type_and_path():
    node = IntentNode(
        id="parkinson-symptoms",
        name="帕金森临床表现",
        description="症状",
        full_path="神经退行性疾病 > 帕金森 > 帕金森临床表现",
    )
    line = node.to_prompt_line()
    assert "id=parkinson-symptoms" in line
    assert "type=KB" in line
    assert "path=" in line


def test_node_kind_predicates():
    assert IntentNode(id="a", kind="KB").is_kb()
    assert IntentNode(id="a", kind="MCP").is_mcp()
    assert IntentNode(id="a", kind="SYSTEM").is_system()


# ---------------------------------------------------------------------------
# LLM 返回解析
# ---------------------------------------------------------------------------


def test_strip_fence_handles_markdown_json():
    raw = '```json\n[{"id": "a", "score": 0.9}]\n```'
    assert _strip_fence(raw).startswith("[")


def test_strip_fence_plain_passthrough():
    raw = '[{"id": "a", "score": 0.9}]'
    assert _strip_fence(raw) == raw


def test_parse_intent_scores_valid():
    node = IntentNode(id="parkinson", name="帕金森")
    scores = parse_intent_scores('[{"id": "parkinson", "score": 0.9}]', {"parkinson": node})
    assert len(scores) == 1
    assert scores[0].node is node
    assert scores[0].score == pytest.approx(0.9)


def test_parse_intent_scores_sorted_desc():
    n1, n2 = IntentNode(id="a", name="A"), IntentNode(id="b", name="B")
    scores = parse_intent_scores(
        '[{"id": "a", "score": 0.3}, {"id": "b", "score": 0.95}]', {"a": n1, "b": n2}
    )
    assert [s.node.id for s in scores] == ["b", "a"]


def test_parse_intent_scores_drops_unknown_id():
    assert parse_intent_scores('[{"id": "hacked", "score": 0.99}]', {"a": IntentNode(id="a")}) == []


def test_parse_intent_scores_handles_results_wrapper():
    node = IntentNode(id="a", name="A")
    assert len(parse_intent_scores('{"results": [{"id": "a", "score": 0.7}]}', {"a": node})) == 1


def test_parse_intent_scores_invalid_json_returns_empty():
    assert parse_intent_scores("not a json", {}) == []


def test_parse_intent_scores_non_numeric_score_skipped():
    assert parse_intent_scores('[{"id": "a", "score": "abc"}]', {"a": IntentNode(id="a")}) == []


# ---------------------------------------------------------------------------
# 意图解析器（阈值 + 数量上限）
# ---------------------------------------------------------------------------


def _leaf(node_id: str, name: str, score: float, parent_id: str | None = None) -> IntentScore:
    return IntentScore(
        node=IntentNode(id=node_id, name=name, level="TOPIC", parent_id=parent_id, full_path=name),
        score=score,
    )


def test_resolver_filters_below_min_score():
    resolver = IntentResolver(min_score=0.35, max_intents=3)
    out = resolver.resolve(["q"], [[_leaf("a", "A", 0.2), _leaf("b", "B", 0.5)]])
    assert [s.node.id for s in out[0]] == ["b"]


def test_resolver_caps_per_sub_question():
    resolver = IntentResolver(min_score=0.1, max_intents=2)
    out = resolver.resolve(["q"], [[_leaf("a", "A", 0.9), _leaf("b", "B", 0.8), _leaf("c", "C", 0.7)]])
    assert len(out[0]) == 2


def test_resolver_guarantees_one_intent_per_sub_question_when_over_cap():
    resolver = IntentResolver(min_score=0.1, max_intents=2)
    q1 = [_leaf("a1", "A1", 0.9), _leaf("a2", "A2", 0.85)]
    q2 = [_leaf("b1", "B1", 0.88), _leaf("b2", "B2", 0.87)]
    out = resolver.resolve(["q1", "q2"], [q1, q2])
    assert len(out[0]) >= 1 and len(out[1]) >= 1
    assert sum(len(x) for x in out) <= 2


def test_resolver_merge_kb_intents_only_kb():
    resolver = IntentResolver()
    kb = IntentScore(node=IntentNode(id="kb", name="kb", kind="KB"), score=0.9)
    sys = IntentScore(node=IntentNode(id="sys", name="sys", kind="SYSTEM"), score=0.9)
    assert [s.node.id for s in resolver.merge_kb_intents([[kb, sys]])] == ["kb"]


def test_resolver_is_system_only():
    resolver = IntentResolver()
    sys_only = [IntentScore(node=IntentNode(id="s", kind="SYSTEM"), score=0.9)]
    assert resolver.is_system_only(sys_only)
    assert not resolver.is_system_only(
        sys_only + [IntentScore(node=IntentNode(id="k", kind="KB"), score=0.8)]
    )


# ---------------------------------------------------------------------------
# 分类器降级
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tree_classifier_returns_empty_without_llm(monkeypatch):
    classifier = TreeIntentClassifier()

    async def _no_llm():
        return False

    monkeypatch.setattr(classifier, "_has_llm", _no_llm)
    assert await classifier.aclassify("帕金森有什么症状") == []


@pytest.mark.asyncio
async def test_tree_classifier_empty_question_returns_empty():
    assert await TreeIntentClassifier().aclassify("") == []


@pytest.mark.asyncio
async def test_tree_classifier_parses_llm_response(monkeypatch):
    classifier = TreeIntentClassifier()

    async def _has_llm():
        return True

    class _LLM:
        async def ainvoke_prompt(self, system, user):
            return '[{"id": "parkinson-symptoms", "score": 0.93}]'

    classifier._llm = _LLM()
    monkeypatch.setattr(classifier, "_has_llm", _has_llm)
    scores = await classifier.aclassify("帕金森有什么症状")
    assert [s.node.id for s in scores] == ["parkinson-symptoms"]
    assert scores[0].score == pytest.approx(0.93)


@pytest.mark.asyncio
async def test_tree_classifier_llm_error_returns_empty(monkeypatch):
    classifier = TreeIntentClassifier()

    async def _has_llm():
        return True

    class _Broken:
        async def ainvoke_prompt(self, system, user):
            raise RuntimeError("llm down")

    classifier._llm = _Broken()
    monkeypatch.setattr(classifier, "_has_llm", _has_llm)
    assert await classifier.aclassify("帕金森有什么症状") == []


# ---------------------------------------------------------------------------
# 路径重名澄清（树形意图版）
# ---------------------------------------------------------------------------


def _guidance_tree() -> list[IntentNode]:
    """构造两条共享叶子名、两条共享中间节点名的人工树（对齐 Java Q8 的例子）。"""
    leaves_a = [
        IntentNode(id="oa-intro", name="系统介绍", description="OA", level="TOPIC", parent_id="oa", full_path="OA系统 > 系统介绍"),
        IntentNode(id="oa-sec", name="数据安全", description="OA安全", level="TOPIC", parent_id="oa", full_path="OA系统 > 数据安全"),
    ]
    leaves_b = [
        IntentNode(id="ins-intro", name="系统介绍", description="保险", level="TOPIC", parent_id="ins", full_path="保险系统 > 系统介绍"),
        IntentNode(id="ins-sec", name="数据安全", description="保险安全", level="TOPIC", parent_id="ins", full_path="保险系统 > 数据安全"),
    ]
    oa = IntentNode(id="oa", name="OA系统", description="办公", level="CATEGORY", parent_id="root", full_path="集团 > OA系统", children=leaves_a)
    ins = IntentNode(id="ins", name="保险系统", description="保险", level="CATEGORY", parent_id="root", full_path="集团 > 保险系统", children=leaves_b)
    root = IntentNode(id="root", name="集团", description="根", level="DOMAIN", full_path="集团", children=[oa, ins])
    return [root]


def test_guidance_leaf_name_conflict_triggers_prompt():
    svc = IntentGuidanceService()
    # 两个叶子都叫"系统介绍"，分属不同父节点 → 叶子重名 → 澄清
    scores = [
        IntentScore(node=IntentNode(id="oa-intro", name="系统介绍", level="TOPIC", parent_id="oa", full_path="OA系统 > 系统介绍"), score=0.9),
        IntentScore(node=IntentNode(id="ins-intro", name="系统介绍", level="TOPIC", parent_id="ins", full_path="保险系统 > 系统介绍"), score=0.8),
    ]
    decision = svc.detect_ambiguity("系统介绍是什么", scores, use_llm=False)
    assert decision.is_prompt
    assert "系统介绍" in decision.prompt or "OA系统" in decision.prompt


def test_guidance_middle_node_conflict_requires_question_mention():
    """中间节点重名但问题没提到该名字 → 不澄清。"""
    svc = IntentGuidanceService()
    scores = [
        IntentScore(node=IntentNode(id="oa-intro", name="系统介绍", level="TOPIC", parent_id="oa"), score=0.9),
        IntentScore(node=IntentNode(id="oa-sec", name="数据安全", level="TOPIC", parent_id="oa"), score=0.8),
    ]
    decision = svc.detect_ambiguity("系统介绍是什么", scores, use_llm=False)
    assert decision.is_prompt is False


def test_guidance_no_ambiguity_when_single_candidate():
    svc = IntentGuidanceService()
    scores = [IntentScore(node=IntentNode(id="a", name="A", level="TOPIC", parent_id="p"), score=0.9)]
    assert svc.detect_ambiguity("q", scores, use_llm=False).is_prompt is False


def test_guidance_common_prefix_not_ambiguity():
    """同一父节点下两个不同叶子名 → 公共前缀不算冲突。"""
    svc = IntentGuidanceService()
    scores = [
        IntentScore(node=IntentNode(id="a", name="帕金森病因机制", level="TOPIC", parent_id="pd"), score=0.9),
        IntentScore(node=IntentNode(id="b", name="帕金森临床表现", level="TOPIC", parent_id="pd"), score=0.8),
    ]
    assert svc.detect_ambiguity("帕金森", scores, use_llm=False).is_prompt is False


def test_guidance_short_name_not_compared():
    """名称长度 < 2 不参与比较。"""
    svc = IntentGuidanceService()
    scores = [
        IntentScore(node=IntentNode(id="a", name="病", level="TOPIC", parent_id="pa"), score=0.9),
        IntentScore(node=IntentNode(id="b", name="病", level="TOPIC", parent_id="pb"), score=0.8),
    ]
    assert svc.detect_ambiguity("q", scores, use_llm=False).is_prompt is False


def test_guidance_max_options_trims():
    svc = IntentGuidanceService(max_options=2)
    scores = [
        IntentScore(node=IntentNode(id=f"n{i}", name="同名", level="TOPIC", parent_id=f"p{i}"), score=0.9 - i * 0.05)
        for i in range(4)
    ]
    decision = svc.detect_ambiguity("q", scores, use_llm=False)
    assert decision.is_prompt
    # 只保留前 max_options 个候选（每行形如 "1. 同名"）
    numbered = [line for line in decision.prompt.splitlines() if re.match(r"^\d+\.", line)]
    assert len(numbered) == 2


def test_guidance_none_classmethod():
    assert GuidanceDecision.none().is_prompt is False
