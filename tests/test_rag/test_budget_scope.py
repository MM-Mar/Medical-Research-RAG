from __future__ import annotations

import pytest

from app.rag.retriever.budget import (
    DEFAULT_BUDGET,
    RetrievalBudget,
    build_budget_from_settings,
)
from app.rag.retriever.scope import RetrievalScope, RetrievalScopeResolver


# ---------------------------------------------------------------------------
# 三段检索预算
# ---------------------------------------------------------------------------


def test_budget_defaults_follow_funnel_monotonic():
    b = RetrievalBudget()
    # 漏斗单调：召回 >= 最终条数，候选池 >= 最终条数
    assert b.recall_budget >= b.context_top_k
    assert b.candidate_limit >= b.context_top_k


def test_budget_validate_rejects_recall_smaller_than_context():
    with pytest.raises(ValueError, match="recall_budget"):
        RetrievalBudget(recall_budget=5, candidate_limit=40, context_top_k=10).validate()


def test_budget_validate_rejects_candidate_smaller_than_context():
    with pytest.raises(ValueError, match="candidate_limit"):
        RetrievalBudget(recall_budget=20, candidate_limit=5, context_top_k=10).validate()


def test_budget_validate_rejects_non_positive_context():
    with pytest.raises(ValueError, match="context_top_k"):
        RetrievalBudget(recall_budget=20, candidate_limit=40, context_top_k=0).validate()


def test_budget_validate_allows_unlimited_candidate_pool():
    """candidate_limit <= 0 表示不截断，应放行。"""
    RetrievalBudget(recall_budget=20, candidate_limit=0, context_top_k=10).validate()


def test_budget_dict_roundtrip():
    b = RetrievalBudget(recall_budget=25, candidate_limit=50, context_top_k=8)
    restored = RetrievalBudget.from_dict(b.to_dict())
    assert restored == b


def test_budget_from_dict_ignores_unknown_keys():
    b = RetrievalBudget.from_dict({"recall_budget": 30, "unknown_key": 1})
    assert b.recall_budget == 30


def test_build_budget_from_settings_validates():
    b = build_budget_from_settings()
    assert b.context_top_k > 0
    assert b.recall_budget >= b.context_top_k


def test_default_budget_is_frozen():
    with pytest.raises(Exception):
        DEFAULT_BUDGET.recall_budget = 999  # type: ignore[misc]


# ---------------------------------------------------------------------------
# 检索作用域
# ---------------------------------------------------------------------------


def test_scope_global_when_no_intents():
    resolver = RetrievalScopeResolver()
    scope = resolver.resolve([], ["doc_a", "doc_b"])
    assert scope.directed is False
    assert scope.target_docs == ["doc_a", "doc_b"]


def test_scope_global_when_score_below_min():
    resolver = RetrievalScopeResolver(min_intent_score=0.4)
    scope = resolver.resolve([("parkinson", 0.2, ["doc_a"])], ["doc_a", "doc_b"])
    assert scope.directed is False


def test_scope_global_when_top_score_below_confidence_threshold():
    resolver = RetrievalScopeResolver(min_intent_score=0.4, confidence_threshold=0.6)
    scope = resolver.resolve([("parkinson", 0.5, ["doc_a"])], ["doc_a", "doc_b"])
    assert scope.directed is False
    assert scope.top_score == pytest.approx(0.5)


def test_scope_directed_when_confidence_enough():
    resolver = RetrievalScopeResolver(min_intent_score=0.4, confidence_threshold=0.6)
    scope = resolver.resolve([("parkinson", 0.9, ["doc_a"])], ["doc_a", "doc_b"])
    assert scope.directed is True
    assert scope.target_docs == ["doc_a"]
    assert scope.supplement_docs == ["doc_b"]


def test_scope_falls_back_to_global_when_bound_docs_all_dangling():
    """意图绑定的 doc 都不在有效库里 → 悬空，退化为全局。"""
    resolver = RetrievalScopeResolver(min_intent_score=0.4, confidence_threshold=0.6)
    scope = resolver.resolve([("parkinson", 0.9, ["missing_doc"])], ["doc_a", "doc_b"])
    assert scope.directed is False


def test_scope_intersects_dangling_docs_and_reports_supplement():
    resolver = RetrievalScopeResolver(min_intent_score=0.4, confidence_threshold=0.6)
    scope = resolver.resolve(
        [("parkinson", 0.9, ["doc_a", "missing_doc"])], ["doc_a", "doc_b"]
    )
    assert scope.directed is True
    assert scope.target_docs == ["doc_a"]
    assert scope.supplement_docs == ["doc_b"]


def test_scope_merges_multiple_intents_docs():
    resolver = RetrievalScopeResolver(min_intent_score=0.4, confidence_threshold=0.6)
    scope = resolver.resolve(
        [("parkinson", 0.9, ["doc_a"]), ("alzheimer", 0.8, ["doc_b"])],
        ["doc_a", "doc_b", "doc_c"],
    )
    assert set(scope.target_docs) == {"doc_a", "doc_b"}
    assert scope.supplement_docs == ["doc_c"]


def test_scope_global_scope_helper():
    scope = RetrievalScope.global_scope(0.3, ["a", "b"])
    assert scope.directed is False
    assert scope.target_docs == ["a", "b"]
    assert scope.supplement_docs == []
