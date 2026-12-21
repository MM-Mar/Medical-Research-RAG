from __future__ import annotations

import pytest

from app.rag.intent.classifier import IntentClassifier, IntentKind, IntentResult
from app.rag.rewrite.query_rewriter import QueryRewriter, RewriteResult


def test_fallback_classify_high_risk():
    c = IntentClassifier()
    r = c._fallback_classify("帕金森药的剂量是多少")
    assert r.kind == IntentKind.HIGH_RISK
    assert r.is_medical is True


def test_fallback_classify_out_of_domain():
    c = IntentClassifier()
    r = c._fallback_classify("今天天气怎么样")
    assert r.kind == IntentKind.OUT_OF_DOMAIN
    assert r.is_medical is False


def test_fallback_classify_comparison_and_multi_hop():
    c = IntentClassifier()
    assert c._fallback_classify("帕金森和阿尔茨海默的区别").kind == IntentKind.COMPARISON
    assert c._fallback_classify("LRRK2 如何导致帕金森的机制").kind == IntentKind.MULTI_HOP


def test_fallback_classify_default_fact():
    c = IntentClassifier()
    r = c._fallback_classify("帕金森病")
    assert r.kind == IntentKind.FACT_QUERY


def test_parse_result_with_code_fence():
    c = IntentClassifier()
    raw = '```\n{"kind": "review", "needs_multi_hop": false, "is_medical": true}\n```'
    r = c._parse_result(raw)
    assert r.kind == IntentKind.REVIEW
    assert r.is_medical is True


def test_classify_uses_fallback_without_llm(monkeypatch):
    c = IntentClassifier()
    monkeypatch.setattr(c, "_has_llm", lambda: False)
    assert c.classify("今天天气怎么样").kind == IntentKind.OUT_OF_DOMAIN


def test_classify_llm_path(monkeypatch):
    c = IntentClassifier()

    class _LLM:
        def invoke(self, prompt):
            class _R:
                content = '{"kind": "multi_hop", "needs_multi_hop": true, "is_medical": true}'

            return _R()

    c._llm = _LLM()
    monkeypatch.setattr(c, "_has_llm", lambda: True)
    r = c.classify("LRRK2 如何导致帕金森")
    assert r.kind == IntentKind.MULTI_HOP
    assert r.needs_multi_hop is True


def test_classify_llm_error_falls_back(monkeypatch):
    c = IntentClassifier()

    class _LLM:
        def invoke(self, prompt):
            raise RuntimeError("down")

    c._llm = _LLM()
    monkeypatch.setattr(c, "_has_llm", lambda: True)
    r = c.classify("今天天气怎么样")
    assert r.kind == IntentKind.OUT_OF_DOMAIN


@pytest.mark.asyncio
async def test_aclassify_fallback(monkeypatch):
    c = IntentClassifier()

    async def _no_llm():
        return False

    monkeypatch.setattr(c, "_ahas_llm", _no_llm)
    r = await c.aclassify("帕金森症状")
    assert r.kind == IntentKind.FACT_QUERY


@pytest.mark.asyncio
async def test_aclassify_llm_path(monkeypatch):
    c = IntentClassifier()

    class _LLM:
        async def ainvoke_prompt(self, system, user):
            return '{"kind": "comparison", "needs_multi_hop": false, "is_medical": true}'

    c._llm = _LLM()

    async def _has():
        return True

    monkeypatch.setattr(c, "_ahas_llm", _has)
    r = await c.aclassify("PD 和 AD 区别")
    assert r.kind == IntentKind.COMPARISON


# ---------- rewriter ----------

def test_rewrite_short_question_skips_llm():
    rw = QueryRewriter()
    out = rw.rewrite("PD")
    assert out.should_rewrite is False
    assert out.sub_queries == ["PD"]


def test_rewrite_with_llm(monkeypatch):
    rw = QueryRewriter()

    class _LLM:
        def invoke_prompt(self, system, user):
            return '["帕金森运动症状", "帕金森非运动症状", "帕金森早期症状"]'

    rw.llm = _LLM()
    out = rw.rewrite("帕金森病的主要症状有哪些？")
    assert out.should_rewrite is True
    assert len(out.sub_queries) == 3


def test_rewrite_llm_failure_fallback(monkeypatch):
    rw = QueryRewriter()

    class _LLM:
        def invoke_prompt(self, system, user):
            raise RuntimeError("down")

    rw.llm = _LLM()
    out = rw.rewrite("帕金森病的主要症状有哪些？")
    assert out.should_rewrite is False
    assert out.sub_queries == ["帕金森病的主要症状有哪些？"]


@pytest.mark.asyncio
async def test_arewrite_with_llm():
    rw = QueryRewriter()

    class _LLM:
        async def ainvoke_prompt(self, system, user):
            return '["子问题A", "子问题B"]'

    rw.llm = _LLM()
    out = await rw.arewrite("左旋多巴治疗帕金森的作用机制是什么？")
    assert out.sub_queries == ["子问题A", "子问题B"]


@pytest.mark.asyncio
async def test_arewrite_failure_fallback():
    rw = QueryRewriter()

    class _LLM:
        async def ainvoke_prompt(self, system, user):
            raise RuntimeError("down")

    rw.llm = _LLM()
    out = await rw.arewrite("左旋多巴治疗帕金森的作用机制是什么？")
    assert out.sub_queries == ["左旋多巴治疗帕金森的作用机制是什么？"]


def test_parse_sub_queries_no_json():
    assert QueryRewriter._parse_sub_queries("没有数组") == []
