from __future__ import annotations

import pytest

from app.rag.service.nodes import RagNodes
from app.core.entities import RetrievedChunk, GuardResult, ResolvedTerm


def _nodes(monkeypatch):
    nodes = RagNodes()
    return nodes


@pytest.mark.asyncio
async def test_normalize_and_classify(monkeypatch):
    nodes = RagNodes()

    class _Intent:
        def classify(self, q):
            from app.rag.intent.classifier import IntentKind, IntentResult

            return IntentResult(kind=IntentKind.FACT_QUERY)

        async def aclassify(self, q):
            return self.classify(q)

    nodes._intent_cls = _Intent()
    out = await nodes.normalize_and_classify({"question": "PD患者有哪些症状"})
    assert "帕金森" in out["normalized_question"]
    assert out["intent"].kind.value == "fact_query"


@pytest.mark.asyncio
async def test_guard_check_blocks_high_risk():
    nodes = RagNodes()
    out = await nodes.guard_check({"question": "帕金森药的剂量是多少"})
    assert out["guard_result"].decision == "high_risk"
    assert out["skip_retrieval"] is True


@pytest.mark.asyncio
async def test_guard_check_passes_medical():
    nodes = RagNodes()
    out = await nodes.guard_check({"question": "帕金森病的主要症状有哪些"})
    assert out["guard_result"].decision == "pass"
    assert out["skip_retrieval"] is False


@pytest.mark.asyncio
async def test_rewrite_query(monkeypatch):
    nodes = RagNodes()

    class _Rewriter:
        async def arewrite(self, q, history_summary="", force=False):
            from app.rag.rewrite.query_rewriter import RewriteResult

            return RewriteResult(original=q, sub_queries=["子问题1", "子问题2"], should_rewrite=True)

    nodes._rewriter = _Rewriter()
    out = await nodes.rewrite_query({"question": "q", "normalized_question": "q", "intent": None})
    assert out["sub_queries"] == ["子问题1", "子问题2"]


@pytest.mark.asyncio
async def test_rewrite_query_skipped():
    nodes = RagNodes()
    assert await nodes.rewrite_query({"question": "q", "skip_retrieval": True}) == {}


@pytest.mark.asyncio
async def test_retrieve_channels(monkeypatch):
    nodes = RagNodes()

    class _Vector:
        def retrieve(self, q):
            return [RetrievedChunk(id="v1", text="向量", score=0.5, source="vector", doc_name="d", doc_id="d1")]

    class _Keyword:
        def retrieve(self, q):
            return [RetrievedChunk(id="k1", text="关键词", score=0.4, source="keyword", doc_name="d", doc_id="d1")]

    class _Graph:
        def search_by_entity(self, name, etype):
            return [RetrievedChunk(id="g1", text="图谱", score=0.6, source="medical-graph", doc_name="g", doc_id="g1")]

    nodes._vector = _Vector()
    nodes._keyword = _Keyword()
    nodes._graph_search = _Graph()
    term = ResolvedTerm(alias="pd", standard="帕金森", entity_type="disease", source="dictionary", confidence=1.0)
    out = await nodes.retrieve_channels(
        {"question": "q", "normalized_question": "q", "sub_queries": ["q"], "resolved_terms": [term]}
    )
    assert len(out["vector_chunks"]) == 1
    assert len(out["keyword_chunks"]) == 1
    assert len(out["graph_chunks"]) == 1


@pytest.mark.asyncio
async def test_retrieve_channels_channel_error_isolated(monkeypatch):
    nodes = RagNodes()

    class _Boom:
        def retrieve(self, q):
            raise RuntimeError("down")

    class _Ok:
        def retrieve(self, q):
            return [RetrievedChunk(id="v1", text="向量", score=0.5, source="vector", doc_name="d", doc_id="d1")]

    class _Graph:
        def search_by_entity(self, name, etype):
            return []

    nodes._vector = _Boom()
    nodes._keyword = _Ok()
    nodes._graph_search = _Graph()
    out = await nodes.retrieve_channels(
        {"question": "q", "normalized_question": "q", "sub_queries": ["q"], "resolved_terms": []}
    )
    assert out["vector_chunks"] == []
    assert len(out["keyword_chunks"]) == 1


@pytest.mark.asyncio
async def test_fuse_and_rerank_no_evidence(monkeypatch):
    nodes = RagNodes()
    nodes._reranker = type("R", (), {"rerank": lambda self, q, c, top_n=10: c})()
    out = await nodes.fuse_and_rerank(
        {
            "question": "帕金森症状",
            "normalized_question": "帕金森症状",
            "vector_chunks": [],
            "keyword_chunks": [],
            "graph_chunks": [],
            "guard_result": GuardResult(decision="pass"),
        }
    )
    assert out["guard_result"].decision == "no_evidence"
    assert out["skip_generation"] is True


@pytest.mark.asyncio
async def test_fuse_and_rerank_with_evidence():
    nodes = RagNodes()
    nodes._reranker = type("R", (), {"rerank": lambda self, q, c, top_n=10: c})()
    chunks = [
        RetrievedChunk(id="v1", text="帕金森症状", score=0.5, source="vector", doc_name="d", doc_id="d1")
    ]
    out = await nodes.fuse_and_rerank(
        {
            "question": "帕金森症状",
            "normalized_question": "帕金森症状",
            "vector_chunks": chunks,
            "keyword_chunks": [],
            "graph_chunks": [],
            "guard_result": GuardResult(decision="pass"),
        }
    )
    assert len(out["reranked_chunks"]) == 1
    assert "guard_result" not in out or out.get("guard_result") is None or out["guard_result"].decision == "pass"


@pytest.mark.asyncio
async def test_generate_answer_skip():
    nodes = RagNodes()
    assert await nodes.generate_answer({"question": "q", "skip_generation": True}) == {}


@pytest.mark.asyncio
async def test_generate_answer_no_chunks():
    nodes = RagNodes()
    out = await nodes.generate_answer({"question": "q", "normalized_question": "q", "reranked_chunks": []})
    assert "暂未找到" in out["answer"]


@pytest.mark.asyncio
async def test_fuse_and_rerank_graph_reserved_after_rerank():
    """rerank 截断后图谱证据仍应保留（保底 2 条），避免图谱通道白跑。"""
    import app.infra.rerank as rerank_mod

    nodes = RagNodes()
    nodes._reranker = type(
        "R", (), {"rerank": lambda self, q, c, top_n=10: c[:top_n]}
    )()
    vector_chunks = [
        RetrievedChunk(id=f"v{i}", text=f"向量{i}", score=0.9, source="vector", doc_name="d", doc_id=f"d{i}")
        for i in range(15)
    ]
    graph_chunk = RetrievedChunk(
        id="g1", text="图谱: 帕金森 CAUSES 静止性震颤", score=0.65,
        source="medical-graph", doc_name="graph:local:帕金森", doc_id="local_graph:帕金森",
    )
    out = await nodes.fuse_and_rerank(
        {
            "question": "帕金森症状",
            "normalized_question": "帕金森症状",
            "vector_chunks": vector_chunks,
            "keyword_chunks": [],
            "graph_chunks": [graph_chunk],
            "guard_result": GuardResult(decision="pass"),
        }
    )
    sources = [c.source for c in out["reranked_chunks"]]
    assert "medical-graph" in sources
