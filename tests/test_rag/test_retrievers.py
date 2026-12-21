from __future__ import annotations

import pytest

from app.core.entities import RetrievedChunk, ResolvedTerm


class _FakeVS:
    def __init__(self):
        self.rows = [
            ("c1", "帕金森病典型症状：静止性震颤", {"doc_name": "parkinsons_overview", "doc_id": "d1", "chunk_index": 0}),
            ("c2", "左旋多巴是多巴胺前体", {"doc_name": "levodopa_mechanism", "doc_id": "d2", "chunk_index": 0}),
        ]

    def query(self, query_text, n_results=10, where=None):
        ids = [r[0] for r in self.rows[:n_results]]
        docs = [r[1] for r in self.rows[:n_results]]
        metas = [r[2] for r in self.rows[:n_results]]
        dists = [0.1 * (i + 1) for i in range(len(ids))]
        return {"ids": [ids], "documents": [docs], "metadatas": [metas], "distances": [dists]}

    def count(self):
        return len(self.rows)


def test_vector_retriever(monkeypatch):
    from app.rag.retriever import vector_retriever as mod

    monkeypatch.setattr(mod, "get_vectorstore", lambda: _FakeVS())
    retriever = mod.VectorRetriever(top_k=5)
    chunks = retriever.retrieve("帕金森症状")
    assert len(chunks) == 2
    assert chunks[0].source == "vector"
    assert chunks[0].doc_name == "parkinsons_overview"
    assert chunks[0].score > 0


def test_vector_retriever_error(monkeypatch):
    from app.rag.retriever import vector_retriever as mod

    class _Boom:
        def query(self, **kwargs):
            raise RuntimeError("chroma down")

    monkeypatch.setattr(mod, "get_vectorstore", lambda: _Boom())
    assert mod.VectorRetriever().retrieve("q") == []


def test_keyword_retriever(monkeypatch):
    from app.rag.retriever import keyword_retriever as mod

    monkeypatch.setattr(mod, "get_vectorstore", lambda: _FakeVS())
    retriever = mod.KeywordRetriever(top_k=5)
    chunks = retriever.retrieve("帕金森 症状")
    assert chunks
    assert all(c.source == "keyword" for c in chunks)
    assert all(c.score > 0 for c in chunks)


def test_keyword_retriever_error(monkeypatch):
    from app.rag.retriever import keyword_retriever as mod

    class _Boom:
        def query(self, **kwargs):
            raise RuntimeError("chroma down")

    monkeypatch.setattr(mod, "get_vectorstore", lambda: _Boom())
    assert mod.KeywordRetriever().retrieve("q") == []


def test_keyword_extract_and_score():
    from app.rag.retriever.keyword_retriever import KeywordRetriever

    kws = KeywordRetriever._extract_keywords("帕金森病的症状是什么？")
    assert "帕金森病" in kws or any("帕金森" in k for k in kws)
    assert KeywordRetriever._bm25_like_score("帕金森病的症状是什么", kws) > 0
    assert KeywordRetriever._bm25_like_score("无关内容", kws) == 0


@pytest.mark.asyncio
async def test_multi_channel_engine(monkeypatch):
    from app.rag.retriever import keyword_retriever, vector_retriever
    from app.rag.retriever.retrieval_engine import MultiChannelRetrievalEngine

    monkeypatch.setattr(vector_retriever, "get_vectorstore", lambda: _FakeVS())
    monkeypatch.setattr(keyword_retriever, "get_vectorstore", lambda: _FakeVS())
    engine = MultiChannelRetrievalEngine()
    term = ResolvedTerm(alias="pd", standard="帕金森", entity_type="disease", source="dictionary", confidence=1.0)
    fused = await engine.retrieve("帕金森症状", resolved_terms=[term])
    assert fused
    assert len(fused) <= engine.budget.fusion_top_k


@pytest.mark.asyncio
async def test_multi_channel_engine_channels_subset(monkeypatch):
    from app.rag.retriever import keyword_retriever, vector_retriever
    from app.rag.retriever.retrieval_engine import MultiChannelRetrievalEngine

    monkeypatch.setattr(vector_retriever, "get_vectorstore", lambda: _FakeVS())
    monkeypatch.setattr(keyword_retriever, "get_vectorstore", lambda: _FakeVS())
    engine = MultiChannelRetrievalEngine()
    fused = await engine.retrieve("帕金森症状", channels=["vector"])
    assert fused
