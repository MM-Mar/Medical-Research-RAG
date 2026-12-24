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
    assert len(fused) <= engine.budget.candidate_limit


@pytest.mark.asyncio
async def test_multi_channel_engine_channels_subset(monkeypatch):
    from app.rag.retriever import keyword_retriever, vector_retriever
    from app.rag.retriever.retrieval_engine import MultiChannelRetrievalEngine

    monkeypatch.setattr(vector_retriever, "get_vectorstore", lambda: _FakeVS())
    monkeypatch.setattr(keyword_retriever, "get_vectorstore", lambda: _FakeVS())
    engine = MultiChannelRetrievalEngine()
    fused = await engine.retrieve("帕金森症状", channels=["vector"])
    assert fused


def test_keyword_extract_splits_chinese_sentence():
    """回归：中文长句不能被当成单个 token（此前导致关键词通道几乎全空）。"""
    from app.rag.retriever.keyword_retriever import KeywordRetriever

    kws = KeywordRetriever._extract_keywords("帕金森病的主要症状有哪些？")
    assert "帕金森病的主要症状有哪些" not in kws
    assert any("帕金森" in k for k in kws)
    assert "症状" in kws
    # 英文/数字保持整词
    kws2 = KeywordRetriever._extract_keywords("LRRK2 基因突变与帕金森的关系")
    assert "LRRK2" in kws2
    assert "帕金森" in kws2


def test_keyword_extract_dedup_and_short():
    from app.rag.retriever.keyword_retriever import KeywordRetriever

    kws = KeywordRetriever._extract_keywords("PD PD 症状")
    assert len(kws) == len({k.lower() for k in kws})
    assert all(len(k) >= 2 for k in kws)


def test_keyword_channel_recalls_for_all_dataset_questions(monkeypatch):
    """关键词通道对评测集 5 条问题都应有召回（此前只有 1 条）。"""
    from app.rag.retriever import keyword_retriever as mod

    class _DocVS:
        rows = [
            ("c1", "帕金森病典型症状：静止性震颤、肌强直、运动迟缓", {"doc_name": "parkinsons_overview", "doc_id": "d1", "chunk_index": 0}),
            ("c2", "左旋多巴是多巴胺前体，可透过血脑屏障治疗帕金森", {"doc_name": "levodopa_mechanism", "doc_id": "d2", "chunk_index": 0}),
            ("c3", "LRRK2 基因突变与帕金森病的关系", {"doc_name": "lrrk2_pd", "doc_id": "d3", "chunk_index": 0}),
            ("c4", "阿尔茨海默病与帕金森病的区别", {"doc_name": "pd_vs_ad", "doc_id": "d4", "chunk_index": 0}),
            ("c5", "阿尔茨海默病的主要特征：认知障碍与记忆减退", {"doc_name": "alzheimers_overview", "doc_id": "d5", "chunk_index": 0}),
        ]

        def query(self, query_text, n_results=10, where=None):
            return {
                "ids": [[r[0] for r in self.rows]],
                "documents": [[r[1] for r in self.rows]],
                "metadatas": [[r[2] for r in self.rows]],
                "distances": [[0.1, 0.2, 0.3, 0.4, 0.5]],
            }

    monkeypatch.setattr(mod, "get_vectorstore", lambda: _DocVS())
    retriever = mod.KeywordRetriever(top_k=10)
    questions = [
        "帕金森病的主要症状有哪些？",
        "左旋多巴治疗帕金森的作用机制",
        "LRRK2 基因突变与帕金森的关系",
        "阿尔茨海默病和帕金森病有什么区别？",
        "阿尔茨海默病有哪些主要特征？",
    ]
    assert all(len(retriever.retrieve(q)) > 0 for q in questions)
