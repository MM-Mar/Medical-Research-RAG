from __future__ import annotations

import pytest

from app.infra.embedding import EmbeddingClient, HashingEmbeddings
from app.infra.rerank import RerankClient
from app.core.entities import RetrievedChunk


def test_hashing_embeddings_deterministic():
    e = HashingEmbeddings(dim=128)
    a = e.embed_query("帕金森病的症状")
    b = e.embed_query("帕金森病的症状")
    assert a == b
    assert len(a) == 128


def test_hashing_embeddings_similarity():
    import numpy as np

    e = HashingEmbeddings(dim=256)
    q = np.array(e.embed_query("帕金森病的主要症状"))
    related = np.array(e.embed_query("帕金森病的症状包括震颤"))
    unrelated = np.array(e.embed_query("今天天气很好"))
    assert float(q @ related) > float(q @ unrelated)


def test_hashing_embeddings_empty_text():
    e = HashingEmbeddings(dim=64)
    vec = e.embed_query("")
    assert len(vec) == 64
    assert all(v == 0 for v in vec)


@pytest.mark.asyncio
async def test_hashing_embeddings_async():
    e = HashingEmbeddings(dim=64)
    docs = await e.aembed_documents(["a", "b"])
    assert len(docs) == 2
    assert await e.aembed_query("a") == docs[0]


def test_embedding_client_tfidf_provider(monkeypatch):
    from app.infra import embedding as mod

    monkeypatch.setattr(mod.settings.embedding, "embedding_provider", "tfidf")
    monkeypatch.setattr(mod.settings.embedding, "embedding_dim", 64)
    client = EmbeddingClient()
    assert len(client.embed("测试")) == 64
    assert len(client.embed_batch(["a", "b"])) == 2


@pytest.mark.asyncio
async def test_embedding_client_async(monkeypatch):
    from app.infra import embedding as mod

    monkeypatch.setattr(mod.settings.embedding, "embedding_provider", "tfidf")
    monkeypatch.setattr(mod.settings.embedding, "embedding_dim", 64)
    client = EmbeddingClient()
    assert len(await client.aembed("测试")) == 64
    assert len(await client.aembed_batch(["a"])) == 1


def test_rerank_client_noop():
    r = RerankClient()
    r.provider = "noop"
    chunks = [
        RetrievedChunk(id="1", text="a", score=0.2, source="vector", doc_name="d", doc_id="d1"),
        RetrievedChunk(id="2", text="b", score=0.9, source="vector", doc_name="d", doc_id="d1"),
    ]
    out = r.rerank("q", chunks, top_n=1)
    assert len(out) == 1
    assert out[0].id == "1"


def test_rerank_client_empty():
    r = RerankClient()
    r.provider = "noop"
    assert r.rerank("q", []) == []
