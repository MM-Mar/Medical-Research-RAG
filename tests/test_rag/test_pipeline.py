from __future__ import annotations

import pytest

from app.rag.ingestion.nodes.chunker import chunk_text
from app.rag.ingestion.pipeline import IngestionEngine
from app.rag.ingestion.nodes import (
    ChunkerNode,
    EnhancerNode,
    EnricherNode,
    IndexerNode,
    ParserNode,
)
from app.rag.parser.base import DocumentSource


def test_chunk_text_basic():
    text = "第一段。" * 50 + "\n\n" + "第二段。" * 50
    chunks = chunk_text(text, chunk_size=50, overlap=5)
    assert len(chunks) >= 1
    assert all(c.strip() for c in chunks)


def test_chunk_text_empty():
    assert chunk_text("") == []
    assert chunk_text("   ") == []


@pytest.mark.asyncio
async def test_ingestion_engine_end_to_end(tmp_path, monkeypatch):
    p = tmp_path / "sample.txt"
    p.write_text("帕金森病的主要症状包括静止性震颤和肌强直。\n\n左旋多巴是治疗帕金森病的常用药物。", encoding="utf-8")

    indexed = {}

    class _FakeVS:
        def upsert(self, ids, texts, metadatas=None, embeddings=None):
            indexed["ids"] = ids
            indexed["texts"] = texts

    import app.infra.vectorstore as vs_module

    monkeypatch.setattr(vs_module, "get_vectorstore", lambda: _FakeVS())

    engine = IngestionEngine(
        nodes=[ParserNode(), ChunkerNode(), EnhancerNode(), EnricherNode(), IndexerNode()]
    )
    results = await engine.run([DocumentSource(doc_name=p.name, path=str(p), doc_type="text")])
    assert len(results) == 1
    r = results[0]
    assert r.status == "succeeded", r.error
    assert r.chunks >= 1
    assert set(r.node_results) == {"parser", "chunker", "enhancer", "enricher", "indexer"}
    assert indexed["ids"] and len(indexed["ids"]) == len(indexed["texts"])


@pytest.mark.asyncio
async def test_ingestion_missing_file_fails(tmp_path, monkeypatch):
    class _FakeVS:
        def upsert(self, *a, **k):
            pass

    import app.infra.vectorstore as vs_module

    monkeypatch.setattr(vs_module, "get_vectorstore", lambda: _FakeVS())
    engine = IngestionEngine(nodes=[ParserNode(), ChunkerNode()])
    results = await engine.run([DocumentSource(doc_name="nope.txt", path=str(tmp_path / "nope.txt"), doc_type="text")])
    r = results[0]
    assert r.status == "failed"
