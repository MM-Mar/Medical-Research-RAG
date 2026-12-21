from __future__ import annotations

import pytest

from app.core.entities import RetrievedChunk
from app.rag.source import (
    CitationContextEnricher,
    CitationMarkup,
    GroundingChunksAssembler,
    SourcesAssembler,
)


def _chunk(cid, text, score, doc_id, doc_name, source="vector"):
    return RetrievedChunk(
        id=cid,
        text=text,
        score=score,
        source=source,
        doc_name=doc_name,
        doc_id=doc_id,
    )


def test_sources_assembler_dedup_by_doc_keeps_best():
    chunks = [
        _chunk("1", "低分片段", 0.3, "doc-a", "docA"),
        _chunk("2", "高分片段", 0.9, "doc-a", "docA"),
        _chunk("3", "另一文档", 0.5, "doc-b", "docB"),
    ]
    sources = SourcesAssembler().assemble(chunks)
    assert [s.source_id for s in sources] == ["doc-a", "doc-b"]
    assert len(sources) == 2


def test_sources_assembler_empty():
    assert SourcesAssembler().assemble([]) == []
    assert SourcesAssembler().assemble({}) == []


def test_sources_assembler_graph_channel():
    chunk = RetrievedChunk(
        id="g1",
        text="gene=disease",
        score=0.7,
        source="medical-graph",
        doc_name="graph:GENE_DISEASE",
        doc_id="graph:GENE_DISEASE:LRRK2",
        graph_path="GENE_DISEASE",
    )
    sources = SourcesAssembler().assemble([chunk])
    assert sources[0].source_type == "medical-graph"
    assert sources[0].graph_path == "GENE_DISEASE"


def test_to_citations_sequential_index():
    sources = SourcesAssembler().assemble(
        [_chunk("1", "a", 0.9, "d1", "A"), _chunk("2", "b", 0.5, "d2", "B")]
    )
    citations = SourcesAssembler().to_citations(sources)
    assert [c["citation_index"] for c in citations] == [1, 2]
    assert citations[0]["source_display"] == "A"


def test_grounding_chunks_max_8():
    chunks = [_chunk(str(i), f"text{i}", 0.5, f"d{i}", f"doc{i}") for i in range(12)]
    grounding = GroundingChunksAssembler().assemble(chunks)
    assert len(grounding) == 8
    assert grounding[0]["doc_name"] == "doc0"


def test_citation_markup_strip():
    text = "结论 [1](#cite-1) 与 [2](#cite-2)。"
    assert CitationMarkup.strip(text).strip() == "结论  与 。"
    assert CitationMarkup.extract_indices(text) == [1, 2]


def test_citation_context_enricher():
    sources = SourcesAssembler().assemble([_chunk("1", "x", 0.9, "d1", "A")])
    enricher = CitationContextEnricher()
    ctx = '<content type="kb" data-ragent-doc-id="d1">\n正文\n</content>'
    out = enricher.enrich(ctx, sources)
    assert 'ref="1"' in out
    assert "data-ragent-doc-id" not in out
    stripped = enricher.strip_doc_id_anchors(ctx)
    assert "data-ragent-doc-id" not in stripped
    assert "ref=" not in stripped
    # 未知 doc_id 只抹锚点不注入编号
    unknown = enricher.enrich(ctx, [])
    assert "data-ragent-doc-id" not in unknown
    assert "ref=" not in unknown


@pytest.mark.asyncio
async def test_generate_node_uses_sources_assembler(monkeypatch):
    """generate_answer 的 citations 应来自 SourcesAssembler（按文档去重）。"""
    from app.rag.service.nodes import RagNodes

    nodes = RagNodes()

    async def fake_agenerate(question, chunks, history=""):
        return "答案 [1]"  # noqa: ARG001

    monkeypatch.setattr(nodes.generator, "agenerate", fake_agenerate)
    chunks = [
        _chunk("1", "低分", 0.3, "doc-a", "docA"),
        _chunk("2", "高分", 0.9, "doc-a", "docA"),
        _chunk("3", "其他", 0.6, "doc-b", "docB"),
    ]
    state = {
        "question": "q",
        "normalized_question": "q",
        "reranked_chunks": chunks,
    }
    out = await nodes.generate_answer(state)
    assert out["answer"] == "答案 [1]"
    assert [c["source_id"] for c in out["citations"]] == ["doc-a", "doc-b"]
