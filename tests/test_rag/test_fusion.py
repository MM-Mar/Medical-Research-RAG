from __future__ import annotations

import pytest

from app.rag.retriever.fusion import DEFAULT_WEIGHTS, RRFusion
from app.core.entities import RetrievedChunk


def _chunk(cid, score=0.5, text="t"):
    return RetrievedChunk(
        id=cid, text=text, score=score, source="vector", doc_name="doc", doc_id="d"
    )


def test_default_weights_match_plan():
    """与 PLAN 对齐: vector=1.0, keyword=0.8, medical-graph=1.2。"""
    assert DEFAULT_WEIGHTS["vector"] == 1.0
    assert DEFAULT_WEIGHTS["keyword"] == 0.8
    assert DEFAULT_WEIGHTS["medical-graph"] == 1.2


def test_rrf_respects_channel_weights():
    fusion = RRFusion()
    # a 只在低权重通道，b 在高权重通道且排名相同
    result = fusion.fuse(
        {
            "vector": [_chunk("b")],
            "keyword": [_chunk("a")],
        }
    )
    assert [c.id for c in result] == ["b", "a"]


def test_rrf_merges_same_chunk_across_channels():
    fusion = RRFusion()
    result = fusion.fuse(
        {
            "vector": [_chunk("x")],
            "keyword": [_chunk("x")],
        }
    )
    assert len(result) == 1
    assert result[0].id == "x"
    # 两个通道得分累加，应高于单通道
    single = fusion.fuse({"vector": [_chunk("x")]})
    assert result[0].score > single[0].score


def test_rrf_top_k_and_score_bounds():
    fusion = RRFusion()
    chunks = [_chunk(f"c{i}") for i in range(30)]
    result = fusion.fuse({"vector": chunks}, top_k=10)
    assert len(result) == 10
    assert all(0.0 <= c.score <= 1.0 for c in result)


def test_rrf_empty():
    assert RRFusion().fuse({}) == []


def test_rrf_graph_channel_reserve():
    """图谱通道结果少，RRF 排名靠后被 vector 挤出 top_k 时，保底进入融合结果。"""
    fusion = RRFusion(graph_channel_reserve=2)
    vector_chunks = [_chunk(f"v{i}") for i in range(30)]
    graph_chunk = RetrievedChunk(
        id="g1", text="图谱命中", score=0.65, source="medical-graph",
        doc_name="graph:local:帕金森", doc_id="local_graph:帕金森",
    )
    fused = fusion.fuse(
        {"vector": vector_chunks, "medical-graph": [graph_chunk]}, top_k=5
    )
    assert len(fused) == 5
    assert any(c.source == "medical-graph" for c in fused)


def test_rrf_graph_channel_reserve_disabled():
    # 图谱权重较低时天然排不到前列，关闭保底后不应出现在 top_k
    fusion = RRFusion(graph_channel_reserve=0, weights={"vector": 1.0, "medical-graph": 0.05})
    vector_chunks = [_chunk(f"v{i}") for i in range(30)]
    graph_chunk = RetrievedChunk(
        id="g1", text="图谱命中", score=0.65, source="medical-graph",
        doc_name="graph:local:帕金森", doc_id="local_graph:帕金森",
    )
    fused = fusion.fuse({"vector": vector_chunks, "medical-graph": [graph_chunk]}, top_k=5)
    assert all(c.source != "medical-graph" for c in fused)
