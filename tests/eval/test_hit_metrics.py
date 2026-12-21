from __future__ import annotations
from app.rag.evaluation.metrics import RetrievalMetrics


def test_hit_at_k():
    m = RetrievalMetrics()
    assert m.hit_at_k(["a", "b", "c"], ["c"], k=3) == 1.0
    assert m.hit_at_k(["a", "b", "c"], ["z"], k=3) == 0.0
    assert m.hit_at_k([], ["c"], k=3) == 0.0


def test_recall_at_k():
    m = RetrievalMetrics()
    assert m.recall_at_k(["a", "b", "c"], ["a", "c"], k=2) == 0.5
    assert m.recall_at_k(["a", "b"], ["a", "b"], k=5) == 1.0


def test_mrr_at_k():
    m = RetrievalMetrics()
    assert m.mrr_at_k(["a", "b", "c"], ["b"]) == 0.5
    assert m.mrr_at_k(["a", "b"], ["z"]) == 0.0


def test_evaluate_dataset():
    m = RetrievalMetrics()
    samples = [
        {"ranked_doc_ids": ["a", "b"], "relevant_doc_ids": ["a"]},
        {"ranked_doc_ids": ["b", "c"], "relevant_doc_ids": ["c"]},
    ]
    res = m.evaluate_dataset(samples, k=2)
    assert res["hit@k"] == 1.0
    assert res["recall@k"] == 1.0
    assert res["mrr@k"] == 0.75
    assert res["count"] == 2
