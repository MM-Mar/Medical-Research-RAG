from __future__ import annotations

from app.rag.evaluation.evaluator import RAGASEvaluator, SimpleEvaluator


def test_local_faithfulness():
    e = RAGASEvaluator(use_ragas=False)
    r = e.evaluate_local(
        "帕金森症状",
        "帕金森病的典型症状包括静止性震颤和肌强直",
        "帕金森病以运动症状为主",
        ["帕金森病典型运动症状：静止性震颤、肌强直、运动迟缓"],
    )
    assert 0.0 <= r["faithfulness"] <= 1.0
    assert 0.0 <= r["answer_relevancy"] <= 1.0
    assert 0.0 <= r["context_precision"] <= 1.0
    assert 0.0 <= r["context_recall"] <= 1.0


def test_local_empty_inputs():
    e = RAGASEvaluator(use_ragas=False)
    r = e.evaluate_local("q", "", "gt", [])
    assert r["faithfulness"] == 0.0
    assert r["answer_relevancy"] == 0.0
    assert r["context_precision"] == 0.0
    assert r["context_recall"] == 0.0


def test_evaluate_single_falls_back_when_ragas_missing(monkeypatch):
    e = RAGASEvaluator(use_ragas=True)

    def _boom():
        raise ImportError("ragas missing")

    monkeypatch.setattr(e, "_ensure_ragas", _boom)
    r = e.evaluate_single("帕金森症状", "静止性震颤", "运动症状", ["静止性震颤"])
    assert set(r) == {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}


def test_evaluate_dataset_average():
    e = RAGASEvaluator(use_ragas=False)
    samples = [
        {"question": "q1", "answer": "a1", "ground_truth": "g1", "contexts": ["c1"]},
        {"question": "q2", "answer": "a2", "ground_truth": "g2", "contexts": ["c2"]},
    ]
    summary = e.evaluate_dataset(samples)
    assert set(summary) == {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}
    assert all(0.0 <= v <= 1.0 for v in summary.values())


def test_evaluate_dataset_empty():
    summary = RAGASEvaluator(use_ragas=False).evaluate_dataset([])
    assert summary["faithfulness"] == 0.0


def test_simple_evaluator():
    r = SimpleEvaluator().evaluate("q", "帕金森的症状包括震颤，治疗常用左旋多巴", "pass")
    assert r["has_evidence"] is True
    assert r["guard_pass"] is True
    assert r["coverage_score"] > 0
