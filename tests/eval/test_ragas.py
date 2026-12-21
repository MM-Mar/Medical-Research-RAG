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


def test_ragas_available_with_official_lib():
    """官方 ragas 已安装时应可导入四指标。"""
    e = RAGASEvaluator()
    assert e.ragas_available is True
    assert e.import_error is None


def test_build_llm_without_api_key(monkeypatch):
    from app.rag.evaluation import evaluator as mod

    monkeypatch.setattr(mod.settings.llm, "deepseek_api_key", "")
    assert RAGASEvaluator()._build_llm() is None


def test_build_llm_with_api_key(monkeypatch):
    from app.rag.evaluation import evaluator as mod

    monkeypatch.setattr(mod.settings.llm, "deepseek_api_key", "sk-test")
    llm = RAGASEvaluator()._build_llm()
    assert llm is not None


def test_select_metrics_empty_without_llm():
    e = RAGASEvaluator()
    # 四个指标都依赖 LLM，无 LLM 时全部不可用
    assert e._select_metrics(llm=None) == []


def test_select_metrics_drops_answer_relevancy_without_embeddings(monkeypatch):
    e = RAGASEvaluator()
    llm = e._build_llm()
    names = [m.name for m in e._select_metrics(llm, embeddings=None)]
    # answer_relevancy 依赖 embedding，无 embedding 时必须跳过
    assert "answer_relevancy" not in names
    assert {"faithfulness", "context_precision", "context_recall"} <= set(names)


def test_select_metrics_with_llm_and_embeddings():
    e = RAGASEvaluator()
    llm = e._build_llm()
    names = [m.name for m in e._select_metrics(llm)]
    assert set(names) == {"faithfulness", "answer_relevancy", "context_precision", "context_recall"}


def test_evaluate_with_ragas_uses_official_path(monkeypatch):
    """走官方 evaluate 时把结果映射回四指标；此处 mock 掉评估函数避免真实 LLM 调用。"""
    import pandas as pd

    e = RAGASEvaluator()
    fake_metrics = [
        type("M", (), {"name": "faithfulness"})(),
        type("M", (), {"name": "answer_relevancy"})(),
        type("M", (), {"name": "context_precision"})(),
        type("M", (), {"name": "context_recall"})(),
    ]

    class _Result:
        def to_pandas(self):
            return pd.DataFrame([
                {
                    "faithfulness": 0.9,
                    "answer_relevancy": 0.8,
                    "context_precision": 0.7,
                    "context_recall": 0.6,
                }
            ])

    class _Evaluate:
        def __call__(self, dataset, **kwargs):
            return _Result()

    monkeypatch.setattr(e, "_ensure_ragas", lambda: _Evaluate())
    monkeypatch.setattr(e, "_build_llm", lambda: None)
    monkeypatch.setattr(e, "_build_embeddings", lambda: None)
    # _select_metrics 依赖真实指标名，这里直接让它返回 fake_metrics
    monkeypatch.setattr(e, "_select_metrics", lambda llm, embeddings=None: fake_metrics)
    out = e.evaluate_single("q", "a", "gt", ["c"])
    assert out == {
        "faithfulness": 0.9,
        "answer_relevancy": 0.8,
        "context_precision": 0.7,
        "context_recall": 0.6,
    }


def test_evaluate_with_ragas_raises_when_no_metrics(monkeypatch):
    e = RAGASEvaluator()
    monkeypatch.setattr(e, "_build_llm", lambda: None)
    monkeypatch.setattr(e, "_build_embeddings", lambda: None)
    r = e.evaluate_single("帕金森症状", "静止性震颤", "运动症状", ["静止性震颤"])
    # 无指标可用时降级本地实现
    assert r["faithfulness"] > 0


def test_metrics_are_ragas_metric_instances():
    """回归：指标必须能被 ragas.evaluate 接受（是 ragas Metric 子类），
    否则 evaluate() 会抛 TypeError 并静默降级到本地实现。"""
    from ragas.evaluation import Metric

    e = RAGASEvaluator()
    metrics = e._select_metrics(e._build_llm())
    assert metrics
    assert all(isinstance(m, Metric) for m in metrics), [type(m) for m in metrics]


def test_embeddings_adapter_supports_langchain_protocol(monkeypatch):
    """旧式 ragas 指标需要 LangChain 风格 embedding（embed_query / embed_documents）。"""
    e = RAGASEvaluator()
    emb = e._build_embeddings()
    assert emb is not None
    assert hasattr(emb, "embed_query")
    assert hasattr(emb, "embed_documents")
    assert hasattr(emb, "embed_text")
    assert len(emb.embed_query("帕金森")) == 384
    assert len(emb.embed_documents(["a", "b"])) == 2


def test_official_evaluate_does_not_fall_back(monkeypatch):
    """确保 _evaluate_with_ragas 真正走官方实现而不是被异常吞掉。"""
    e = RAGASEvaluator()
    called = {}

    class _Result:
        def to_pandas(self):
            import pandas as pd

            return pd.DataFrame([
                {
                    "faithfulness": 0.11,
                    "answer_relevancy": 0.22,
                    "context_precision": 0.33,
                    "context_recall": 0.44,
                }
            ])

    def _fake_evaluate(dataset, metrics, **kwargs):
        called["metrics"] = metrics
        called["llm"] = kwargs.get("llm")
        return _Result()

    monkeypatch.setattr(e, "_ensure_ragas", lambda: _fake_evaluate)
    out = e._evaluate_with_ragas("q", "a", "gt", ["c"])
    assert called["metrics"], "官方 evaluate 未被调用"
    assert out == {
        "faithfulness": 0.11,
        "answer_relevancy": 0.22,
        "context_precision": 0.33,
        "context_recall": 0.44,
    }
