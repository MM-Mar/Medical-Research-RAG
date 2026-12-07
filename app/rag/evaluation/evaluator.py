from __future__ import annotations
from typing import Any


class RAGASEvaluator:
    """RAGAS 评测封装 —— 四个核心指标"""

    def __init__(self) -> None:
        self._ragas = None

    def _ensure_ragas(self):
        if self._ragas is None:
            try:
                from ragas import evaluate
                from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
                self._ragas = (evaluate, [faithfulness, answer_relevancy, context_precision, context_recall])
            except ImportError:
                raise ImportError('ragas not installed. pip install ragas')
        return self._ragas

    def evaluate_single(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        contexts: list[str],
    ) -> dict[str, float]:
        evaluate_fn, metrics = self._ensure_ragas()
        from datasets import Dataset
        data = Dataset.from_dict({
            'question': [question],
            'answer': [answer],
            'ground_truth': [ground_truth],
            'contexts': [contexts],
        })
        result = evaluate_fn(data, metrics=metrics)
        return dict(result)


class SimpleEvaluator:
    """无 ragas 时的轻量评测（长度 + 覆盖率 + Guard 状态）"""

    def evaluate(self, question: str, answer: str, guard_decision: str) -> dict[str, Any]:
        return {
            'answer_length': len(answer),
            'has_evidence': '抱歉' not in answer and '暂未找到' not in answer,
            'guard_pass': guard_decision == 'pass',
            'coverage_score': self._coverage(answer),
        }

    def _coverage(self, answer: str) -> float:
        if not answer:
            return 0.0
        keywords = ['症状', '治疗', '药物', '研究', '关联', '突变', '风险']
        hits = sum(1 for kw in keywords if kw in answer)
        return round(hits / len(keywords), 2)
