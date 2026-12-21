from __future__ import annotations
import json
import math
import re
from typing import Any

from app.infra.logger import logger


def _tokenize(text: str) -> set[str]:
    """中英混合分词：英文/数字按词，中文按 2-gram。"""
    text = (text or "").lower()
    words = set(re.findall(r"[a-z0-9][a-z0-9\-]*", text))
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    grams = {"".join(cjk[i : i + 2]) for i in range(max(0, len(cjk) - 1))}
    return words | grams


class RAGASEvaluator:
    """RAGAS 四维度评测 —— 优先使用 ragas 库，不可用时降级到本地 LLM-free 近似实现。

    指标：faithfulness / answer_relevancy / context_precision / context_recall。
    本地降级实现基于 token 覆盖率 + 关键词重合，不调用 LLM，保证离线可跑。
    """

    def __init__(self, use_ragas: bool = True) -> None:
        self._ragas = None
        self.use_ragas = use_ragas

    def _ensure_ragas(self):
        if not self.use_ragas:
            raise ImportError("ragas disabled")
        if self._ragas is None:
            from ragas import evaluate
            from ragas.metrics import (
                answer_relevancy,
                context_precision,
                context_recall,
                faithfulness,
            )

            self._ragas = (
                evaluate,
                [faithfulness, answer_relevancy, context_precision, context_recall],
            )
        return self._ragas

    # ---------- 本地近似实现（无 LLM 依赖） ----------

    @staticmethod
    def _faithfulness(answer: str, contexts: list[str]) -> float:
        answer_tokens = _tokenize(answer)
        if not answer_tokens:
            return 0.0
        context_tokens = set()
        for c in contexts:
            context_tokens |= _tokenize(c)
        if not context_tokens:
            return 0.0
        return round(len(answer_tokens & context_tokens) / len(answer_tokens), 4)

    @staticmethod
    def _answer_relevancy(question: str, answer: str) -> float:
        q_tokens = _tokenize(question)
        a_tokens = _tokenize(answer)
        if not q_tokens or not a_tokens:
            return 0.0
        return round(len(q_tokens & a_tokens) / len(q_tokens), 4)

    @staticmethod
    def _context_recall(ground_truth: str, contexts: list[str]) -> float:
        gt_tokens = _tokenize(ground_truth)
        if not gt_tokens:
            return 0.0
        context_tokens = set()
        for c in contexts:
            context_tokens |= _tokenize(c)
        return round(len(gt_tokens & context_tokens) / len(gt_tokens), 4)

    @staticmethod
    def _context_precision(question: str, contexts: list[str]) -> float:
        q_tokens = _tokenize(question)
        if not q_tokens or not contexts:
            return 0.0
        scores = []
        for c in contexts:
            c_tokens = _tokenize(c)
            scores.append(len(q_tokens & c_tokens) / len(q_tokens) if q_tokens else 0.0)
        # 按相关性加权平均（位置越靠前权重越高）
        weights = [1.0 / math.log2(i + 2) for i in range(len(scores))]
        weighted = sum(s * w for s, w in zip(scores, weights)) / sum(weights)
        return round(weighted, 4)

    def evaluate_local(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        contexts: list[str],
    ) -> dict[str, float]:
        return {
            "faithfulness": self._faithfulness(answer, contexts),
            "answer_relevancy": self._answer_relevancy(question, answer),
            "context_precision": self._context_precision(question, contexts),
            "context_recall": self._context_recall(ground_truth, contexts),
        }

    def evaluate_single(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        contexts: list[str],
    ) -> dict[str, float]:
        try:
            evaluate_fn, metrics = self._ensure_ragas()
            from datasets import Dataset

            data = Dataset.from_dict(
                {
                    "question": [question],
                    "answer": [answer],
                    "ground_truth": [ground_truth],
                    "contexts": [contexts],
                }
            )
            result = evaluate_fn(data, metrics=metrics)
            return {k: float(v) for k, v in dict(result).items() if isinstance(v, (int, float))}
        except Exception as e:
            logger.debug(f"ragas unavailable ({type(e).__name__}: {e}), using local evaluator")
            return self.evaluate_local(question, answer, ground_truth, contexts)

    def evaluate_dataset(self, samples: list[dict[str, Any]]) -> dict[str, float]:
        """批量评测：samples 每项含 question/answer/ground_truth/contexts。"""
        if not samples:
            return {
                "faithfulness": 0.0,
                "answer_relevancy": 0.0,
                "context_precision": 0.0,
                "context_recall": 0.0,
            }
        totals = {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
        }
        for s in samples:
            r = self.evaluate_single(
                s.get("question", ""),
                s.get("answer", ""),
                s.get("ground_truth", ""),
                s.get("contexts", []) or [],
            )
            for k in totals:
                totals[k] += float(r.get(k, 0.0))
        n = len(samples)
        return {k: round(v / n, 4) for k, v in totals.items()}


class SimpleEvaluator:
    """无 ragas 时的轻量评测（长度 + 覆盖率 + Guard 状态）"""

    def evaluate(self, question: str, answer: str, guard_decision: str) -> dict[str, Any]:
        return {
            "answer_length": len(answer),
            "has_evidence": "抱歉" not in answer and "暂未找到" not in answer,
            "guard_pass": guard_decision == "pass",
            "coverage_score": self._coverage(answer),
        }

    def _coverage(self, answer: str) -> float:
        if not answer:
            return 0.0
        keywords = ["症状", "治疗", "药物", "研究", "关联", "突变", "风险"]
        hits = sum(1 for kw in keywords if kw in answer)
        return round(hits / len(keywords), 2)
