from __future__ import annotations
from typing import Any


class RetrievalMetrics:
    """自建检索指标 —— Hit@K / Recall@K / MRR@K。

    输入：每个查询的 ranked_doc_ids（按相关性排序的文档名）与 relevant_doc_ids（标准答案相关文档）。
    """

    @staticmethod
    def hit_at_k(ranked: list[str], relevant: list[str], k: int = 5) -> float:
        if not relevant:
            return 0.0
        top = set(ranked[:k])
        return 1.0 if top & set(relevant) else 0.0

    @staticmethod
    def recall_at_k(ranked: list[str], relevant: list[str], k: int = 5) -> float:
        if not relevant:
            return 0.0
        top = set(ranked[:k])
        return len(top & set(relevant)) / len(set(relevant))

    @staticmethod
    def mrr_at_k(ranked: list[str], relevant: list[str], k: int = 10) -> float:
        relevant_set = set(relevant)
        for i, doc in enumerate(ranked[:k], start=1):
            if doc in relevant_set:
                return 1.0 / i
        return 0.0

    def evaluate_dataset(
        self, samples: list[dict[str, Any]], ranked_key: str = "ranked_doc_ids", k: int = 5
    ) -> dict[str, float]:
        if not samples:
            return {"hit@k": 0.0, "recall@k": 0.0, "mrr@k": 0.0, "count": 0}
        hits = recalls = mrrs = 0.0
        for s in samples:
            ranked = s.get(ranked_key, [])
            relevant = s.get("relevant_doc_ids", [])
            hits += self.hit_at_k(ranked, relevant, k)
            recalls += self.recall_at_k(ranked, relevant, k)
            mrrs += self.mrr_at_k(ranked, relevant, k)
        n = len(samples)
        return {
            "hit@k": round(hits / n, 4),
            "recall@k": round(recalls / n, 4),
            "mrr@k": round(mrrs / n, 4),
            "count": n,
        }
