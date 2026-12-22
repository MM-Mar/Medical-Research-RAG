from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import asyncio
import json

from app.rag.evaluation.metrics import RetrievalMetrics


async def run_ablation(dataset_path: str = "tests/eval/eval_dataset.json") -> dict:
    """对比实验：仅向量 vs 向量+关键词（双路 RRF 融合）的检索指标。"""
    from app.rag.retriever.fusion import RRFusion
    from app.rag.retriever.keyword_retriever import KeywordRetriever
    from app.rag.retriever.vector_retriever import VectorRetriever

    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    vector = VectorRetriever(top_k=10)
    keyword = KeywordRetriever(top_k=10)
    metrics = RetrievalMetrics()

    vec_samples: list[dict] = []
    dual_samples: list[dict] = []
    for item in dataset:
        q = item["question"]
        relevant = item.get("relevant_doc_ids", [])
        vec_chunks = await asyncio.to_thread(vector.retrieve, q)
        kw_chunks = await asyncio.to_thread(keyword.retrieve, q)

        vec_ranked: list[str] = []
        for c in vec_chunks:
            if c.doc_name and c.doc_name not in vec_ranked:
                vec_ranked.append(c.doc_name)

        fused = RRFusion().fuse({"vector": vec_chunks, "keyword": kw_chunks}, top_k=15)
        dual_ranked: list[str] = []
        for c in fused:
            if c.doc_name and c.doc_name not in dual_ranked:
                dual_ranked.append(c.doc_name)

        vec_samples.append({"question": q, "ranked_doc_ids": vec_ranked, "relevant_doc_ids": relevant})
        dual_samples.append({"question": q, "ranked_doc_ids": dual_ranked, "relevant_doc_ids": relevant})

    vec_summary = metrics.evaluate_dataset(vec_samples, k=5)
    dual_summary = metrics.evaluate_dataset(dual_samples, k=5)
    delta = {
        "hit@k": round(dual_summary["hit@k"] - vec_summary["hit@k"], 4),
        "recall@k": round(dual_summary["recall@k"] - vec_summary["recall@k"], 4),
        "mrr@k": round(dual_summary["mrr@k"] - vec_summary["mrr@k"], 4),
    }
    return {
        "vector_only": vec_summary,
        "vector_plus_keyword": dual_summary,
        "delta": delta,
        "samples": {"vector_only": vec_samples, "dual": dual_samples},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="对比实验：仅向量 vs 双路融合")
    parser.add_argument("--dataset", default="tests/eval/eval_dataset.json")
    parser.add_argument("--output", default="data/eval_ablation.json")
    args = parser.parse_args()
    result = asyncio.run(run_ablation(args.dataset))
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("vector_only", "vector_plus_keyword", "delta")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
