from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import asyncio
import json

from app.rag.evaluation.metrics import RetrievalMetrics


async def run_retrieval_eval(dataset_path: str = "tests/eval/eval_dataset.json") -> dict:
    from app.rag.retriever.vector_retriever import VectorRetriever
    from app.rag.retriever.keyword_retriever import KeywordRetriever

    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    vector = VectorRetriever(top_k=10)
    keyword = KeywordRetriever(top_k=10)
    metrics = RetrievalMetrics()

    samples = []
    for item in dataset:
        q = item["question"]
        vec_chunks = await asyncio.to_thread(vector.retrieve, q)
        kw_chunks = await asyncio.to_thread(keyword.retrieve, q)
        ranked = []
        for c in vec_chunks + kw_chunks:
            if c.doc_name and c.doc_name not in ranked:
                ranked.append(c.doc_name)
        samples.append({
            "question": q,
            "ranked_doc_ids": ranked,
            "relevant_doc_ids": item.get("relevant_doc_ids", []),
            "ground_truth": item.get("ground_truth", ""),
        })

    summary = metrics.evaluate_dataset(samples, k=5)
    return {"summary": summary, "samples": samples}


def main() -> None:
    parser = argparse.ArgumentParser(description="评测 Runner —— Hit@K / Recall@K / MRR")
    parser.add_argument("--dataset", default="tests/eval/eval_dataset.json")
    parser.add_argument("--output", default="data/eval_metrics.json")
    args = parser.parse_args()
    result = asyncio.run(run_retrieval_eval(args.dataset))
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
