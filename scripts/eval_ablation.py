from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import asyncio
import json

from app.rag.evaluation.metrics import RetrievalMetrics


async def run_ablation(dataset_path: str = "tests/eval/eval_dataset.json") -> dict:
    """对比实验：仅向量 vs 向量+关键词 vs 三通道（+医学图谱）的检索指标。

    图谱通道命中会被映射到对应文档（doc_name 以 graph: 开头时按 entity → 文档映射），
    否则图谱片段无法计入文档级 Hit/Recall/MRR。
    """
    from app.rag.medical.graph_search import MedicalGraphSearch
    from app.rag.medical.normalizer import get_normalizer
    from app.rag.retriever.fusion import RRFusion
    from app.rag.retriever.keyword_retriever import KeywordRetriever
    from app.rag.retriever.vector_retriever import VectorRetriever

    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    vector = VectorRetriever(top_k=10)
    keyword = KeywordRetriever(top_k=10)
    graph_search = MedicalGraphSearch()
    normalizer = get_normalizer()
    metrics = RetrievalMetrics()

    # 图谱实体 → 文档名映射（用于文档级评测）
    entity_to_doc: dict[str, str] = {
        "帕金森": "parkinsons_overview",
        "阿尔茨海默": "alzheimers_overview",
        "渐冻症": "Amyotrophic Lateral Sclerosis",
        "路易体痴呆": "Dementia with Lewy Bodies",
        "多系统萎缩": "Multiple System Atrophy",
        "亨廷顿舞蹈症": "Huntington's disease",
        "LRRK2": "lrrk2_pd",
        "Levodopa": "levodopa_mechanism",
    }

    def _doc_name(chunk) -> str:
        if chunk.doc_name.startswith("graph:local:"):
            entity = chunk.doc_name.split("graph:local:", 1)[1]
            return entity_to_doc.get(entity, chunk.doc_name)
        return chunk.doc_name

    vec_samples: list[dict] = []
    dual_samples: list[dict] = []
    triple_samples: list[dict] = []
    for item in dataset:
        q = item["question"]
        relevant = item.get("relevant_doc_ids", [])
        vec_chunks = await asyncio.to_thread(vector.retrieve, q)
        kw_chunks = await asyncio.to_thread(keyword.retrieve, q)
        _, resolved = normalizer.normalize(q)
        graph_chunks = []
        for term in resolved:
            if term.entity_type in ("disease", "drug", "gene"):
                graph_chunks.extend(graph_search.search_by_entity(term.standard, term.entity_type))

        vec_ranked = []
        for c in vec_chunks:
            if c.doc_name and c.doc_name not in vec_ranked:
                vec_ranked.append(c.doc_name)

        fused_dual = RRFusion().fuse({"vector": vec_chunks, "keyword": kw_chunks}, top_k=15)
        dual_ranked = []
        for c in fused_dual:
            if c.doc_name and c.doc_name not in dual_ranked:
                dual_ranked.append(c.doc_name)

        fused_triple = RRFusion().fuse(
            {"vector": vec_chunks, "keyword": kw_chunks, "medical-graph": graph_chunks}, top_k=15
        )
        triple_ranked = []
        for c in fused_triple:
            d = _doc_name(c)
            if d and d not in triple_ranked:
                triple_ranked.append(d)

        vec_samples.append({"question": q, "ranked_doc_ids": vec_ranked, "relevant_doc_ids": relevant})
        dual_samples.append({"question": q, "ranked_doc_ids": dual_ranked, "relevant_doc_ids": relevant})
        triple_samples.append({"question": q, "ranked_doc_ids": triple_ranked, "relevant_doc_ids": relevant})

    vec_summary = metrics.evaluate_dataset(vec_samples, k=5)
    dual_summary = metrics.evaluate_dataset(dual_samples, k=5)
    triple_summary = metrics.evaluate_dataset(triple_samples, k=5)
    delta_dual = {
        "hit@k": round(dual_summary["hit@k"] - vec_summary["hit@k"], 4),
        "recall@k": round(dual_summary["recall@k"] - vec_summary["recall@k"], 4),
        "mrr@k": round(dual_summary["mrr@k"] - vec_summary["mrr@k"], 4),
    }
    delta_triple = {
        "hit@k": round(triple_summary["hit@k"] - vec_summary["hit@k"], 4),
        "recall@k": round(triple_summary["recall@k"] - vec_summary["recall@k"], 4),
        "mrr@k": round(triple_summary["mrr@k"] - vec_summary["mrr@k"], 4),
    }
    return {
        "vector_only": vec_summary,
        "vector_plus_keyword": dual_summary,
        "vector_plus_keyword_plus_graph": triple_summary,
        "delta": delta_dual,
        "delta_triple": delta_triple,
        "samples": {"vector_only": vec_samples, "dual": dual_samples, "triple": triple_samples},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="对比实验：仅向量 vs 双路融合")
    parser.add_argument("--dataset", default="tests/eval/eval_dataset.json")
    parser.add_argument("--output", default="data/eval_ablation.json")
    args = parser.parse_args()
    result = asyncio.run(run_ablation(args.dataset))
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("vector_only", "vector_plus_keyword", "vector_plus_keyword_plus_graph", "delta", "delta_triple")}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
