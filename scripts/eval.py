from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import json

from scripts.eval_runner import run_retrieval_eval


async def _main(dataset: str) -> dict:
    return await run_retrieval_eval(dataset)


def run_ragas_eval(dataset_path: str) -> dict:
    """跑 RAGAS 四维度（ragas 不可用时自动降级本地近似实现）。"""
    from app.rag.evaluation.evaluator import RAGASEvaluator
    from app.rag.service.graph import RAGService

    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    svc = RAGService()
    evaluator = RAGASEvaluator()
    samples = []
    for item in dataset:
        r = svc.query(item["question"])
        chunks = r.get("reranked_chunks", []) or r.get("fused_chunks", []) or []
        contexts = [getattr(c, "text", "") for c in chunks]
        samples.append(
            {
                "question": item["question"],
                "answer": r.get("answer", ""),
                "ground_truth": item.get("ground_truth", ""),
                "contexts": contexts,
                "guard_decision": getattr(r.get("guard_result"), "decision", "pass"),
            }
        )
    summary = evaluator.evaluate_dataset(samples)
    return {"summary": summary, "samples": samples}


def main() -> None:
    parser = argparse.ArgumentParser(description="一键评测：检索指标 + 生成指标 + RAGAS")
    parser.add_argument("--dataset", default="tests/eval/eval_dataset.json")
    parser.add_argument("--output", default="data/eval_report.json")
    parser.add_argument("--run-generation", action="store_true", help="同时跑 RAG 生成（需 LLM）")
    parser.add_argument("--run-ragas", action="store_true", help="跑 RAGAS 四维度（需 LLM 或本地降级）")
    args = parser.parse_args()

    import asyncio

    report: dict = {}
    report["retrieval"] = asyncio.run(_main(args.dataset))

    if args.run_generation:
        from app.rag.evaluation.evaluator import SimpleEvaluator
        from app.rag.service.graph import RAGService

        dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
        svc = RAGService()
        simple = SimpleEvaluator()
        rows = []
        for item in dataset:
            r = svc.query(item["question"])
            guard = r.get("guard_result")
            decision = guard.decision if guard else "pass"
            answer = r.get("answer", "")
            rows.append(
                {
                    "question": item["question"],
                    "answer": answer,
                    "guard_decision": decision,
                    "citations": len(r.get("citations", []) or []),
                    "eval": simple.evaluate(item["question"], answer, decision),
                }
            )
        report["generation"] = rows

    if args.run_ragas:
        report["ragas"] = run_ragas_eval(args.dataset)

    Path(args.output).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report.get("retrieval", {}).get("summary", {}), indent=2, ensure_ascii=False))
    if "ragas" in report:
        print(json.dumps(report["ragas"]["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
