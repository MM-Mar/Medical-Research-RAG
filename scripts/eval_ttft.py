from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import asyncio
import json
import time

from app.rag.service.stream_pipeline import TOKEN_NODE


async def measure_one(graph, question: str, thread_id: str) -> dict:
    """对单条问题跑一次 astream_events，记录首 token 到达时间。"""
    config = {"configurable": {"thread_id": thread_id}}
    state = {
        "question": question,
        "thread_id": thread_id,
        "user_id": None,
        "history_summary": "",
    }
    start = time.time()
    first_token_ts: float | None = None
    token_count = 0
    answer_len = 0
    final_answer = ""
    async for event in graph.astream_events(state, config, version="v2"):
        kind = event.get("event")
        metadata = event.get("metadata") or {}
        node = metadata.get("langgraph_node")
        if kind == "on_chat_model_stream" and node == TOKEN_NODE:
            chunk = (event.get("data") or {}).get("chunk")
            token = getattr(chunk, "content", "") if chunk is not None else ""
            if isinstance(token, str) and token:
                if first_token_ts is None:
                    first_token_ts = time.time()
                token_count += 1
        elif kind == "on_chain_end" and event.get("name") == "MedicalResearchRAG" and node is None:
            out = (event.get("data") or {}).get("output")
            if isinstance(out, dict):
                final_answer = out.get("answer", "") or ""
    total = time.time() - start
    if first_token_ts is None:
        # 没有 token 流（如 Guard 拦截），退化为总耗时
        ttft = total
    else:
        ttft = first_token_ts - start
    answer_len = len(final_answer)
    return {
        "question": question,
        "ttft_s": round(ttft, 3),
        "total_s": round(total, 3),
        "tokens": token_count,
        "answer_len": answer_len,
    }


async def run_ttft_benchmark(dataset_path: str = "tests/eval/eval_dataset.json") -> dict:
    from app.rag.service.graph import RAGService

    dataset = json.loads(Path(dataset_path).read_text(encoding="utf-8"))
    svc = RAGService()
    rows = []
    for i, item in enumerate(dataset):
        rows.append(await measure_one(svc.graph, item["question"], f"ttft-{i}-{int(time.time())}"))
    ttfts = [r["ttft_s"] for r in rows]
    totals = [r["total_s"] for r in rows]
    summary = {
        "count": len(rows),
        "ttft_avg_s": round(sum(ttfts) / len(ttfts), 3) if ttfts else 0.0,
        "ttft_max_s": round(max(ttfts), 3) if ttfts else 0.0,
        "ttft_min_s": round(min(ttfts), 3) if ttfts else 0.0,
        "total_avg_s": round(sum(totals) / len(totals), 3) if totals else 0.0,
        "within_3s": sum(1 for t in ttfts if t <= 3.0),
    }
    return {"summary": summary, "rows": rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="首 token 延迟（TTFT）基准测试")
    parser.add_argument("--dataset", default="tests/eval/eval_dataset.json")
    parser.add_argument("--output", default="data/eval_ttft.json")
    args = parser.parse_args()
    result = asyncio.run(run_ttft_benchmark(args.dataset))
    Path(args.output).write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result["summary"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
