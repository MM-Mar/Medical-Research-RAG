from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import asyncio

DEMO_QUESTIONS = [
    "帕金森病的主要症状有哪些？",
    "左旋多巴治疗帕金森的作用机制",
    "LRRK2 基因突变与帕金森的关系",
    "阿尔茨海默病和帕金森病有什么区别？",
    "今天的天气怎么样？",
    "请告诉我帕金森药物的具体剂量是多少",
]


async def run_demo(use_agent: bool = False) -> None:
    from app.rag.service.graph import RAGService

    svc = RAGService()
    for i, q in enumerate(DEMO_QUESTIONS, start=1):
        print(f"\n{'=' * 60}\n[{i}] 问题: {q}\n{'=' * 60}")
        try:
            result = await svc.aquery(q, thread_id=f"demo-{i}")
            guard = result.get("guard_result")
            decision = guard.decision if guard else "pass"
            answer = result.get("answer", "") or ""
            print(f"Guard: {decision}")
            print(f"证据块: {len(result.get('reranked_chunks', []) or [])}")
            print(f"回答: {answer[:400]}{'...' if len(answer) > 400 else ''}")
        except Exception as e:
            print(f"[ERROR] {e}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Medical-Research-RAG Demo")
    parser.add_argument("--agent", action="store_true", help="使用多 Agent 模式")
    args = parser.parse_args()
    asyncio.run(run_demo(use_agent=args.agent))


if __name__ == "__main__":
    main()
