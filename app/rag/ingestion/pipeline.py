from __future__ import annotations
import time
from abc import ABC, abstractmethod
from typing import Any

from app.rag.ingestion.context import IngestionContext, NodeResult


class IngestionNode(ABC):
    """管线节点抽象基类 —— 对标 Java IngestionNode。"""

    name: str = "node"

    @abstractmethod
    async def execute(self, ctx: IngestionContext) -> NodeResult:
        ...

    def _result(self, status: str = "ok", elapsed: float = 0.0, **data: Any) -> NodeResult:
        return NodeResult(node=self.name, status=status, data=data, elapsed_ms=elapsed)


class IngestionEngine:
    """可编排管线引擎 —— 对标 Java IngestionEngine。"""

    def __init__(self, nodes: list[IngestionNode], max_workers: int = 4) -> None:
        import asyncio

        self.nodes = nodes
        self.semaphore = asyncio.Semaphore(max_workers)

    async def run(self, sources: list[Any]) -> list[Any]:
        import asyncio

        tasks = [self._run_single(source) for source in sources]
        return await asyncio.gather(*tasks, return_exceptions=True)

    async def _run_single(self, source: Any) -> Any:
        from app.rag.ingestion.context import IngestionResult

        async with self.semaphore:
            ctx = IngestionContext(source=source)
            ctx.status = "running"
            for node in self.nodes:
                t0 = time.time()
                try:
                    result = await node.execute(ctx)
                    result.elapsed_ms = (time.time() - t0) * 1000
                    ctx.node_results[node.name] = result
                    if result.status == "failed":
                        ctx.status = "failed"
                        ctx.error = result.error
                        break
                except Exception as e:
                    ctx.status = "failed"
                    ctx.error = str(e)
                    ctx.node_results[node.name] = NodeResult(
                        node=node.name, status="failed", error=str(e), elapsed_ms=(time.time() - t0) * 1000
                    )
                    break
            if ctx.status == "running":
                ctx.status = "succeeded"
            return IngestionResult.from_context(ctx)
