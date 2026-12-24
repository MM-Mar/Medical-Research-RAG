from __future__ import annotations
from typing import Any

from app.infra.logger import logger

# 三段检索预算的唯一权威定义在 budget.py；这里再导出一次保持向后兼容
from app.rag.retriever.budget import (  # noqa: F401
    DEFAULT_BUDGET,
    DEFAULT_RETRIEVAL_BUDGET,
    RetrievalBudget,
)


class MultiChannelRetrievalEngine:
    """多通道检索引擎 —— 对标 Java MultiChannelRetrievalEngine。

    串起 vector / keyword / graph 三通道 + RRF 融合 + 可选 rerank，按预算裁剪结果。
    """

    def __init__(self, budget: RetrievalBudget | None = None) -> None:
        self.budget = budget or DEFAULT_BUDGET

    async def retrieve(
        self,
        query: str,
        resolved_terms: list[Any] | None = None,
        channels: list[str] | None = None,
    ) -> list[Any]:
        import asyncio

        from app.rag.retriever.fusion import RRFusion
        from app.rag.retriever.keyword_retriever import KeywordRetriever
        from app.rag.retriever.vector_retriever import VectorRetriever

        wanted = set(channels or ["vector", "keyword", "medical-graph"])
        channel_results: dict[str, list[Any]] = {}

        async def _vector() -> None:
            if "vector" in wanted:
                channel_results["vector"] = await asyncio.to_thread(
                    VectorRetriever(top_k=self.budget.recall_budget).retrieve, query
                )

        async def _keyword() -> None:
            if "keyword" in wanted:
                channel_results["keyword"] = await asyncio.to_thread(
                    KeywordRetriever(top_k=self.budget.recall_budget).retrieve, query
                )

        async def _graph() -> None:
            if "medical-graph" not in wanted or not resolved_terms:
                return
            from app.rag.medical.graph_search import MedicalGraphSearch

            search = MedicalGraphSearch()
            chunks: list[Any] = []
            for term in resolved_terms:
                if getattr(term, "entity_type", None) in ("disease", "drug", "gene"):
                    chunks.extend(await asyncio.to_thread(search.dispatch_by_entity, term))
            channel_results["medical-graph"] = chunks[: self.budget.recall_budget]

        await asyncio.gather(_vector(), _keyword(), _graph(), return_exceptions=True)
        merged_chunks = sum(len(v) for v in channel_results.values())
        fused = RRFusion().fuse(channel_results, top_k=self.budget.candidate_limit)
        logger.info(
            f"MultiChannelRetrievalEngine: channels={list(channel_results)} raw={merged_chunks} fused={len(fused)}"
        )
        return fused
