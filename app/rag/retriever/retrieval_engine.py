from __future__ import annotations
from typing import Any

from app.infra.logger import logger


class RetrievalBudget:
    """检索预算 —— 对标 Java RetrievalBudget。

    统一约束各通道召回数、融合数与最终进 LLM 的上下文条数。
    """

    def __init__(
        self,
        vector_top_k: int = 10,
        keyword_top_k: int = 8,
        graph_top_k: int = 5,
        fusion_top_k: int = 15,
        rerank_top_n: int = 10,
        context_top_k: int = 10,
    ) -> None:
        self.vector_top_k = vector_top_k
        self.keyword_top_k = keyword_top_k
        self.graph_top_k = graph_top_k
        self.fusion_top_k = fusion_top_k
        self.rerank_top_n = rerank_top_n
        self.context_top_k = context_top_k

    def to_dict(self) -> dict[str, int]:
        return {
            "vector_top_k": self.vector_top_k,
            "keyword_top_k": self.keyword_top_k,
            "graph_top_k": self.graph_top_k,
            "fusion_top_k": self.fusion_top_k,
            "rerank_top_n": self.rerank_top_n,
            "context_top_k": self.context_top_k,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "RetrievalBudget":
        return cls(**{k: v for k, v in data.items() if k in cls.__init__.__code__.co_varnames})


DEFAULT_BUDGET = RetrievalBudget()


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
                    VectorRetriever(top_k=self.budget.vector_top_k).retrieve, query
                )

        async def _keyword() -> None:
            if "keyword" in wanted:
                channel_results["keyword"] = await asyncio.to_thread(
                    KeywordRetriever(top_k=self.budget.keyword_top_k).retrieve, query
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
            channel_results["medical-graph"] = chunks[: self.budget.graph_top_k]

        await asyncio.gather(_vector(), _keyword(), _graph(), return_exceptions=True)
        merged_chunks = sum(len(v) for v in channel_results.values())
        fused = RRFusion().fuse(channel_results, top_k=self.budget.fusion_top_k)
        logger.info(
            f"MultiChannelRetrievalEngine: channels={list(channel_results)} raw={merged_chunks} fused={len(fused)}"
        )
        return fused
