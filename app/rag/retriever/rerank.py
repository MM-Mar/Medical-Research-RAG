from __future__ import annotations
from app.core.entities import RetrievedChunk
from app.infra.logger import logger


class RerankPostprocessor:
    """重排后处理 —— 对标 Java RetrievalPostprocessor。

    包装 RerankClient，并对空候选/异常做降级。
    """

    def __init__(self, reranker=None) -> None:
        self._reranker = reranker

    @property
    def reranker(self):
        if self._reranker is None:
            from app.infra.rerank import get_rerank

            self._reranker = get_rerank()
        return self._reranker

    def rerank(self, query: str, chunks: list[RetrievedChunk], top_n: int = 10) -> list[RetrievedChunk]:
        if not chunks:
            return []
        try:
            return self.reranker.rerank(query, chunks, top_n=top_n)
        except Exception as e:
            logger.warning(f"rerank failed, fallback to score order: {e}")
            return sorted(chunks, key=lambda c: c.score, reverse=True)[:top_n]
