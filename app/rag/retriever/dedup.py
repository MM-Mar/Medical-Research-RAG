from __future__ import annotations
from app.core.entities import RetrievedChunk
from app.infra.logger import logger


class Deduplicator:
    """去重 —— 基于内容相似度（字符 3-gram Jaccard），对标 Java 去重后处理。"""

    def __init__(self, threshold: float = 0.85) -> None:
        self.threshold = threshold

    def dedup(self, chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
        kept: list[RetrievedChunk] = []
        for chunk in chunks:
            if any(self._similar(chunk.text, k.text) >= self.threshold for k in kept):
                continue
            kept.append(chunk)
        removed = len(chunks) - len(kept)
        if removed:
            logger.info(f"Dedup: {len(chunks)} -> {len(kept)} (removed {removed})")
        return kept

    @staticmethod
    def _similar(a: str, b: str) -> float:
        a = a or ""
        b = b or ""
        grams_a = {a[i : i + 3] for i in range(max(0, len(a) - 2))}
        grams_b = {b[i : i + 3] for i in range(max(0, len(b) - 2))}
        if not grams_a or not grams_b:
            return 0.0
        return len(grams_a & grams_b) / len(grams_a | grams_b)
