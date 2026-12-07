from __future__ import annotations
from collections import defaultdict
from typing import Any
from app.core.entities import RetrievedChunk
from app.infra.logger import logger


class RRFusion:
    """加权 RRF (Reciprocal Rank Fusion) 融合 —— 对标 Java MultiChannelRetrievalEngine

    公式: score = Σ w_i / (k + rank_i)
    k 通常取 60, 这里默认 60
    """

    def __init__(self, k: int = 60, weights: dict[str, float] | None = None) -> None:
        self.k = k
        self.weights = weights or {
            'vector': 0.5,
            'keyword': 0.3,
            'medical-graph': 0.2,
        }

    def fuse(self, channel_results: dict[str, list[RetrievedChunk]], top_k: int = 15) -> list[RetrievedChunk]:
        scores: dict[str, float] = defaultdict(float)
        chunks: dict[str, RetrievedChunk] = {}

        for channel, results in channel_results.items():
            w = self.weights.get(channel, 0.1)
            for rank, chunk in enumerate(results, start=1):
                key = chunk.id if chunk.id else f'{channel}_{hash(chunk.text) & 0xFFFFFFFF}'
                scores[key] += w / (self.k + rank)
                if key not in chunks:
                    chunks[key] = chunk

        sorted_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
        fused: list[RetrievedChunk] = []
        for key in sorted_keys[:top_k]:
            chunk = chunks[key].model_copy(update={'score': scores[key]})
            fused.append(chunk)

        logger.info(f'RRF fusion: {len(channel_results)} channels -> {len(fused)} chunks')
        return fused
