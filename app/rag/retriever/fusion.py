from __future__ import annotations
from collections import defaultdict
from typing import Any

from app.core.entities import RetrievedChunk
from app.infra.logger import logger

# 与 yiliaoRAG 对齐的默认通道权重
DEFAULT_WEIGHTS: dict[str, float] = {
    "vector": 1.0,
    "keyword": 0.8,
    "medical-graph": 1.2,
    "lightrag-graph": 1.0,
}


class RRFusion:
    """加权 RRF (Reciprocal Rank Fusion) 融合 —— 对标 Java MultiChannelRetrievalEngine。

    公式: score = Σ w_i / (k + rank_i)，k 默认 60。
    权重默认 vector=1.0 / keyword=0.8 / medical-graph=1.2 / lightrag-graph=1.0。
    """

    def __init__(
        self,
        k: int = 60,
        weights: dict[str, float] | None = None,
        graph_channel_reserve: int = 2,
    ) -> None:
        self.k = k
        self.weights = weights or dict(DEFAULT_WEIGHTS)
        # 图谱通道候选少（通常 1-3 条），RRF 排名容易被 vector 的海量 chunk 挤出 top_k。
        # 保底 2 条图谱命中进入融合结果，保证图谱证据不被完全丢弃。
        self.graph_channel_reserve = graph_channel_reserve

    def fuse(
        self,
        channel_results: dict[str, list[RetrievedChunk]],
        top_k: int = 15,
    ) -> list[RetrievedChunk]:
        scores: dict[str, float] = defaultdict(float)
        chunks: dict[str, RetrievedChunk] = {}

        for channel, results in channel_results.items():
            w = self.weights.get(channel, 0.1)
            for rank, chunk in enumerate(results, start=1):
                key = chunk.id if chunk.id else f"{channel}_{hash(chunk.text) & 0xFFFFFFFF}"
                scores[key] += w / (self.k + rank)
                if key not in chunks:
                    chunks[key] = chunk

        sorted_keys = sorted(scores.keys(), key=lambda key: scores[key], reverse=True)

        # 图谱通道保底：若图谱命中不在 top_k 内，替换末尾位置
        if self.graph_channel_reserve > 0:
            graph_keys = [
                k for k in sorted_keys if chunks[k].source == "medical-graph"
            ][: self.graph_channel_reserve]
            in_top = set(sorted_keys[:top_k])
            missing = [k for k in graph_keys if k not in in_top]
            if missing:
                base = sorted_keys[: max(0, top_k - len(missing))]
                sorted_keys = base + missing + [k for k in sorted_keys if k not in set(base) | set(missing)]

        fused: list[RetrievedChunk] = []
        for key in sorted_keys[:top_k]:
            chunk = chunks[key].model_copy(update={"score": min(1.0, scores[key])})
            fused.append(chunk)

        logger.info(f"RRF fusion: {len(channel_results)} channels -> {len(fused)} chunks")
        return fused
