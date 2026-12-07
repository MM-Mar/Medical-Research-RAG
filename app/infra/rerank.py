from __future__ import annotations
from functools import lru_cache
from app.core.entities import RetrievedChunk
from app.config import settings
from app.infra.logger import logger


class RerankClient:
    def __init__(self) -> None:
        self.model_name = settings.embedding.rerank_model
        self._model = None
        self._available: bool | None = None

    @property
    def provider(self) -> str:
        return settings.embedding.rerank_provider

    def _ensure_loaded(self):
        if self._available is False:
            return None
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder
            logger.info(f'Loading rerank model: BAAI/{self.model_name}')
            self._model = CrossEncoder(f'BAAI/{self.model_name}')
            self._available = True
        except Exception as e:
            logger.warning(f'Rerank model not available: {e}, falling back to noop')
            self._available = False
        return self._model

    def rerank(self, query: str, candidates: list[RetrievedChunk], top_n: int = 10) -> list[RetrievedChunk]:
        if not candidates:
            return []
        model = self._ensure_loaded()
        if model is None:
            return candidates[:top_n]
        pairs = [[query, c.text] for c in candidates]
        scores = model.predict(pairs)
        scored = list(zip(candidates, scores))
        scored.sort(key=lambda x: x[1], reverse=True)
        return [c.model_copy(update={'score': float(s)}) for c, s in scored[:top_n]]


@lru_cache(maxsize=1)
def get_rerank() -> RerankClient:
    return RerankClient()
