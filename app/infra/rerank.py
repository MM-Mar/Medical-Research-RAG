from __future__ import annotations
from functools import lru_cache
from app.core.entities import RetrievedChunk
from app.config import settings
from app.infra.logger import logger


class RerankClient:
    def __init__(self) -> None:
        self.model_name = settings.embedding.rerank_model
        self.provider = settings.embedding.rerank_provider
        self._model = None
        self._available: bool | None = None

    def _ensure_loaded(self):
        if self.provider in ('noop', 'none', 'local', 'fallback'):
            self._available = False
            return None
        if self._available is False:
            return None
        if self._model is not None:
            return self._model
        try:
            from sentence_transformers import CrossEncoder
            model_ref = self.model_name if '/' in self.model_name else f'BAAI/{self.model_name}'
            logger.info(f'Loading rerank model: {model_ref}')
            self._model = CrossEncoder(model_ref)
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
