from __future__ import annotations
from functools import lru_cache
from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings
from app.config import settings
from app.infra.logger import logger


class EmbeddingClient:
    def __init__(self) -> None:
        self.model_name = settings.embedding.embedding_model
        self.dim = settings.embedding.embedding_dim
        self._embeddings: Embeddings | None = None

    @property
    def provider(self) -> str:
        return settings.embedding.embedding_provider

    def _ensure_loaded(self) -> Embeddings:
        if self._embeddings is None:
            logger.info(f'Loading embedding model: {self.model_name}')
            self._embeddings = HuggingFaceEmbeddings(
                model_name=f'BAAI/{self.model_name}',
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True},
            )
        return self._embeddings

    def embed(self, text: str) -> list[float]:
        return self._ensure_loaded().embed_query(text)

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return self._ensure_loaded().embed_documents(texts)

    async def aembed(self, text: str) -> list[float]:
        return await self._ensure_loaded().aembed_query(text)

    async def aembed_batch(self, texts: list[str]) -> list[list[float]]:
        return await self._ensure_loaded().aembed_documents(texts)


@lru_cache(maxsize=1)
def get_embedding() -> EmbeddingClient:
    return EmbeddingClient()
