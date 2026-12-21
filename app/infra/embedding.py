from __future__ import annotations
from functools import lru_cache
from typing import Any
import numpy as np
from langchain_core.embeddings import Embeddings
from app.config import settings
from app.infra.logger import logger


class HashingEmbeddings(Embeddings):
    """确定性字符 n-gram 哈希向量 —— 离线 fallback，无需拟合、跨进程一致。

    使用 sklearn HashingVectorizer（char_wb 1-3 gram, L2 归一化），
    对中文无需分词即可工作，适合无 GPU / 无 HuggingFace 模型的环境。
    """

    def __init__(self, dim: int = 384) -> None:
        from sklearn.feature_extraction.text import HashingVectorizer

        self._dim = dim
        self._vec = HashingVectorizer(
            n_features=dim,
            analyzer="char_wb",
            ngram_range=(1, 3),
            norm="l2",
            alternate_sign=False,
            lowercase=True,
        )
        logger.info(f"Hashing embeddings ready dim={dim}")

    def _encode(self, text: str) -> list[float]:
        if not text:
            return np.zeros(self._dim).tolist()
        try:
            vec = self._vec.transform([text]).toarray()[0]
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            return vec.tolist()
        except Exception as e:
            logger.warning(f"Hashing encode failed: {e}")
            return np.zeros(self._dim).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.embed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return self.embed_query(text)


# 兼容旧名称（Day7 提交中曾使用 TfidfEmbeddings）
TfidfEmbeddings = HashingEmbeddings


class EmbeddingClient:
    def __init__(self) -> None:
        self.model_name = settings.embedding.embedding_model
        self.dim = settings.embedding.embedding_dim
        self.provider = settings.embedding.embedding_provider
        self._embeddings: Any = None

    def _ensure_loaded(self) -> Any:
        if self._embeddings is not None:
            return self._embeddings
        if self.provider in ("tfidf", "hash", "local", "fallback"):
            logger.info(f"Using hashing embeddings (provider={self.provider})")
            self._embeddings = HashingEmbeddings(dim=self.dim)
            return self._embeddings
        try:
            from langchain_huggingface import HuggingFaceEmbeddings

            ref = self.model_name if "/" in self.model_name else f"BAAI/{self.model_name}"
            logger.info(f"Loading HF embedding: {ref}")
            self._embeddings = HuggingFaceEmbeddings(
                model_name=ref,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
        except Exception as e:
            logger.warning(f"HF failed: {e}, fallback hashing embeddings")
            self._embeddings = HashingEmbeddings(dim=self.dim)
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
