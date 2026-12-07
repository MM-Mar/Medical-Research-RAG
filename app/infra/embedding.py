from __future__ import annotations
from functools import lru_cache
import numpy as np
from langchain_core.embeddings import Embeddings
from app.config import settings
from app.infra.logger import logger


class TfidfEmbeddings(Embeddings):
    def __init__(self, dim: int = 384) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        self._vec = TfidfVectorizer(max_features=5000, sublinear_tf=True)
        self._svd = TruncatedSVD(n_components=dim, random_state=42)
        self._dim = dim
        self._fitted = False

    def _fit(self, texts: list[str]) -> None:
        if self._fitted:
            return
        try:
            tfidf = self._vec.fit_transform(texts or ['medical research'])
            self._svd.fit(tfidf)
            self._fitted = True
            logger.info(f'TF-IDF fitted dim={self._dim}')
        except Exception as e:
            logger.warning(f'TF-IDF fit failed: {e}')

    def _enc(self, text: str) -> list[float]:
        self._fit([text])
        try:
            tfidf = self._vec.transform([text])
            vec = self._svd.transform(tfidf)[0]
            n = np.linalg.norm(vec)
            if n > 0:
                vec = vec / n
            return vec.tolist()
        except Exception:
            return np.zeros(self._dim).tolist()

    def embed_documents(self, texts):
        self._fit(texts)
        return [self._enc(t) for t in texts]

    def embed_query(self, text):
        return self._enc(text)

    async def aembed_documents(self, texts):
        return self.embed_documents(texts)

    async def aembed_query(self, text):
        return self.embed_query(text)


class EmbeddingClient:
    def __init__(self) -> None:
        self.model_name = settings.embedding.embedding_model
        self.dim = settings.embedding.embedding_dim
        self.provider = settings.embedding.embedding_provider
        self._embeddings = None

    def _ensure_loaded(self):
        if self._embeddings is not None:
            return self._embeddings
        if self.provider in ('tfidf', 'local', 'fallback'):
            logger.info(f'Using TF-IDF embeddings (provider={self.provider})')
            self._embeddings = TfidfEmbeddings(dim=self.dim)
            return self._embeddings
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            ref = self.model_name if '/' in self.model_name else f'BAAI/{self.model_name}'
            logger.info(f'Loading HF embedding: {ref}')
            self._embeddings = HuggingFaceEmbeddings(
                model_name=ref,
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True},
            )
        except Exception as e:
            logger.warning(f'HF failed: {e}, fallback TF-IDF')
            self._embeddings = TfidfEmbeddings(dim=self.dim)
        return self._embeddings

    def embed(self, text): return self._ensure_loaded().embed_query(text)
    def embed_batch(self, texts): return self._ensure_loaded().embed_documents(texts)
    async def aembed(self, text): return await self._ensure_loaded().aembed_query(text)
    async def aembed_batch(self, texts): return await self._ensure_loaded().aembed_documents(texts)


@lru_cache(maxsize=1)
def get_embedding(): return EmbeddingClient()
