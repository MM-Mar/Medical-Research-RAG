from __future__ import annotations
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any
import chromadb
from chromadb.config import Settings as ChromaSettings
from app.config import settings
from app.infra.embedding import get_embedding
from app.infra.logger import logger


class VectorStoreClient:
    def __init__(self) -> None:
        self.store_type = settings.vector_store.vector_store
        self.collection_name = settings.vector_store.collection_name
        self._client = None
        self._collection = None
        # LangGraph 并行节点会在多个线程同时访问 Chroma，需加锁保护延迟初始化
        self._lock = threading.RLock()

    def _ensure_client(self):
        with self._lock:
            if self._client is not None:
                return self._client
            if self.store_type == "chroma":
                persist_dir = Path(settings.vector_store.chroma_persist_dir)
                persist_dir.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(
                    path=str(persist_dir),
                    settings=ChromaSettings(anonymized_telemetry=False),
                )
            else:
                raise NotImplementedError(f"Vector store {self.store_type} not implemented")
            return self._client

    def get_or_create_collection(self):
        with self._lock:
            client = self._ensure_client()
            if self._collection is None:
                self._collection = client.get_or_create_collection(
                    name=self.collection_name,
                    metadata={"hnsw:space": "cosine"},
                )
                logger.info(
                    f"Vector collection ready: {self.collection_name}, "
                    f"count={self._collection.count()}"
                )
            return self._collection

    def upsert(self, ids, texts, metadatas=None, embeddings=None):
        coll = self.get_or_create_collection()
        if embeddings is None:
            embeddings = get_embedding().embed_batch(texts)
        coll.upsert(ids=ids, documents=texts, metadatas=metadatas, embeddings=embeddings)

    def query(self, query_text, n_results=10, where=None):
        coll = self.get_or_create_collection()
        query_emb = get_embedding().embed(query_text)
        kwargs: dict[str, Any] = {
            "query_embeddings": [query_emb],
            "n_results": n_results,
            "include": ["documents", "metadatas", "distances"],
        }
        if where:
            kwargs["where"] = where
        return coll.query(**kwargs)

    def delete(self, ids):
        self.get_or_create_collection().delete(ids=ids)

    def count(self) -> int:
        return self.get_or_create_collection().count()


@lru_cache(maxsize=1)
def get_vectorstore() -> VectorStoreClient:
    return VectorStoreClient()
