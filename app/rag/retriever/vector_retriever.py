from __future__ import annotations
from typing import Any
from app.core.entities import RetrievedChunk
from app.infra.vectorstore import get_vectorstore
from app.infra.logger import logger


class VectorRetriever:
    """向量检索通道 —— 对标 Java VectorRetrieverService"""

    def __init__(self, top_k: int = 10) -> None:
        self.top_k = top_k
        self.vs = get_vectorstore()

    def retrieve(self, query: str, top_k: int | None = None, where: dict | None = None) -> list[RetrievedChunk]:
        n = top_k or self.top_k
        try:
            result = self.vs.query(query_text=query, n_results=n, where=where)
        except Exception as e:
            logger.warning(f'Vector retrieve failed: {e}')
            return []

        chunks: list[RetrievedChunk] = []
        ids = result.get('ids', [[]])[0]
        docs = result.get('documents', [[]])[0]
        metadatas = result.get('metadatas', [[]])[0]
        distances = result.get('distances', [[]])[0]

        for i, doc_id in enumerate(ids):
            dist = distances[i] if distances and i < len(distances) else 1.0
            score = 1.0 - min(dist, 2.0) / 2.0
            meta = metadatas[i] if metadatas and i < len(metadatas) else {}
            chunks.append(RetrievedChunk(
                id=doc_id,
                text=docs[i],
                score=score,
                source='vector',
                doc_name=meta.get('doc_name', 'unknown'),
                doc_id=meta.get('doc_id'),
                chunk_index=meta.get('chunk_index'),
                pmids=meta.get('pmids', []),
                payload=meta,
            ))
        return chunks
