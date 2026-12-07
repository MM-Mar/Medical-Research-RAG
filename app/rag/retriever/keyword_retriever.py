from __future__ import annotations
import re
from typing import Any
from app.core.entities import RetrievedChunk
from app.infra.embedding import get_embedding
from app.infra.vectorstore import get_vectorstore
from app.infra.logger import logger


class KeywordRetriever:
    """关键词检索通道 —— 对标 Java EsKeywordRetrieverService

    无 ES 时降级为基于向量 + 关键词过滤的混合检索
    """

    def __init__(self, top_k: int = 8) -> None:
        self.top_k = top_k
        self.vs = get_vectorstore()

    def retrieve(self, query: str, top_k: int | None = None) -> list[RetrievedChunk]:
        n = (top_k or self.top_k) * 3
        try:
            result = self.vs.query(query_text=query, n_results=n)
        except Exception as e:
            logger.warning(f'Keyword retrieve fallback failed: {e}')
            return []

        keywords = self._extract_keywords(query)
        chunks: list[RetrievedChunk] = []
        ids = result.get('ids', [[]])[0]
        docs = result.get('documents', [[]])[0]
        metadatas = result.get('metadatas', [[]])[0]
        distances = result.get('distances', [[]])[0]

        for i, doc_id in enumerate(ids):
            text = docs[i]
            score = self._bm25_like_score(text, keywords)
            if score <= 0:
                continue
            meta = metadatas[i] if metadatas and i < len(metadatas) else {}
            chunks.append(RetrievedChunk(
                id=f'kw_{doc_id}',
                text=text,
                score=score,
                source='keyword',
                doc_name=meta.get('doc_name', 'unknown'),
                doc_id=meta.get('doc_id'),
                chunk_index=meta.get('chunk_index'),
                pmids=meta.get('pmids', []),
                payload=meta,
            ))
        chunks.sort(key=lambda c: c.score, reverse=True)
        return chunks[:top_k or self.top_k]

    @staticmethod
    def _extract_keywords(text: str) -> list[str]:
        tokens = re.findall(r'[\u4e00-\u9fff]+|[A-Za-z][A-Za-z0-9\-]*', text)
        stopwords = {'的', '是', '在', '和', '与', '或', '有', '要', '会', '也', '都', '什么', '为什么', '怎么', '哪些'}
        return [t for t in tokens if t.lower() not in stopwords and len(t) > 1]

    @staticmethod
    def _bm25_like_score(text: str, keywords: list[str]) -> float:
        if not keywords:
            return 0.0
        score = 0.0
        text_lower = text.lower()
        for kw in keywords:
            count = text_lower.count(kw.lower())
            if count > 0:
                score += min(count, 5) * 0.2
        return min(score, 1.0)
