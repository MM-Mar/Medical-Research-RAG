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

    def retrieve(self, query: str, top_k: int | None = None, where: dict | None = None) -> list[RetrievedChunk]:
        n = (top_k or self.top_k) * 3
        try:
            result = self.vs.query(query_text=query, n_results=n, where=where)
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
        """中英混合关键词抽取。

        中文没有空格分词，纯正则会把整句中文（如"帕金森病的主要症状有哪些"）当成一个 token，
        导致与文档几乎无法匹配。这里按停用词/标点切分中文片段，再补 2-gram 兜底，
        英文/数字保持整词。
        """
        stopwords = {
            "的", "是", "在", "和", "与", "或", "有", "要", "会", "也", "都", "什么",
            "为什么", "怎么", "哪些", "多少", "如何", "是否", "可以", "主要", "以及",
            "请问", "吗", "呢", "吧", "了", "这", "那", "其", "被", "把", "对", "从",
        }
        # 先切英文/数字词
        keywords: list[str] = []
        for word in re.findall(r"[A-Za-z][A-Za-z0-9\-]*", text):
            if word.lower() not in stopwords and len(word) > 1:
                keywords.append(word)

        # 中文按标点和停用词切分成短语
        cjk_runs = re.findall(r"[\u4e00-\u9fff]+", text)
        for run in cjk_runs:
            # 用停用词切分（保留非停用词片段）
            pieces = re.split("|".join(sorted(stopwords, key=len, reverse=True)), run)
            for piece in pieces:
                piece = piece.strip()
                if len(piece) >= 2:
                    keywords.append(piece)
                # 长片段再补 2-gram，提升召回
                if len(piece) >= 4:
                    for i in range(len(piece) - 1):
                        keywords.append(piece[i : i + 2])

        # 去重保序
        seen: set[str] = set()
        result: list[str] = []
        for kw in keywords:
            key = kw.lower()
            if key not in seen:
                seen.add(key)
                result.append(kw)
        return result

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
