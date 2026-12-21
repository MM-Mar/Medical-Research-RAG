from __future__ import annotations
import re
from typing import Any

from app.core.entities import RetrievedChunk, SourceRef

# 行内引用格式: [1](#cite-1)
INLINE_CITATION = re.compile(r"\[[1-9]\d*\]\(#cite-[1-9]\d*\)")


class CitationMarkup:
    """行内引用标记工具 —— 对标 Java CitationMarkup。"""

    @staticmethod
    def strip(content: str) -> str:
        if not content:
            return ""
        return INLINE_CITATION.sub("", content)

    @staticmethod
    def extract_indices(content: str) -> list[int]:
        indices = []
        for m in re.finditer(r"\[([1-9]\d*)\]\(#cite-[1-9]\d*\)", content or ""):
            indices.append(int(m.group(1)))
        return indices


class SourcesAssembler:
    """回答来源装配器 —— 对标 Java SourcesAssembler。

    把检索片段按 doc_id 归并、保留最高分片段、按相关度降序赋号，产出文档级 SourceRef 列表。
    """

    EXCERPT_MAX_LENGTH = 100

    def assemble(
        self,
        chunks: list[RetrievedChunk] | dict[str, list[RetrievedChunk]],
        *,
        max_sources: int = 20,
    ) -> list[SourceRef]:
        if isinstance(chunks, dict):
            flat: list[RetrievedChunk] = []
            for group in chunks.values():
                flat.extend(group or [])
        else:
            flat = list(chunks or [])

        best_by_doc: dict[str, RetrievedChunk] = {}
        for chunk in flat:
            if chunk is None or not chunk.doc_id or not (chunk.text or "").strip():
                continue
            existing = best_by_doc.get(chunk.doc_id)
            if existing is None or chunk.score > existing.score:
                best_by_doc[chunk.doc_id] = chunk
        if not best_by_doc:
            return []

        ordered = sorted(best_by_doc.values(), key=lambda c: (-c.score, c.doc_id))
        sources: list[SourceRef] = []
        for index, chunk in enumerate(ordered[:max_sources], start=1):
            source_type = chunk.source if chunk.source in ("document", "medical-graph", "lightrag-graph") else "document"
            excerpt = (chunk.text or "").strip()
            if len(excerpt) > self.EXCERPT_MAX_LENGTH:
                excerpt = excerpt[: self.EXCERPT_MAX_LENGTH] + "…"
            sources.append(
                SourceRef(
                    source_type=source_type,
                    source_id=chunk.doc_id or chunk.id,
                    source_display=chunk.doc_name or chunk.doc_id or chunk.id,
                    pmids=list(chunk.pmids or []),
                    graph_path=chunk.graph_path,
                )
            )
        return sources

    def to_citations(self, sources: list[SourceRef]) -> list[dict[str, Any]]:
        return [
            {
                "citation_index": i,
                "source_type": s.source_type,
                "source_id": s.source_id,
                "source_display": s.source_display,
                "pmids": list(s.pmids),
                "graph_path": s.graph_path,
            }
            for i, s in enumerate(sources, start=1)
        ]


class GroundingChunksAssembler:
    """推荐问题 grounding 片段装配器 —— 对标 Java GroundingChunksAssembler。

    按 doc_id 去重、保留最高分片段、上限 8 条。
    """

    MAX_CHUNKS = 8

    def assemble(
        self,
        chunks: list[RetrievedChunk] | dict[str, list[RetrievedChunk]],
    ) -> list[dict[str, Any]]:
        if isinstance(chunks, dict):
            flat: list[RetrievedChunk] = []
            for group in chunks.values():
                flat.extend(group or [])
        else:
            flat = list(chunks or [])

        best_by_doc: dict[str, RetrievedChunk] = {}
        for chunk in flat:
            if chunk is None or not (chunk.text or "").strip():
                continue
            key = chunk.doc_id or chunk.id
            existing = best_by_doc.get(key)
            if existing is None or chunk.score > existing.score:
                best_by_doc[key] = chunk

        ordered = sorted(best_by_doc.values(), key=lambda c: -c.score)[: self.MAX_CHUNKS]
        return [
            {
                "doc_name": c.doc_name or c.doc_id or c.id,
                "doc_id": c.doc_id,
                "text": (c.text or "").strip(),
                "score": c.score,
            }
            for c in ordered
        ]


class CitationContextEnricher:
    """为格式化上下文注入请求级引用编号 —— 对标 Java CitationContextEnricher。

    上下文中的 <content data-ragent-doc-id="..."> 锚点会被替换为 <content ref="N">，
    内部 doc_id 不会暴露给模型。
    """

    CONTENT_TAG = re.compile(r'(?m)^<content([^>]*?) data-ragent-doc-id="([^"]*)"([^>]*)>$')

    def enrich(self, kb_context: str, sources: list[SourceRef]) -> str:
        index_by_doc_id = {s.source_id: i for i, s in enumerate(sources, start=1)}
        return self._replace_anchors(kb_context, index_by_doc_id)

    def strip_doc_id_anchors(self, kb_context: str) -> str:
        return self._replace_anchors(kb_context, {})

    def _replace_anchors(self, kb_context: str, index_by_doc_id: dict[str, int]) -> str:
        if not kb_context:
            return ""

        def _repl(match: re.Match) -> str:
            attrs_before, doc_id, attrs_after = match.group(1), match.group(2), match.group(3)
            idx = index_by_doc_id.get(doc_id)
            if idx is None:
                return f"<content{attrs_before}{attrs_after}>"
            return f'<content{attrs_before} ref="{idx}"{attrs_after}>'

        return self.CONTENT_TAG.sub(_repl, kb_context)
