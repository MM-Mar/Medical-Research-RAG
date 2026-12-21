from __future__ import annotations
from typing import Any

from app.core.entities import RetrievedChunk
from app.infra.logger import logger


class ContextFormatter:
    """知识库上下文格式化 —— 对标 Java ContextFormatter / DefaultContextFormatter。

    输出 <content data-ragent-doc-id="..."> 锚点，由 CitationContextEnricher 注入 ref 编号。
    """

    CHUNK_TEMPLATE = (
        '<content type="{source}" data-ragent-doc-id="{doc_id}" doc="{doc_name}">\n'
        "{text}\n"
        "</content>"
    )

    def format_kb_context(
        self,
        chunks: list[RetrievedChunk],
        context_top_k: int = 10,
        grouped: bool = True,
    ) -> str:
        if not chunks:
            return ""
        selected = chunks[:context_top_k]
        if grouped:
            return self._format_grouped_by_doc(selected)
        return self._format_flat(selected)

    def _format_flat(self, chunks: list[RetrievedChunk]) -> str:
        return "\n\n".join(
            self.CHUNK_TEMPLATE.format(
                source=c.source,
                doc_id=c.doc_id or c.id,
                doc_name=c.doc_name,
                text=(c.text or "").strip(),
            )
            for c in chunks
        )

    def _format_grouped_by_doc(self, chunks: list[RetrievedChunk]) -> str:
        """按文档分组，同文档多条片段合并到同一锚点，避免重复编号。"""
        groups: dict[str, list[RetrievedChunk]] = {}
        for c in chunks:
            key = c.doc_id or c.id
            groups.setdefault(key, []).append(c)

        blocks = []
        for key, group in groups.items():
            first = group[0]
            merged = "\n\n".join((c.text or "").strip() for c in group)
            blocks.append(
                self.CHUNK_TEMPLATE.format(
                    source=first.source,
                    doc_id=key,
                    doc_name=first.doc_name,
                    text=merged,
                )
            )
        logger.debug(f"ContextFormatter: {len(chunks)} chunks -> {len(blocks)} doc blocks")
        return "\n\n".join(blocks)

    def format_graph_context(self, chunks: list[RetrievedChunk]) -> str:
        if not chunks:
            return ""
        return "\n".join(
            f"[图谱路径 {c.graph_path or c.doc_name}] {c.text}" for c in chunks
        )


_formatter: ContextFormatter | None = None


def get_context_formatter() -> ContextFormatter:
    global _formatter
    if _formatter is None:
        _formatter = ContextFormatter()
    return _formatter
