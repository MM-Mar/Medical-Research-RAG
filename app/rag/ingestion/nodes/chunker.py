from __future__ import annotations
import re

from app.rag.ingestion.context import IngestionContext, NodeResult
from app.rag.ingestion.pipeline import IngestionNode


def _estimate_tokens(text: str) -> int:
    # 粗略估算：中文按 1.5 字/token，英文按 4 字符/token
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = len(text) - cjk
    return int(cjk * 0.7 + other / 4) + 1


def chunk_text(text: str, chunk_size: int = 1024, overlap: int = 200) -> list[str]:
    """按段落优先切块，超长段落再按句子切分；返回文本块列表。"""
    text = (text or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return []
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    if not paragraphs:
        paragraphs = [text]

    chunks: list[str] = []
    current = ""
    for para in paragraphs:
        if _estimate_tokens(current) + _estimate_tokens(para) <= chunk_size:
            current = f"{current}\n\n{para}".strip()
        else:
            if current:
                chunks.append(current)
                tail = current[-overlap:] if overlap else ""
                current = f"{tail}\n\n{para}".strip()
            else:
                current = para
            # 单段超长：按句号/换行再切
            if _estimate_tokens(current) > chunk_size:
                pieces = re.split(r"(?<=[。！？.!?\n])", current)
                buf = ""
                for piece in pieces:
                    if _estimate_tokens(buf) + _estimate_tokens(piece) <= chunk_size:
                        buf += piece
                    else:
                        if buf.strip():
                            chunks.append(buf.strip())
                        buf = piece
                current = buf.strip()
    if current.strip():
        chunks.append(current.strip())
    return chunks


class ChunkerNode(IngestionNode):
    """分块节点 —— 1024 token + overlap 200（对标 Java ChunkerNode）。"""

    name = "chunker"

    def __init__(self, chunk_size: int = 1024, overlap: int = 200) -> None:
        self.chunk_size = chunk_size
        self.overlap = overlap

    async def execute(self, ctx: IngestionContext) -> NodeResult:
        text = ctx.parsed.full_text if ctx.parsed else ""
        chunks = chunk_text(text, self.chunk_size, self.overlap)
        ctx.chunks = chunks
        base = ctx.doc_name.rsplit(".", 1)[0] if ctx.doc_name else "doc"
        ctx.ids = [f"{base}_{i}" for i in range(len(chunks))]
        ctx.chunk_metadata = [
            {"doc_id": ctx.doc_id, "doc_name": base, "chunk_index": i, "source": ctx.doc_type}
            for i in range(len(chunks))
        ]
        return self._result(chunks=len(chunks))
