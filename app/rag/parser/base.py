from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Literal

from pydantic import BaseModel, Field

DocType = Literal["pdf", "docx", "excel", "csv", "markdown", "text", "image", "unknown"]


class DocumentSource(BaseModel):
    """文档来源 —— 本地路径 / URL / 原始字节。"""

    doc_id: str | None = None
    doc_name: str = "unknown"
    path: str | None = None
    url: str | None = None
    content: bytes | None = None
    doc_type: DocType = "unknown"
    metadata: dict = Field(default_factory=dict)


class Block(BaseModel):
    """解析后的结构块 —— 对标 Java 的 Block（Paragraph / Table / Image）。"""

    type: Literal["paragraph", "table", "image", "heading"] = "paragraph"
    text: str = ""
    page: int | None = None
    extra: dict = Field(default_factory=dict)


class ParsedDocument(BaseModel):
    doc_id: str
    doc_name: str
    doc_type: DocType = "unknown"
    blocks: list[Block] = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)
    full_text: str = ""
    parse_time_ms: float = 0.0


class DocumentParser(ABC):
    doc_type: DocType = "unknown"

    @abstractmethod
    async def parse(self, source: DocumentSource) -> ParsedDocument:
        """解析文档为结构化块 + 全文。"""

    def _read_bytes(self, source: DocumentSource) -> bytes:
        if source.content is not None:
            return source.content
        if source.path:
            from pathlib import Path

            return Path(source.path).read_bytes()
        raise ValueError("DocumentSource 缺少 path 或 content")


class ParserRegistry:
    _registry: dict[str, type[DocumentParser]] = {}

    @classmethod
    def register(cls, doc_type: str):
        def decorator(parser_cls: type[DocumentParser]):
            cls._registry[doc_type] = parser_cls
            return parser_cls

        return decorator

    @classmethod
    def get(cls, doc_type: str) -> DocumentParser:
        key = doc_type.lower()
        if key not in cls._registry:
            from app.rag.parser.text_parser import TextParser

            return TextParser()
        return cls._registry[key]()

    @classmethod
    def supported(cls) -> list[str]:
        return sorted(cls._registry.keys())
