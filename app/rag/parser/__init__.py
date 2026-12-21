from __future__ import annotations
from pathlib import Path

from app.rag.parser.base import DocumentParser, DocumentSource, DocType, ParsedDocument, ParserRegistry
from app.rag.parser.text_parser import TextParser  # noqa: F401  注册 text
from app.rag.parser.pdf_parser import PdfParser  # noqa: F401  注册 pdf
from app.rag.parser.docx_parser import DocxParser  # noqa: F401  注册 docx
from app.rag.parser.excel_parser import ExcelParser  # noqa: F401  注册 excel
from app.rag.parser.csv_parser import CsvParser  # noqa: F401  注册 csv
from app.rag.parser.markdown_parser import MarkdownParser  # noqa: F401  注册 markdown
from app.rag.parser.image_parser import ImageParser  # noqa: F401  注册 image
from app.rag.parser.mineru_parser import MinerUParser  # noqa: F401  注册 mineru

EXTENSION_MAP: dict[str, DocType] = {
    ".txt": "text",
    ".pdf": "pdf",
    ".docx": "docx",
    ".doc": "docx",
    ".xlsx": "excel",
    ".xls": "excel",
    ".csv": "csv",
    ".md": "markdown",
    ".markdown": "markdown",
    ".png": "image",
    ".jpg": "image",
    ".jpeg": "image",
    ".bmp": "image",
    ".tiff": "image",
}


def detect_doc_type(name_or_path: str) -> DocType:
    suffix = Path(name_or_path).suffix.lower()
    return EXTENSION_MAP.get(suffix, "unknown")


def parse_document(source: DocumentSource) -> ParsedDocument:
    """同步便捷入口：按 doc_type/后缀选择解析器并解析。"""
    import asyncio

    doc_type = source.doc_type
    if doc_type == "unknown":
        doc_type = detect_doc_type(source.doc_name or source.path or "")
    parser: DocumentParser = ParserRegistry.get(doc_type)
    return asyncio.run(parser.parse(source))


__all__ = [
    "DocumentParser",
    "DocumentSource",
    "ParsedDocument",
    "ParserRegistry",
    "detect_doc_type",
    "parse_document",
]
