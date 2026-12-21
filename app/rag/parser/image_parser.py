from __future__ import annotations
import io
import time
from pathlib import Path

from app.rag.parser.base import Block, DocumentParser, DocumentSource, ParsedDocument, ParserRegistry


@ParserRegistry.register("image")
class ImageParser(DocumentParser):
    """图片 OCR 解析器 —— Pillow 预处理 + pytesseract；无 tesseract 时优雅降级。"""

    doc_type = "image"

    async def parse(self, source: DocumentSource) -> ParsedDocument:
        t0 = time.time()
        raw = self._read_bytes(source)
        text = ""
        ocr_available = False
        try:
            from PIL import Image

            image = Image.open(io.BytesIO(raw))
            try:
                import pytesseract

                text = (pytesseract.image_to_string(image, lang="chi_sim+eng") or "").strip()
                ocr_available = bool(text)
            except Exception:
                # tesseract 二进制缺失时降级：只返回图片元信息
                text = ""
        except Exception:
            pass

        blocks = [Block(type="paragraph", text=text)] if text else []
        name = source.doc_name or (Path(source.path).name if source.path else "image")
        return ParsedDocument(
            doc_id=source.doc_id or name,
            doc_name=name,
            doc_type="image",
            blocks=blocks,
            full_text=text,
            metadata={"ocr_available": ocr_available, "chars": len(text)},
            parse_time_ms=(time.time() - t0) * 1000,
        )
