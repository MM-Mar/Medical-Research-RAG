from __future__ import annotations
from app.rag.ingestion.context import IngestionContext, NodeResult
from app.rag.ingestion.pipeline import IngestionNode
from app.rag.parser import ParserRegistry, detect_doc_type
from app.rag.parser.base import DocumentSource


class ParserNode(IngestionNode):
    """解析节点 —— 调用 ParserRegistry 解析文档为结构化块。"""

    name = "parser"

    async def execute(self, ctx: IngestionContext) -> NodeResult:
        source = ctx.source
        if not isinstance(source, DocumentSource):
            # 支持直接传字符串路径
            path = str(source)
            source = DocumentSource(
                doc_name=path.replace("\\", "/").split("/")[-1],
                path=path,
                doc_type=detect_doc_type(path),
            )
        if source.doc_type == "unknown":
            source.doc_type = detect_doc_type(source.doc_name or source.path or "")
        parser = ParserRegistry.get(source.doc_type)
        parsed = await parser.parse(source)
        ctx.parsed = parsed
        ctx.doc_id = parsed.doc_id
        ctx.doc_name = parsed.doc_name
        ctx.doc_type = parsed.doc_type
        ctx.metadata.update(parsed.metadata)
        return self._result(blocks=len(parsed.blocks), chars=len(parsed.full_text))
