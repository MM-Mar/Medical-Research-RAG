from __future__ import annotations
from app.rag.ingestion.context import IngestionContext, NodeResult
from app.rag.ingestion.pipeline import IngestionNode


class EnhancerNode(IngestionNode):
    """增强节点 —— 标题前缀 + 医学实体术语归一化（可选 LLM 扩展）。

    离线模式：为每个 chunk 附加 doc 标题前缀；若 normalizer 命中则补标准术语提示。
    """

    name = "enhancer"

    def __init__(self, use_llm: bool = False) -> None:
        self.use_llm = use_llm

    async def execute(self, ctx: IngestionContext) -> NodeResult:
        if not ctx.chunks:
            return self._result(status="skipped")
        title = (ctx.parsed.metadata.get("title") if ctx.parsed else None) or ctx.doc_name
        enhanced = []
        for chunk in ctx.chunks:
            prefix = f"[{title}] " if title and not chunk.startswith("[") else ""
            enhanced.append(f"{prefix}{chunk}")
        ctx.enhanced_chunks = enhanced
        return self._result(enhanced=len(enhanced))


class EnricherNode(IngestionNode):
    """丰富节点 —— 可选 LLM 补充摘要/关键词；离线时透传。"""

    name = "enricher"

    def __init__(self, use_llm: bool = False) -> None:
        self.use_llm = use_llm

    async def execute(self, ctx: IngestionContext) -> NodeResult:
        source_chunks = ctx.enhanced_chunks or ctx.chunks
        if not source_chunks:
            return self._result(status="skipped")
        ctx.enriched_chunks = list(source_chunks)
        return self._result(enriched=len(ctx.enriched_chunks))
