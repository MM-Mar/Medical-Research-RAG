from __future__ import annotations
from app.rag.ingestion.context import IngestionContext, NodeResult
from app.rag.ingestion.pipeline import IngestionNode


class IndexerNode(IngestionNode):
    """索引节点 —— 向量化 + 写入 Chroma（对标 Java IndexerNode）。"""

    name = "indexer"

    def __init__(self, batch_size: int = 64) -> None:
        self.batch_size = batch_size

    async def execute(self, ctx: IngestionContext) -> NodeResult:
        texts = ctx.enriched_chunks or ctx.enhanced_chunks or ctx.chunks
        if not texts:
            return self._result(status="skipped", indexed=0)
        from app.infra.vectorstore import get_vectorstore

        vs = get_vectorstore()
        ids = ctx.ids or [f"{ctx.doc_name}_{i}" for i in range(len(texts))]
        metadatas = ctx.chunk_metadata or [
            {"doc_id": ctx.doc_id, "doc_name": ctx.doc_name, "chunk_index": i}
            for i in range(len(texts))
        ]
        indexed = 0
        for start in range(0, len(texts), self.batch_size):
            end = start + self.batch_size
            vs.upsert(
                ids=ids[start:end],
                texts=texts[start:end],
                metadatas=metadatas[start:end],
            )
            indexed += len(texts[start:end])
        return self._result(indexed=indexed)
