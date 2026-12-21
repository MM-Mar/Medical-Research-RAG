from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Literal

from app.rag.parser.base import ParsedDocument


class IngestionContext:
    """入库上下文 —— 贯穿整个管线，各节点读写。"""

    def __init__(self, source: Any = None, **kwargs: Any) -> None:
        self.source = source
        self.doc_id: str | None = getattr(source, "doc_id", None) or kwargs.get("doc_id")
        self.doc_name: str = getattr(source, "doc_name", None) or kwargs.get("doc_name", "unknown")
        self.doc_type: str = getattr(source, "doc_type", None) or kwargs.get("doc_type", "unknown")
        self.metadata: dict[str, Any] = dict(kwargs.get("metadata") or {})
        self.parsed: ParsedDocument | None = None
        self.chunks: list[str] = []
        self.chunk_metadata: list[dict[str, Any]] = []
        self.enhanced_chunks: list[str] = []
        self.enriched_chunks: list[str] = []
        self.ids: list[str] = []
        self.node_results: dict[str, "NodeResult"] = {}
        self.status: str = "pending"
        self.error: str | None = None

    def log(self, node: str, **data: Any) -> None:
        self.node_results.setdefault(node, NodeResult(node=node, status="ok", data=data))


@dataclass
class NodeResult:
    node: str
    status: Literal["ok", "failed", "skipped"] = "ok"
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    elapsed_ms: float = 0.0


@dataclass
class IngestionResult:
    doc_id: str | None
    doc_name: str
    status: str
    chunks: int = 0
    error: str | None = None
    node_results: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_context(cls, ctx: IngestionContext) -> "IngestionResult":
        return cls(
            doc_id=ctx.doc_id,
            doc_name=ctx.doc_name,
            status=ctx.status,
            chunks=len(ctx.chunks),
            error=ctx.error,
            node_results={k: vars(v) for k, v in ctx.node_results.items()},
        )
