from __future__ import annotations
from typing import TypedDict, Any
from app.core.entities import RetrievedChunk, GuardResult, ResolvedTerm
from app.rag.intent.classifier import IntentResult


class RagState(TypedDict, total=False):
    question: str
    thread_id: str | None
    user_id: str | None
    history_summary: str
    normalized_question: str
    resolved_terms: list[ResolvedTerm]
    intent: IntentResult
    sub_queries: list[str]
    guard_result: GuardResult
    vector_chunks: list[RetrievedChunk]
    keyword_chunks: list[RetrievedChunk]
    graph_chunks: list[RetrievedChunk]
    fused_chunks: list[RetrievedChunk]
    reranked_chunks: list[RetrievedChunk]
    answer: str
    citations: list[dict[str, Any]]
    stream_events: list[str]
    error: str | None
    skip_retrieval: bool
    skip_generation: bool
