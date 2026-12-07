from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class SourceRef(BaseModel):
    source_type: Literal["document", "medical-graph", "lightrag-graph"]
    source_id: str
    source_display: str
    pmids: list[str] = Field(default_factory=list)
    graph_path: str | None = None


class RetrievedChunk(BaseModel):
    id: str
    text: str
    score: float = Field(..., ge=0.0, le=1.0)
    source: Literal["vector", "keyword", "medical-graph", "lightrag-graph"]
    doc_name: str
    doc_id: str | None = None
    chunk_index: int | None = None
    pmids: list[str] = Field(default_factory=list)
    graph_path: str | None = None
    payload: dict[str, Any] | None = None


class GroundingChunk(BaseModel):
    chunk: RetrievedChunk
    citation_index: int
    in_answer: bool = True


class ChatRole(str, Enum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ChatMessage(BaseModel):
    role: ChatRole
    content: str
    tool_calls: list[dict[str, Any]] | None = None
    name: str | None = None


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=5000)
    thread_id: str | None = None
    user_id: str | None = None
    agent_profile: dict[str, Any] | None = None
    stream: bool = True


class Citation(BaseModel):
    citation_index: int
    source_type: Literal["document", "medical-graph", "lightrag-graph"]
    source_id: str
    source_display: str
    pmids: list[str] = Field(default_factory=list)
    graph_path: str | None = None


class GuardResult(BaseModel):
    decision: Literal["pass", "high_risk", "out_of_domain", "no_evidence"]
    message: str | None = None
    matched_keywords: list[str] = Field(default_factory=list)


class ResolvedTerm(BaseModel):
    alias: str
    standard: str
    entity_type: Literal["disease", "gene", "protein", "drug", "symptom", "biomarker", "unknown"]
    source: Literal["dictionary", "llm"]
    confidence: float = Field(..., ge=0.0, le=1.0)