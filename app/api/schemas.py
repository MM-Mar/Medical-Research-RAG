from __future__ import annotations
from pydantic import BaseModel, Field
from typing import Any


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="用户问题")
    thread_id: str | None = Field(default=None, description="会话 ID")
    user_id: str | None = Field(default=None, description="用户 ID")
    stream: bool = Field(default=False, description="是否流式返回")
    use_agent: bool = Field(default=True, description="是否使用 Agent 模式")


class ChatResponse(BaseModel):
    answer: str
    guard_decision: str = Field(default='pass')
    guard_message: str | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    thread_id: str | None = None


class GraphQueryRequest(BaseModel):
    entity: str = Field(..., min_length=1)
    entity_type: str = Field(default='disease')
    max_depth: int = Field(default=2, ge=1, le=4)


class HealthResponse(BaseModel):
    status: str = 'ok'
    version: str = '0.1.0'
    components: dict[str, str] = Field(default_factory=dict)
