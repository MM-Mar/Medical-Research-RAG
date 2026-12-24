from __future__ import annotations
from typing import Any, Literal
from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="用户问题")
    thread_id: str | None = Field(default=None, description="会话 ID")
    user_id: str | None = Field(default=None, description="用户 ID")
    stream: bool = Field(default=False, description="是否流式返回")
    use_agent: bool = Field(default=True, description="是否使用 Agent 模式")


class ChatResponse(BaseModel):
    answer: str
    guard_decision: str = Field(default="pass")
    guard_message: str | None = None
    citations: list[dict[str, Any]] = Field(default_factory=list)
    thread_id: str | None = None


class StreamEvent(BaseModel):
    event: Literal[
        "node_start", "node_end", "token", "tool_start", "tool_end", "final", "error"
    ]
    data: Any = None


class GraphQueryRequest(BaseModel):
    entity: str = Field(..., min_length=1)
    entity_type: str = Field(default="disease")
    max_depth: int = Field(default=2, ge=1, le=4)


class HealthResponse(BaseModel):
    status: str = "ok"
    version: str = "0.1.0"
    components: dict[str, str] = Field(default_factory=dict)


class ConversationCreateRequest(BaseModel):
    title: str | None = Field(default=None, max_length=256)
    user_id: str | None = None


class ConversationOut(BaseModel):
    session_id: str
    title: str | None = None
    user_id: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class MessageOut(BaseModel):
    id: int | None = None
    role: str
    content: str
    guard_decision: str | None = None
    citations: list[dict[str, Any]] | None = None
    created_at: str | None = None


class ToolInfo(BaseModel):
    name: str
    description: str
    kind: str = "langchain"


class ToolCallRequest(BaseModel):
    args: dict[str, Any] = Field(default_factory=dict)


class ToolCallResponse(BaseModel):
    tool: str
    output: str


class LoginRequest(BaseModel):
    username: str = Field(..., min_length=1, max_length=64)
    password: str = Field(..., min_length=1, max_length=128)


class RegisterRequest(BaseModel):
    username: str = Field(..., min_length=3, max_length=64)
    password: str = Field(..., min_length=6, max_length=128)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
    user_id: str
    roles: list[str] = Field(default_factory=list)


class EvalRunRequest(BaseModel):
    questions: list[str] | None = None
    use_agent: bool = False


class EvalRunResponse(BaseModel):
    total: int
    results: list[dict[str, Any]] = Field(default_factory=list)


class IngestionPipelineOut(BaseModel):
    pipeline_id: str
    name: str
    nodes: list[str]
    status: str = "active"


class IngestionTaskRequest(BaseModel):
    paths: list[str] = Field(default_factory=list)
    data_dir: str | None = None


class IngestionTaskOut(BaseModel):
    task_id: str
    status: str
    result: dict[str, Any] | list[Any] | None = None
    total: int | None = None
    completed: int | None = None
    created_at: float | None = None
    finished_at: float | None = None
