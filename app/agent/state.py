from __future__ import annotations
from typing import TypedDict, Any
from app.core.entities import ChatMessage


class AgentState(TypedDict, total=False):
    messages: list[ChatMessage]
    current_query: str
    coordinator_plan: str
    researcher_findings: str
    researcher_citations: list[dict[str, Any]]
    critic_feedback: str
    critic_decision: str
    final_answer: str
    tool_calls: list[dict[str, Any]]
    tool_results: list[dict[str, Any]]
    max_iterations: int
    iteration_count: int
    thread_id: str | None
    user_id: str | None
    needs_research: bool
    needs_critic: bool
