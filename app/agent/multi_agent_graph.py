from __future__ import annotations
from typing import Any
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver
from app.agent.state import AgentState
from app.agent.coordinator import CoordinatorAgent
from app.agent.researcher import ResearcherAgent
from app.agent.critic import CriticAgent
from app.infra.logger import logger


def _route_after_coordinator(state: AgentState) -> str:
    return 'researcher' if state.get('needs_research') else 'final_direct'


def _route_after_critic(state: AgentState) -> str:
    if state.get('critic_decision') == 'revise' and state.get('iteration_count', 0) < state.get('max_iterations', 3):
        return 'researcher'
    return 'finalize'


def build_multi_agent_graph() -> Any:
    coord = CoordinatorAgent()
    research = ResearcherAgent()
    critic = CriticAgent()

    graph = StateGraph(AgentState)

    graph.add_node('coordinator', coord.analyze)
    graph.add_node('researcher', research.research)
    graph.add_node('critic', critic.review)
    graph.add_node('finalize', lambda s: {'final_answer': s.get('final_answer', s.get('researcher_findings', ''))})
    graph.add_node('final_direct', lambda s: {'final_answer': s.get('coordinator_plan', '无需研究')})

    graph.add_edge(START, 'coordinator')
    graph.add_conditional_edges('coordinator', _route_after_coordinator, {
        'researcher': 'researcher',
        'final_direct': 'final_direct',
    })
    graph.add_edge('researcher', 'critic')
    graph.add_conditional_edges('critic', _route_after_critic, {
        'researcher': 'researcher',
        'finalize': 'finalize',
    })
    graph.add_edge('final_direct', END)
    graph.add_edge('finalize', END)

    compiled = graph.compile(checkpointer=MemorySaver(), name='MedicalMultiAgent')
    logger.info('MultiAgent StateGraph compiled')
    return compiled


class AgentService:
    def __init__(self) -> None:
        self.graph = build_multi_agent_graph()

    def query(self, question: str, thread_id: str | None = None, max_iterations: int = 3) -> dict[str, Any]:
        config = {'configurable': {'thread_id': thread_id or 'default'}}
        state: AgentState = {
            'current_query': question,
            'messages': [],
            'max_iterations': max_iterations,
            'iteration_count': 0,
            'thread_id': thread_id,
        }
        return self.graph.invoke(state, config)
