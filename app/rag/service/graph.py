from __future__ import annotations
from typing import Any, AsyncIterator
from langgraph.graph import StateGraph, END, START
from langgraph.checkpoint.memory import MemorySaver
from app.rag.service.state import RagState
from app.rag.service.nodes import RagNodes
from app.infra.logger import logger


def _should_skip_retrieval(state: RagState) -> str:
    return 'generate' if state.get('skip_retrieval') else 'rewrite'


def _should_generate(state: RagState) -> str:
    return END if state.get('skip_generation') else 'generate'


def build_rag_graph(nodes: RagNodes | None = None) -> Any:
    """构建 RAG LangGraph StateGraph —— 显式编排 9 节点 + 条件边"""

    nodes = nodes or RagNodes()

    graph = StateGraph(RagState)

    graph.add_node('normalize_and_classify', nodes.normalize_and_classify)
    graph.add_node('guard_check', nodes.guard_check)
    graph.add_node('rewrite_query', nodes.rewrite_query)
    graph.add_node('retrieve_vector', nodes.retrieve_vector)
    graph.add_node('retrieve_keyword', nodes.retrieve_keyword)
    graph.add_node('retrieve_graph', nodes.retrieve_graph)
    graph.add_node('fuse_and_rerank', nodes.fuse_and_rerank)
    graph.add_node('generate_answer', nodes.generate_answer)

    graph.add_edge(START, 'normalize_and_classify')
    graph.add_edge('normalize_and_classify', 'guard_check')

    graph.add_conditional_edges('guard_check', _should_skip_retrieval, {
        'rewrite': 'rewrite_query',
        'generate': 'generate_answer',
    })

    graph.add_edge('rewrite_query', 'retrieve_vector')
    graph.add_edge('rewrite_query', 'retrieve_keyword')
    graph.add_edge('rewrite_query', 'retrieve_graph')

    graph.add_edge(['retrieve_vector', 'retrieve_keyword', 'retrieve_graph'], 'fuse_and_rerank')

    graph.add_conditional_edges('fuse_and_rerank', _should_generate, {
        'generate': 'generate_answer',
        END: END,
    })

    graph.add_edge('generate_answer', END)

    checkpointer = MemorySaver()
    compiled = graph.compile(
        checkpointer=checkpointer,
        name='MedicalResearchRAG',
    )

    logger.info('RAG LangGraph compiled successfully')
    return compiled


class RAGService:
    """RAG 服务门面 —— 供 API 层和 Agent 层调用"""

    def __init__(self) -> None:
        self.graph = build_rag_graph()

    def query(self, question: str, thread_id: str | None = None, user_id: str | None = None) -> dict[str, Any]:
        config = {'configurable': {'thread_id': thread_id or 'default'}}
        state: RagState = {
            'question': question,
            'thread_id': thread_id,
            'user_id': user_id,
            'history_summary': '',
        }
        result = self.graph.invoke(state, config)
        return result

    async def aquery(self, question: str, thread_id: str | None = None, user_id: str | None = None) -> dict[str, Any]:
        config = {'configurable': {'thread_id': thread_id or 'default'}}
        state: RagState = {
            'question': question,
            'thread_id': thread_id,
            'user_id': user_id,
            'history_summary': '',
        }
        result = await self.graph.ainvoke(state, config)
        return result

    async def stream(self, question: str, thread_id: str | None = None) -> AsyncIterator[dict[str, Any]]:
        config = {'configurable': {'thread_id': thread_id or 'default'}}
        state: RagState = {
            'question': question,
            'thread_id': thread_id,
            'history_summary': '',
        }
        async for event in self.graph.astream_events(state, config, version='v2'):
            yield event
