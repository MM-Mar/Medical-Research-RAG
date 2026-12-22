from __future__ import annotations
import asyncio
import concurrent.futures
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
    """构建 RAG LangGraph StateGraph —— 显式编排 7 节点 + 条件边

    检索三通道收敛到单个 async 节点 retrieve_channels，内部用 asyncio.gather 并发召回
    """

    nodes = nodes or RagNodes()

    graph = StateGraph(RagState)

    graph.add_node('normalize_and_classify', nodes.normalize_and_classify)
    graph.add_node('guard_check', nodes.guard_check)
    graph.add_node('rewrite_query', nodes.rewrite_query)
    graph.add_node('retrieve_channels', nodes.retrieve_channels)
    graph.add_node('fuse_and_rerank', nodes.fuse_and_rerank)
    graph.add_node('generate_answer', nodes.generate_answer)

    graph.add_edge(START, 'normalize_and_classify')
    graph.add_edge('normalize_and_classify', 'guard_check')

    graph.add_conditional_edges('guard_check', _should_skip_retrieval, {
        'rewrite': 'rewrite_query',
        'generate': 'generate_answer',
    })

    graph.add_edge('rewrite_query', 'retrieve_channels')
    graph.add_edge('retrieve_channels', 'fuse_and_rerank')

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

    @staticmethod
    def _build_state(
        question: str,
        thread_id: str | None,
        user_id: str | None,
        history_summary: str = "",
    ) -> RagState:
        return {
            'question': question,
            'thread_id': thread_id,
            'user_id': user_id,
            'history_summary': history_summary,
        }

    @staticmethod
    def _load_history_summary(thread_id: str | None, user_id: str | None) -> str:
        """从会话记忆服务加载历史摘要（无记忆时返回空串）。"""
        if not thread_id:
            return ""
        try:
            from app.rag.memory import get_memory_service

            messages = get_memory_service().load(thread_id, user_id)
            summaries = [m.content for m in messages if getattr(m, "role", None) and m.role.value == "system"]
            return "\n".join(summaries)
        except Exception:
            return ""

    def query(self, question: str, thread_id: str | None = None, user_id: str | None = None) -> dict[str, Any]:
        """同步入口 —— 供 MCP / Agent 工具 / 评测脚本调用，内部走异步图"""
        from app.core.trace import trace_config

        config = trace_config(thread_id, user_id)
        state = self._build_state(question, thread_id, user_id, self._load_history_summary(thread_id, user_id))
        import time

        t0 = time.time()
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            result = asyncio.run(self.graph.ainvoke(state, config))
            return self._record_trace(question, result, thread_id, user_id, (time.time() - t0) * 1000)
        # 已在事件循环内（如 FastAPI async 端点误调同步入口）：另起线程跑独立事件循环
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            result = pool.submit(asyncio.run, self.graph.ainvoke(state, config)).result()
        return self._record_trace(question, result, thread_id, user_id, (time.time() - t0) * 1000)

    async def aquery(self, question: str, thread_id: str | None = None, user_id: str | None = None) -> dict[str, Any]:
        from app.core.trace import trace_config

        config = trace_config(thread_id, user_id)
        state = self._build_state(question, thread_id, user_id, self._load_history_summary(thread_id, user_id))
        import time

        t0 = time.time()
        result = await self.graph.ainvoke(state, config)
        return self._record_trace(question, result, thread_id, user_id, (time.time() - t0) * 1000)

    @staticmethod
    def _record_trace(
        question: str,
        result: dict[str, Any],
        thread_id: str | None,
        user_id: str | None,
        latency_ms: float,
    ) -> dict[str, Any]:
        """把本次查询的执行路径写入本地 Trace（失败不影响主流程）。"""
        try:
            from app.rag.service.trace_hooks import record_rag_trace

            record_rag_trace(question, result, thread_id, user_id, latency_ms)
        except Exception:
            pass
        return result

    async def stream(self, question: str, thread_id: str | None = None) -> AsyncIterator[dict[str, Any]]:
        from app.core.trace import trace_config

        config = trace_config(thread_id)
        state = self._build_state(question, thread_id, None)
        async for event in self.graph.astream_events(state, config, version='v2'):
            yield event
