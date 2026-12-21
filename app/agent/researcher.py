from __future__ import annotations
from app.agent.state import AgentState
from app.agent.tools import ALL_TOOLS
from app.infra.llm import get_llm
from app.infra.logger import logger

RESEARCHER_SYSTEM = """你是医学研究助手（Researcher）。
可用工具：
{tool_descs}

请根据 Coordinator 计划，查询医学知识库，收集证据。
输出：FINDINGS、EVIDENCE_COUNT、CONFIDENCE
"""


class ResearcherAgent:
    """研究 Agent —— 调用 Tool 收集证据"""

    def __init__(self) -> None:
        self._llm = None
        self.tools = ALL_TOOLS

    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    def research(self, state: AgentState) -> AgentState:
        query = state.get('current_query', '')
        plan = state.get('coordinator_plan', '')
        logger.info(f'[Researcher] researching: {query[:50]}...')

        try:
            tool_descs = '\n'.join(
                f"- {t.name}: {t.description[:150]}" for t in self.tools
            )
            response = self.llm.invoke([
                {'role': 'system', 'content': RESEARCHER_SYSTEM.format(tool_descs=tool_descs)},
                {'role': 'user', 'content': f"问题: {query}\n\nCoordinator 计划: {plan}\n\n请查询。"},
            ])
            findings = response.content
        except Exception as e:
            logger.warning(f'Researcher LLM failed: {e}')
            findings = 'Researcher LLM 不可用，直接查询 RAG'

        researcher_citations = []
        try:
            from app.api.deps import get_rag_service

            rag = get_rag_service()
            result = rag.query(query)
            rag_answer = result.get('answer', '')
            citations = result.get('citations', [])
            researcher_citations = citations
            guard = result.get('guard_result')
            if guard and guard.decision != 'pass':
                final_findings = findings + f"\n\n[Guard {guard.decision}] {guard.message}"
            else:
                final_findings = f"{findings}\n\n[RAG 直接查询]\n{rag_answer}"
        except Exception as e:
            logger.warning(f'RAG fallback failed: {e}')
            final_findings = findings

        return {
            'researcher_findings': final_findings,
            'researcher_citations': researcher_citations,
        }
