from __future__ import annotations
from app.agent.state import AgentState
from app.infra.llm import get_llm
from app.infra.logger import logger

COORDINATOR_SYSTEM = """你是医学研究智能体的协调者（Coordinator）。
分析用户问题，判断类型，制定研究计划。

问题类型：
- 事实查询：单轮检索即可回答（如 PD 是什么）
- 多跳推理：需要多步关联（如 LRRK2 如何导致帕金森）
- 综述总结：汇总多个证据源
- 比较分析：对比多个方案

输出格式：
PLAN_TYPE: [事实查询/多跳推理/综述总结/比较分析]
NEEDS_TOOLS: [是/否]
PLAN: 具体执行计划
"""


class CoordinatorAgent:
    """协调者 Agent —— 分析问题，制定计划"""

    def __init__(self) -> None:
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    def analyze(self, state: AgentState) -> AgentState:
        query = state.get('current_query', '')
        if not query and state.get('messages'):
            query = state['messages'][-1].content

        logger.info(f'[Coordinator] analyzing: {query[:50]}...')

        try:
            response = self.llm.invoke([
                {'role': 'system', 'content': COORDINATOR_SYSTEM},
                {'role': 'user', 'content': f"用户问题: {query}\n\n请制定研究计划。"},
            ])
            plan = response.content
        except Exception as e:
            logger.warning(f'Coordinator LLM failed: {e}')
            plan = "PLAN_TYPE: 事实查询\nNEEDS_TOOLS: 是\nPLAN: 直接查询医学知识库"

        needs_tools = 'NEEDS_TOOLS: 是' in plan
        return {
            'coordinator_plan': plan,
            'needs_research': needs_tools,
            'current_query': query,
        }
