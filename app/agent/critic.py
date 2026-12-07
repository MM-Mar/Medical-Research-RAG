from __future__ import annotations
from app.agent.state import AgentState
from app.infra.llm import get_llm
from app.infra.logger import logger

CRITIC_SYSTEM = """你是医学研究审查者（Critic）。

审查标准：
- Guard 高风险 → finalize 拒答
- 无证据 → finalize 返回知识库未找到
- 证据不足 → revise
- 证据充分 → finalize 输出最终答案

输出格式：
DECISION: [accept/revise/finalize]
FEEDBACK: 审查意见
FINAL_ANSWER: finalize 时输出完整答案
"""


class CriticAgent:
    """审查 Agent —— 评估证据质量"""

    def __init__(self) -> None:
        self._llm = None

    @property
    def llm(self):
        if self._llm is None:
            self._llm = get_llm()
        return self._llm

    def review(self, state: AgentState) -> AgentState:
        query = state.get('current_query', '')
        findings = state.get('researcher_findings', '')
        citations = state.get('researcher_citations', [])
        citation_count = len(citations) if citations else 0
        logger.info(f'[Critic] reviewing: {query[:50]}... (citations={citation_count})')

        if 'Guard high_risk' in findings or 'Guard out_of_domain' in findings:
            return {
                'critic_decision': 'finalize',
                'critic_feedback': 'Guard 拦截',
                'final_answer': findings,
                'needs_critic': False,
            }

        try:
            response = self.llm.invoke([
                {'role': 'system', 'content': CRITIC_SYSTEM},
                {'role': 'user', 'content': f"问题: {query}\n\nResearcher 发现:\n{findings}\n\n引用数: {citation_count}\n\n请审查。"},
            ])
            review_text = response.content

            decision = 'finalize'
            for line in review_text.split('\n'):
                if line.startswith('DECISION:'):
                    dec = line.split(':', 1)[-1].strip().split()[0].lower()
                    if dec in ('accept', 'revise', 'finalize'):
                        decision = dec
                    break

            feedback = ''
            final_answer = ''
            in_final = False
            for line in review_text.split('\n'):
                if line.startswith('FEEDBACK:'):
                    feedback = line.split(':', 1)[-1].strip()
                elif line.startswith('FINAL_ANSWER:'):
                    in_final = True
                    final_answer = line.split(':', 1)[-1].strip()
                elif in_final:
                    final_answer += '\n' + line

            if decision == 'finalize' and not final_answer:
                final_answer = findings
        except Exception as e:
            logger.warning(f'Critic LLM failed: {e}')
            decision = 'finalize'
            feedback = 'LLM 审查不可用'
            final_answer = findings

        return {
            'critic_decision': decision,
            'critic_feedback': feedback or '审查完成',
            'final_answer': final_answer,
            'needs_critic': decision == 'revise',
        }
