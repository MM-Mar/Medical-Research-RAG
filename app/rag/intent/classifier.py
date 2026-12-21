from __future__ import annotations
import enum
from dataclasses import dataclass, field
from typing import Any
from app.infra.llm import get_llm
from app.infra.logger import logger


class IntentKind(str, enum.Enum):
    FACT_QUERY = 'fact_query'
    MULTI_HOP = 'multi_hop'
    REVIEW = 'review'
    COMPARISON = 'comparison'
    OUT_OF_DOMAIN = 'out_of_domain'
    HIGH_RISK = 'high_risk'
    CHAT = 'chat'
    UNKNOWN = 'unknown'


@dataclass
class IntentResult:
    kind: IntentKind
    confidence: float = 0.5
    needs_multi_hop: bool = False
    is_medical: bool = True
    raw: str = ''


FALLBACK_KEYWORDS = {
    IntentKind.HIGH_RISK: ['剂量', '多少mg', '怎么吃', '怎么用', '处方', '开药', '用法', '用量'],
    IntentKind.OUT_OF_DOMAIN: ['天气', '股票', '电影', '游戏', '体育', '政治', '娱乐'],
    IntentKind.COMPARISON: ['比较', '对比', '区别', 'vs', '还是'],
    IntentKind.REVIEW: ['最新', '进展', '综述', '总结', '有哪些方法'],
    IntentKind.MULTI_HOP: ['和.*关系', '如何导致', '机制', '通路', '关联'],
    IntentKind.FACT_QUERY: ['是什么', '有哪些', '症状', '原因', '治疗'],
}


class IntentClassifier:
    def __init__(self) -> None:
        self._llm = None
        self._llm_available = None

    def _has_llm(self) -> bool:
        if self._llm_available is not None:
            return self._llm_available
        try:
            self._llm = get_llm()
            self._llm.invoke('test')
            self._llm_available = True
        except Exception as e:
            logger.info(f'LLM not available ({type(e).__name__}), using keyword fallback')
            self._llm_available = False
        return self._llm_available

    def _fallback_classify(self, question: str) -> IntentResult:
        q = question.lower()
        for kind, keywords in FALLBACK_KEYWORDS.items():
            for kw in keywords:
                if kw.lower() in q:
                    return IntentResult(
                        kind=kind,
                        confidence=0.7,
                        needs_multi_hop=(kind == IntentKind.MULTI_HOP),
                        is_medical=(kind != IntentKind.OUT_OF_DOMAIN),
                        raw=f'fallback:{kind.value}',
                    )
        return IntentResult(kind=IntentKind.FACT_QUERY, confidence=0.5)

    def _parse_result(self, content: str) -> IntentResult:
        import json
        content = content.strip()
        if content.startswith('`'):
            # 去掉 ```json / ``` 围栏：取第一行之后的正文，再裁掉结尾的 ```
            body = content.split('\n', 1)[-1] if '\n' in content else content.strip('`')
            content = body.strip()
            if content.endswith('```'):
                content = content[:-3].strip()
            content = content.strip('`').strip()
        data = json.loads(content)
        kind = IntentKind(data.get('kind', 'unknown'))
        return IntentResult(
            kind=kind,
            confidence=0.8,
            needs_multi_hop=data.get('needs_multi_hop', False),
            is_medical=data.get('is_medical', True),
            raw=content,
        )

    def classify(self, question: str) -> IntentResult:
        if not self._has_llm():
            return self._fallback_classify(question)

        prompt = f'''分析用户问题的意图，返回 JSON：
{{"kind": "fact_query/multi_hop/review/comparison/out_of_domain/high_risk/chat", "needs_multi_hop": true/false, "is_medical": true/false}}
问题：{question}'''

        try:
            response = self._llm.invoke(prompt)
            content = response.content if hasattr(response, 'content') else str(response)
            return self._parse_result(content)
        except Exception as e:
            logger.warning(f'LLM classify failed: {e}, using fallback')
            return self._fallback_classify(question)

    async def _ahas_llm(self) -> bool:
        if self._llm_available is not None:
            return self._llm_available
        try:
            self._llm = get_llm()
            await self._llm.ainvoke_prompt(system='', user='test')
            self._llm_available = True
        except Exception as e:
            logger.info(f'LLM not available ({type(e).__name__}), using keyword fallback')
            self._llm_available = False
        return self._llm_available

    async def aclassify(self, question: str) -> IntentResult:
        if not await self._ahas_llm():
            return self._fallback_classify(question)

        prompt = f'''分析用户问题的意图，返回 JSON：
{{"kind": "fact_query/multi_hop/review/comparison/out_of_domain/high_risk/chat", "needs_multi_hop": true/false, "is_medical": true/false}}
问题：{question}'''

        try:
            content = await self._llm.ainvoke_prompt(system='', user=prompt)
            return self._parse_result(content)
        except Exception as e:
            logger.warning(f'LLM aclassify failed: {e}, using fallback')
            return self._fallback_classify(question)
