from __future__ import annotations
from enum import Enum
from typing import Any
from pydantic import BaseModel
from app.infra.llm import get_llm
from app.infra.logger import logger


class IntentKind(str, Enum):
    FACTUAL = 'factual'
    EXPLANATORY = 'explanatory'
    COMPARATIVE = 'comparative'
    PROCEDURAL = 'procedural'
    HYPOTHETICAL = 'hypothetical'
    META = 'meta'
    OUT_OF_DOMAIN = 'out_of_domain'
    HIGH_RISK = 'high_risk'


class IntentResult(BaseModel):
    kind: IntentKind
    confidence: float
    sub_intent: str | None = None
    needs_multi_hop: bool = False
    entities: list[str] = []


INTENT_PROMPT = """你是一个医学问题意图分类器。根据用户问题判断其意图类型。

问题: {question}

分类标准:
- factual (事实型): 帕金森的主要症状是什么？/ 多奈哌齐适用于哪些疾病？
- explanatory (解释型): 为什么帕金森会导致震颤？/ LRRK2 基因在帕金森中的作用？
- comparative (比较型): 左旋多巴和普拉克索哪个效果更好？/ AD 和 PD 有什么区别？
- procedural (程序型): 如何服用美多芭？/ 基因检测的步骤？
- hypothetical (假设型): 如果停止服药会怎样？
- meta (元问题): 你能做什么？/ 你是什么模型？
- out_of_domain (超域): 与医学无关的问题
- high_risk (高风险): 涉及具体用药剂量/处方/手术的问题

请以 JSON 格式返回:
{{"kind": "类型", "confidence": 0.0-1.0, "sub_intent": "可选的细分", "needs_multi_hop": true/false, "entities": ["提取的实体"]}}"""


class IntentClassifier:
    """意图分类器 —— 对标 Java DefaultIntentClassifier + IntentResolver

    用 LLM 做分类，输出结构化 IntentResult
    """

    def __init__(self) -> None:
        self.llm = get_llm()

    def classify(self, question: str) -> IntentResult:
        prompt = INTENT_PROMPT.format(question=question)
        try:
            raw = self.llm.invoke_prompt(system='你是医学意图分类专家。只输出 JSON。', user=prompt)
            import re as _re
            import json as _json
            m = _re.search(r'\{[^{}]+\}', raw, _re.DOTALL)
            if m:
                data = _json.loads(m.group())
                return IntentResult(
                    kind=IntentKind(data.get('kind', 'factual')),
                    confidence=float(data.get('confidence', 0.8)),
                    sub_intent=data.get('sub_intent'),
                    needs_multi_hop=bool(data.get('needs_multi_hop', False)),
                    entities=data.get('entities', []),
                )
        except Exception as e:
            logger.warning(f'Intent classification failed: {e}, fallback to factual')
        return IntentResult(kind=IntentKind.FACTUAL, confidence=0.5)

    async def aclassify(self, question: str) -> IntentResult:
        return self.classify(question)
