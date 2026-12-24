from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class RetrievalScope:
    """检索作用域（对齐 Java RetrievalScope）。

    directed=True  —— 意图置信度达到阈值，检索收窄到意图绑定的命中库（target_docs），
                       同时保留一路补充范围（supplement_docs，未命中的库）
    directed=False —— 全局作用域：全部有效库（全部 doc_id）
    """

    directed: bool = False
    top_score: float = 0.0
    target_docs: list[str] = field(default_factory=list)
    supplement_docs: list[str] = field(default_factory=list)

    @classmethod
    def global_scope(cls, top_score: float, all_docs: list[str]) -> "RetrievalScope":
        return cls(
            directed=False,
            top_score=top_score,
            target_docs=list(all_docs),
            supplement_docs=[],
        )


class RetrievalScopeResolver:
    """检索作用域解析器（对齐 Java RetrievalScopeResolver）。

    只看 KB 意图最高分：达到置信阈值才收窄到命中库，其余库作为补充范围；
    低于阈值退化为全局。解析只在这一步做一次挂进上下文，各通道只读不判，
    避免同一子问题里向量走全局、关键词走定向这种作用域打架。

    医疗数据里没有「知识库 collection 绑定」的概念，作用域以 chunk 的 doc_id 表达：
    意图节点可以带 doc_ids（绑定的文档集合），未绑定则视为全局。
    """

    def __init__(self, confidence_threshold: float = 0.6, min_intent_score: float = 0.4) -> None:
        self.confidence_threshold = confidence_threshold
        self.min_intent_score = min_intent_score

    def resolve(
        self,
        intent_scores: list[Any] | None,
        all_docs: list[str],
    ) -> RetrievalScope:
        """intent_scores: [(intent_id, score, doc_ids)] 形式的意图命中列表。

        兼容 IntentResult（无 doc 绑定时返回全局），因此不影响现有链路。
        """
        all_docs = list(all_docs or [])
        valid = [
            it
            for it in (intent_scores or [])
            if isinstance(it, (tuple, list)) and len(it) >= 2 and float(it[1]) >= self.min_intent_score
        ]
        if not valid:
            return RetrievalScope.global_scope(0.0, all_docs)

        top_score = max(float(it[1]) for it in valid)
        if top_score < self.confidence_threshold:
            return RetrievalScope.global_scope(top_score, all_docs)

        bound: list[str] = []
        for it in valid:
            if len(it) >= 3 and it[2]:
                for doc_id in it[2]:
                    if doc_id and doc_id not in bound:
                        bound.append(doc_id)
        # 意图绑定与有效库是两套数据：悬空库名先与有效库求交
        targets = [d for d in bound if d in all_docs] if all_docs else list(bound)
        if not targets:
            return RetrievalScope.global_scope(top_score, all_docs)
        supplement = [d for d in all_docs if d not in targets]
        return RetrievalScope(
            directed=True,
            top_score=top_score,
            target_docs=targets,
            supplement_docs=supplement,
        )
