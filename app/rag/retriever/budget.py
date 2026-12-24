from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class RetrievalBudget:
    """检索漏斗三段预算（对齐 Java RetrievalBudget）。

    一条 retrieve → fuse → rerank → render 链路有三个方向与成本各异、须各自独立的预算：
      recall_budget   — 每通道召回扇出（想大，保召回）
      candidate_limit — 融合后送 Rerank 的候选池上限（Rerank 成本天花板）
      context_top_k   — 最终进 LLM 的条数（产品语义的 topK，想小而精）

    以前被一个 top_k 复用（一个 int 三义），调一处误动三处。
    漏斗单调不变式：recall_budget >= context_top_k 且 candidate_limit >= context_top_k，
    由 validate() 校验（配置错误启动即失败，胜过线上悄悄少召回）。
    """

    recall_budget: int = 20
    candidate_limit: int = 40
    context_top_k: int = 10

    def validate(self) -> None:
        if self.context_top_k <= 0:
            raise ValueError(f"检索预算不合法：context_top_k({self.context_top_k}) 必须为正数")
        if self.recall_budget < self.context_top_k:
            raise ValueError(
                f"检索预算漏斗不变式被破坏：recall_budget({self.recall_budget}) < "
                f"context_top_k({self.context_top_k})，召回扇出不得小于最终条数"
            )
        if self.candidate_limit > 0 and self.candidate_limit < self.context_top_k:
            raise ValueError(
                f"检索预算漏斗不变式被破坏：candidate_limit({self.candidate_limit}) < "
                f"context_top_k({self.context_top_k})，送入 Rerank 的候选池不得小于最终条数"
            )

    def to_dict(self) -> dict[str, int]:
        return {
            "recall_budget": self.recall_budget,
            "candidate_limit": self.candidate_limit,
            "context_top_k": self.context_top_k,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RetrievalBudget":
        allowed = {"recall_budget", "candidate_limit", "context_top_k"}
        return cls(**{k: v for k, v in data.items() if k in allowed})


# 默认三段预算：与 Java rag.search.* 的 default-top-k=10 / recall-budget=20 /
# fusion.rerank-candidate-limit=40 对齐
DEFAULT_BUDGET = RetrievalBudget()

# 兼容别名：节点层以前把默认预算叫这个名字
DEFAULT_RETRIEVAL_BUDGET = RetrievalBudget()


def build_budget_from_settings() -> RetrievalBudget:
    """从配置读三段预算并做启动校验（对齐 Java SearchChannelProperties.afterPropertiesSet）。"""
    from app.config import settings

    rs = settings.retrieval
    budget = RetrievalBudget(
        recall_budget=rs.recall_budget,
        candidate_limit=rs.candidate_limit,
        context_top_k=rs.context_top_k,
    )
    budget.validate()
    return budget
