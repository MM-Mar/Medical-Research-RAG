from __future__ import annotations

import asyncio
import json
from typing import Any

from app.infra.logger import logger
from app.rag.intent.intent_tree import (
    IntentNode,
    IntentScore,
    IntentTreeRegistry,
    _node_from_dict,
    _node_to_dict,
    default_medical_intent_tree,
)


# 意图分类 Prompt：让 LLM 对叶子节点打分（对齐 Java intent-classifier.st 的语义）
_INTENT_PROMPT = """你是意图分类器。根据用户问题，从下面的候选意图节点中选出最相关的节点并打分（0~1）。

候选节点：
{intent_list}

规则：
1. 只输出 JSON 数组，不要输出任何解释，不要使用 markdown 代码围栏。
2. 每个元素格式：{{"id": "节点id", "score": 0.0~1.0, "reason": "简要理由"}}
3. 只允许从上面列出的 id 中选择，不要编造 id。
4. 默认只返回 1 个最核心意图；只有问题明确包含 2 个独立问题时才返回 2 个。
5. 如果问题与任何节点都不相关，返回空数组 []。

用户问题：{question}"""


def _strip_fence(raw: str) -> str:
    cleaned = (raw or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1] if "\n" in cleaned else cleaned.strip("`")
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3]
    return cleaned.strip().strip("`").strip()


def parse_intent_scores(raw: str, candidates: dict[str, IntentNode]) -> list[IntentScore]:
    """解析 LLM 返回的意图打分；任何异常/畸形返回空列表（对齐 Java parseScores）。"""
    try:
        cleaned = _strip_fence(raw)
        data = json.loads(cleaned)
        if isinstance(data, dict) and "results" in data:
            data = data["results"]
        if not isinstance(data, list):
            return []
        scores: list[IntentScore] = []
        for item in data:
            if not isinstance(item, dict):
                continue
            node_id = str(item.get("id", ""))
            node = candidates.get(node_id)
            if node is None:
                logger.warning(f"意图分类返回未知或不可用的节点 id: {node_id}，已跳过")
                continue
            try:
                score = float(item.get("score", 0.0))
            except (TypeError, ValueError):
                continue
            scores.append(IntentScore(node=node, score=score))
        scores.sort(key=lambda s: s.score, reverse=True)
        return scores
    except Exception as e:
        logger.warning(f"意图打分解析失败: {e}")
        return []


class TreeIntentClassifier:
    """LLM 树形意图分类器（对齐 Java DefaultIntentClassifier）。

    把叶子节点列表拼进 Prompt，让 LLM 给每个候选打分。
    树为空 / LLM 不可用 / 解析失败 → 返回空列表，调用方降级到旧 8 类分类器。
    """

    def __init__(self, registry: IntentTreeRegistry | None = None, llm: Any | None = None) -> None:
        self.registry = registry or IntentTreeRegistry()
        self._llm = llm
        self._llm_checked: bool | None = None

    # ---------- LLM 可用性 ----------

    def _get_llm(self) -> Any | None:
        if self._llm is not None:
            return self._llm
        try:
            from app.config import settings

            # 没配 API Key 时直接视为不可用，避免无意义地探测（测试 / 离线环境）
            if not settings.llm.deepseek_api_key:
                return None
            from app.infra.llm import get_llm

            self._llm = get_llm()
            return self._llm
        except Exception:
            return None

    async def _has_llm(self) -> bool:
        if self._llm_checked is not None:
            return self._llm_checked
        llm = self._get_llm()
        if llm is None:
            self._llm_checked = False
            return False
        try:
            await llm.ainvoke_prompt(system="", user="ping")
            self._llm_checked = True
        except Exception as e:
            logger.info(f"意图分类 LLM 不可用（{type(e).__name__}），走降级")
            self._llm_checked = False
        return self._llm_checked

    # ---------- 分类 ----------

    def _candidates(self, leaves: list[IntentNode]) -> list[IntentNode]:
        """候选过滤：KB 全部参与；SYSTEM 也参与（本项目的 WORKFLOW 模式）；MCP 也参与。"""
        return [n for n in leaves if n.kind in ("KB", "SYSTEM", "MCP")]

    def _build_prompt(self, candidates: list[IntentNode], question: str) -> str:
        intent_list = "\n".join(n.to_prompt_line() for n in candidates)
        return _INTENT_PROMPT.format(intent_list=intent_list, question=question)

    async def aclassify(self, question: str) -> list[IntentScore]:
        if not question or not question.strip():
            return []
        registry = self.registry
        leaves = registry.leaf_nodes()
        candidates = self._candidates(leaves)
        if not candidates:
            logger.info("意图树没有可用叶子节点，跳过 LLM 意图识别")
            return []
        if not await self._has_llm():
            return []
        llm = self._get_llm()
        prompt = self._build_prompt(candidates, question)
        try:
            raw = await llm.ainvoke_prompt(system="", user=prompt)
        except Exception as e:
            logger.warning(f"意图分类 LLM 调用失败，返回空意图: {e}")
            return []
        by_id = {n.id: n for n in candidates}
        scores = parse_intent_scores(raw, by_id)
        logger.info(f"意图分类：question={question[:30]} -> {[(s.node.id, round(s.score, 2)) for s in scores]}")
        return scores

    def classify(self, question: str) -> list[IntentScore]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.aclassify(question))
        import concurrent.futures

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(asyncio.run, self.aclassify(question)).result()


# ---------------------------------------------------------------------------
# 意图解析器（对齐 Java IntentResolver）
# ---------------------------------------------------------------------------


class IntentResolver:
    """意图解析器：阈值过滤 + 数量上限截断。

    - 单子问题最多 MAX_INTENT_COUNT 个意图
    - 总意图数超限时，每个子问题先保底 1 个最高分意图，剩余配额按全局分数分配
    """

    def __init__(self, min_score: float = 0.35, max_intents: int = 3) -> None:
        self.min_score = min_score
        self.max_intents = max_intents

    def resolve(self, sub_questions: list[str], scores_per_question: list[list[IntentScore]]) -> list[list[IntentScore]]:
        filtered: list[list[IntentScore]] = []
        for scores in scores_per_question:
            kept = [s for s in scores if s.score >= self.min_score][: self.max_intents]
            filtered.append(kept)
        return self.cap_total_intents(filtered)

    def cap_total_intents(self, sub_intents: list[list[IntentScore]]) -> list[list[IntentScore]]:
        total = sum(len(s) for s in sub_intents)
        if total <= self.max_intents:
            return sub_intents
        # 每个子问题保底最高分意图
        guaranteed: list[tuple[int, IntentScore]] = []
        for i, scores in enumerate(sub_intents):
            if scores:
                guaranteed.append((i, scores[0]))
        remaining = self.max_intents - len(guaranteed)
        # 剩余候选按全局分数排序
        rest: list[tuple[int, IntentScore]] = []
        for i, scores in enumerate(sub_intents):
            rest.extend((i, s) for s in scores[1:])
        rest.sort(key=lambda x: x[1].score, reverse=True)
        selected = list(guaranteed) + rest[: max(0, remaining)]
        grouped: dict[int, list[IntentScore]] = {i: [] for i in range(len(sub_intents))}
        for i, s in selected:
            grouped[i].append(s)
        for i in grouped:
            grouped[i].sort(key=lambda s: s.score, reverse=True)
        return [grouped[i] for i in range(len(sub_intents))]

    def merge_kb_intents(self, sub_intents: list[list[IntentScore]]) -> list[IntentScore]:
        out: list[IntentScore] = []
        for scores in sub_intents:
            out.extend(s for s in scores if s.node.is_kb())
        return out

    def is_system_only(self, scores: list[IntentScore]) -> bool:
        return len(scores) == 1 and scores[0].node.is_system()


# ---------------------------------------------------------------------------
# 意图树管理（序列化 / 重载 / 管理接口用）
# ---------------------------------------------------------------------------


class IntentTreeManager:
    """意图树管理门面：读/写/重载树，供管理后台和分类器共用。"""

    _instance: "IntentTreeManager | None" = None

    def __init__(self, registry: IntentTreeRegistry | None = None) -> None:
        self.registry = registry or IntentTreeRegistry()

    @classmethod
    def get(cls) -> "IntentTreeManager":
        if cls._instance is None:
            cls._instance = cls()
        return cls._instance

    def list_nodes(self) -> list[dict[str, Any]]:
        return [_node_to_dict(n) for n in self.registry.all_nodes()]

    def reload(self) -> None:
        self.registry.cache.clear()
        logger.info("意图树缓存已清空，下次请求回源重建")

    def set_tree(self, roots: list[dict[str, Any]]) -> None:
        nodes = [_node_from_dict(item) for item in roots]
        self.registry.set_roots(nodes)
        self.registry.cache.save_tree_json(
            json.dumps([_node_to_dict(r) for r in nodes], ensure_ascii=False)
        )
