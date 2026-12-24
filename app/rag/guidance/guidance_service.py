from __future__ import annotations
import json
import re
from typing import Any

from app.infra.llm import get_llm
from app.infra.logger import logger


class GuidanceDecision:
    """引导决策 —— 对标 Java GuidanceDecision。"""

    NONE = "none"
    PROMPT = "prompt"

    def __init__(self, action: str = NONE, prompt: str | None = None) -> None:
        self.action = action
        self.prompt = prompt

    @classmethod
    def none(cls) -> "GuidanceDecision":
        return cls(cls.NONE, None)

    @classmethod
    def prompt_decision(cls, prompt: str) -> "GuidanceDecision":
        return cls(cls.PROMPT, prompt)

    @property
    def is_prompt(self) -> bool:
        return self.action == self.PROMPT


class AmbiguityLLMChecker:
    """LLM 歧义确认 —— 对标 Java AmbiguityLLMChecker。"""

    def __init__(self, llm: Any | None = None) -> None:
        self._llm = llm

    def check_ambiguity(self, question: str, candidates: list[dict[str, Any]]) -> bool:
        if not candidates:
            return False
        try:
            llm = self._llm or get_llm()
            candidates_text = "\n".join(
                f"- {c.get('name', '')}: {c.get('description', '')}" for c in candidates
            )
            prompt = (
                "判断以下问题在给定候选项之间是否存在歧义。只返回 JSON："
                '{"ambiguous": true/false, "reason": "..."}\n\n'
                f"问题：{question}\n候选项：\n{candidates_text}"
            )
            raw = llm.invoke_prompt(system="你是歧义判定助手，只输出 JSON。", user=prompt)
            cleaned = raw.strip()
            if cleaned.startswith("```"):
                cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0]
            data = json.loads(cleaned)
            return bool(data.get("ambiguous", False))
        except Exception as e:
            logger.debug(f"ambiguity check failed, skip clarification: {e}")
            return False


class IntentGuidanceService:
    """意图澄清引导服务 —— 对标 Java IntentGuidanceService。

    两种候选输入形式：
      1. `list[dict]`（旧接口，兼容测试与管理接口）：候选 ≥ 2 即视为可能歧义
      2. `list[IntentScore]`（树形意图）：先做**路径重名**检测——叶子节点重名，
         或分叉后的中间节点重名且用户问题里提到了该名字；公共前缀不算歧义，
         名称长度 < 2 不参与比较。命中后才可选 LLM 二次确认。

    设计意图与 Java 一致：宁可少问，不要乱问。重名只是必要条件，
    LLM 确认才是充分条件；`use_llm=False` 时只做结构判定（离线可跑）。
    """

    # 参与重名比较的最短名称长度，避免单字名把无关路径判成冲突
    MIN_COMPARABLE_NAME_LENGTH = 2

    def __init__(
        self,
        llm: Any | None = None,
        enabled: bool = True,
        max_options: int = 6,
    ) -> None:
        self.enabled = enabled
        self.max_options = max_options
        self.checker = AmbiguityLLMChecker(llm)

    # ---------- 对外入口 ----------

    def detect_ambiguity(
        self,
        question: str,
        candidates: list[Any],
        use_llm: bool = False,
    ) -> GuidanceDecision:
        if not self.enabled or not candidates:
            return GuidanceDecision.none()
        if self._is_intent_scores(candidates):
            return self._detect_from_scores(question, candidates, use_llm)
        # 旧接口：dict 候选
        if len(candidates) < 2:
            return GuidanceDecision.none()
        if use_llm and not self.checker.check_ambiguity(question, candidates):
            return GuidanceDecision.none()
        return GuidanceDecision.prompt_decision(self.build_prompt(question, candidates))

    # ---------- 树形意图：路径重名检测 ----------

    @staticmethod
    def _is_intent_scores(candidates: list[Any]) -> bool:
        return bool(candidates) and hasattr(candidates[0], "node") and hasattr(candidates[0], "score")

    def _detect_from_scores(
        self,
        question: str,
        scores: list[Any],
        use_llm: bool,
    ) -> GuidanceDecision:
        ranked = self._rank_candidates(scores)
        if len(ranked) < 2:
            return GuidanceDecision.none()
        conflict = self._collect_path_conflicts(question, ranked)
        if not conflict:
            return GuidanceDecision.none()
        conflict_scores, topic_name = conflict
        if len(conflict_scores) < 2:
            return GuidanceDecision.none()
        if use_llm:
            candidate_dicts = [
                {"name": s.node.name, "description": s.node.description} for s in conflict_scores
            ]
            if not self.checker.check_ambiguity(question, candidate_dicts):
                logger.info(f"LLM 判定候选路径不构成歧义，跳过澄清: question={question[:30]}")
                return GuidanceDecision.none()
        trimmed = conflict_scores[: self.max_options]
        logger.info(f"候选意图路径重名[{topic_name}]，生成澄清话术: question={question[:30]}")
        return GuidanceDecision.prompt_decision(self._build_score_prompt(question, trimmed))

    def _rank_candidates(self, scores: list[Any]) -> list[Any]:
        """按节点去重（同节点保留最高分）并按分数降序。"""
        best: dict[str, Any] = {}
        for score in scores:
            key = score.node.id or score.node.name
            kept = best.get(key)
            if kept is None or score.score >= kept.score:
                best[key] = score
        return sorted(best.values(), key=lambda s: s.score, reverse=True)

    def _collect_path_conflicts(self, question: str, ranked: list[Any]) -> tuple[list[Any], str] | None:
        """以最高分候选为主候选，收集与它构成路径重名的其它候选。"""
        primary = ranked[0]
        primary_path = self._node_path(primary.node)
        normalized_question = self._normalize_name(question)
        conflicts = [primary]
        topic_name: str | None = None
        for other in ranked[1:]:
            other_path = self._node_path(other.node)
            hit = self._detect_conflict_name(primary_path, other_path, normalized_question)
            if not hit:
                continue
            conflicts.append(other)
            if topic_name is None:
                topic_name = hit
        if len(conflicts) < 2:
            return None
        return conflicts, topic_name or primary.node.name

    def _detect_conflict_name(
        self,
        primary_path: list[Any],
        other_path: list[Any],
        normalized_question: str,
    ) -> str | None:
        """返回两条路径的冲突名称；无冲突返回 None。

        叶子重名直接算冲突；分叉后的中间节点重名还要求用户问题里提到了这个名称。
        """
        if not primary_path or not other_path:
            return None
        primary_leaf = primary_path[-1]
        leaf_name = self._normalize_name(primary_leaf.name)
        other_leaf_name = self._normalize_name(other_path[-1].name)
        if self._is_comparable(leaf_name) and leaf_name == other_leaf_name:
            return primary_leaf.name

        common = self._common_prefix_length(primary_path, other_path)
        other_names = {
            self._normalize_name(n.name)
            for n in other_path[common:]
            if self._is_comparable(self._normalize_name(n.name))
        }
        for node in primary_path[common:]:
            name = self._normalize_name(node.name)
            if self._is_comparable(name) and name in other_names and name in normalized_question:
                return node.name
        return None

    @staticmethod
    def _node_path(node: Any) -> list[Any]:
        """沿 parent_id 上溯出「根 → … → node」的路径；visited 兜住父子环。

        注意：path_of 依赖 registry 的节点表（parent_id 解码），
        这里用一个只含根节点的临时 registry 无法解析 parent，因此直接按 parent_id 上溯。
        """
        path: list[Any] = []
        visited: set[str] = set()
        current: Any = node
        while current is not None:
            path.insert(0, current)
            visited.add(current.id)
            parent_id = getattr(current, "parent_id", None)
            if not parent_id or parent_id in visited:
                break
            current = getattr(current, "_parent", None) or None
        return path or [node]

    @staticmethod
    def _common_prefix_length(left: list[Any], right: list[Any]) -> int:
        limit = min(len(left), len(right))
        index = 0
        while index < limit and left[index].id and left[index].id == right[index].id:
            index += 1
        return index

    @classmethod
    def _is_comparable(cls, normalized_name: str) -> bool:
        return bool(normalized_name) and len(normalized_name) >= cls.MIN_COMPARABLE_NAME_LENGTH

    @staticmethod
    def _normalize_name(name: str) -> str:
        if not name:
            return ""
        cleaned = name.strip().lower()
        return re.sub(r"[\W_\s]+", "", cleaned)

    def _build_score_prompt(self, question: str, scores: list[Any]) -> str:
        options = "\n".join(
            f"{i}. {s.node.full_path or s.node.name}"
            for i, s in enumerate(scores, start=1)
        )
        return (
            f"您的问题「{question}」可能涉及多个方向，请先确认您想了解：\n{options}\n"
            "请回复对应编号或补充说明。"
        )

    @staticmethod
    def build_prompt(question: str, candidates: list[dict[str, Any]]) -> str:
        options = "\n".join(
            f"{i}. {c.get('name', '')}：{c.get('description', '')}"
            for i, c in enumerate(candidates, start=1)
        )
        return (
            f"您的问题「{question}」可能涉及多个方向，请先确认您想了解：\n{options}\n"
            "请回复对应编号或补充说明。"
        )

    @staticmethod
    def extract_options(text: str) -> list[str]:
        return [line.strip() for line in re.findall(r"^\d+\.\s*(.+)$", text, re.M)]
