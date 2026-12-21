from __future__ import annotations
import math
import re
from typing import Any

from app.config import settings
from app.infra.logger import logger


_UNSET = object()


def _tokenize(text: str) -> set[str]:
    """中英混合分词：英文/数字按词，中文按 2-gram。"""
    text = (text or "").lower()
    words = set(re.findall(r"[a-z0-9][a-z0-9\-]*", text))
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    grams = {"".join(cjk[i : i + 2]) for i in range(max(0, len(cjk) - 1))}
    return words | grams


# 官方指标名 → (ragas.metrics 旧名, ragas.metrics.collections 新名)
_METRIC_NAMES = {
    "faithfulness": ("faithfulness", "Faithfulness"),
    "answer_relevancy": ("answer_relevancy", "AnswerRelevancy"),
    "context_precision": ("context_precision", "ContextPrecision"),
    "context_recall": ("context_recall", "ContextRecall"),
}

# answer_relevancy / context_precision 需要 embedding；faithfulness / context_recall 只需 LLM
# answer_relevancy 需要 embedding（语义相似度）；faithfulness / context_recall /
# context_precision 只依赖 LLM（新版 collections API 中 context_precision 基于 LLM 判定，不再依赖 embedding）
_NEEDS_EMBEDDING = {"answer_relevancy"}


class RAGASEvaluator:
    """RAGAS 四维度评测 —— 官方 ragas 库优先，不可用时降级本地 LLM-free 近似实现。

    指标：faithfulness / answer_relevancy / context_precision / context_recall。

    兼容性策略：
    - ragas >= 0.4.4：`ragas.metrics` 旧导入路径已弃用但仍可用；优先走 collections 新 API。
    - ragas 0.4.x 在 langchain-community 0.4 下曾因 `chat_models.vertexai` 缺失导致导入失败，
      这里通过捕获 ImportError 自动降级到本地实现。
    - LLM 使用 DeepSeek（OpenAI 兼容），embedding 使用项目内 HashingEmbeddings。
    """

    def __init__(self, use_ragas: bool = True) -> None:
        self._evaluate_fn: Any | None = None
        self._import_error: str | None = None
        self.use_ragas = use_ragas

    @property
    def ragas_available(self) -> bool:
        try:
            self._ensure_ragas()
            return True
        except Exception:
            return False

    @property
    def import_error(self) -> str | None:
        return self._import_error

    def _build_llm(self) -> Any | None:
        """构造 ragas LLM（DeepSeek 走 OpenAI 兼容协议）。"""
        api_key = settings.llm.deepseek_api_key
        if not api_key:
            return None
        try:
            from openai import OpenAI
            from ragas.llms import llm_factory

            client = OpenAI(base_url="https://api.deepseek.com/v1", api_key=api_key)
            # 指标内部要输出结构化 JSON（statement 列表 / NLI 判定），默认 max_tokens 过小会
            # 触发 IncompleteOutputException 导致 faithfulness 等指标为 NaN
            return llm_factory(
                settings.llm.deepseek_model,
                client=client,
                max_tokens=4096,
                temperature=0.0,
            )
        except Exception as e:
            logger.debug(f"ragas llm_factory unavailable: {e}")
            return None

    def _build_embeddings(self) -> Any | None:
        """把项目内 EmbeddingClient 适配为 ragas/LangChain 兼容的 embedding 对象。

        旧式 ragas 指标走 LangChain 协议（embed_query / embed_documents），
        新式 collections 指标走 BaseRagasEmbedding 协议（embed_text），因此两者都实现。
        """
        try:
            from langchain_core.embeddings import Embeddings

            from app.infra.embedding import get_embedding

            client = get_embedding()

            class _ProjectEmbeddings(Embeddings):
                def embed_documents(self, texts: list[str]) -> list[list[float]]:
                    return client.embed_batch(list(texts))

                def embed_query(self, text: str) -> list[float]:
                    return client.embed(text)

                async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
                    return await client.aembed_batch(list(texts))

                async def aembed_query(self, text: str) -> list[float]:
                    return await client.aembed(text)

                # ragas 新式指标协议
                def embed_text(self, text: str, **kwargs: Any) -> list[float]:
                    return client.embed(text)

                async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
                    return await client.aembed(text)

            return _ProjectEmbeddings()
        except Exception as e:
            logger.debug(f"ragas embeddings unavailable: {e}")
            return None

    def _ensure_ragas(self) -> Any:
        """返回 ragas.evaluate 函数（不可用时抛 ImportError）。"""
        if self._evaluate_fn is not None:
            return self._evaluate_fn
        if not self.use_ragas:
            raise ImportError("ragas disabled")
        try:
            from ragas import evaluate
        except Exception as e:
            self._import_error = f"{type(e).__name__}: {e}"
            raise ImportError(f"ragas unavailable ({self._import_error})")
        self._evaluate_fn = evaluate
        return evaluate

    @staticmethod
    def _load_metrics(llm: Any = None, embeddings: Any = None) -> list[Any] | None:
        """加载 4 个评测指标。

        注意：`ragas.metrics.collections` 的新指标（Faithfulness 等）不是 `ragas.metrics.base.Metric`
        的子类，`evaluate()` 会直接拒绝并抛 TypeError；因此这里始终使用 `ragas.metrics` 的旧式
        指标对象（本身即 Metric 子类 + 可注入 llm/embeddings），新版 collections API 不参与。
        """
        try:
            from ragas.metrics import (
                answer_relevancy,
                context_precision,
                context_recall,
                faithfulness,
            )

            legacy = [faithfulness, answer_relevancy, context_precision, context_recall]
            if llm is not None:
                for m in legacy:
                    if getattr(m, "llm", None) is not None:
                        m.llm = llm
            if embeddings is not None:
                for m in legacy:
                    if getattr(m, "embeddings", None) is not None:
                        m.embeddings = embeddings
            return legacy
        except Exception as e:
            logger.debug(f"ragas legacy metrics unavailable: {e}")
            return None

    def _select_metrics(self, llm: Any, embeddings: Any = _UNSET) -> list[Any]:
        """按可用资源裁剪指标：四个指标都依赖 LLM；answer_relevancy 还依赖 embedding。"""
        if llm is None:
            logger.debug("ragas metrics skipped: no llm available")
            return []
        if embeddings is _UNSET:
            embeddings = self._build_embeddings()
        metrics = self._load_metrics(llm, embeddings)
        if not metrics:
            return []
        selected: list[Any] = []
        for metric in metrics:
            name = getattr(metric, "name", "")
            if name in _NEEDS_EMBEDDING and embeddings is None:
                logger.debug(f"ragas metric {name} skipped: missing embedding")
                continue
            selected.append(metric)
        return selected

    # ---------- 本地近似实现（无 LLM 依赖） ----------

    @staticmethod
    def _faithfulness(answer: str, contexts: list[str]) -> float:
        answer_tokens = _tokenize(answer)
        if not answer_tokens:
            return 0.0
        context_tokens = set()
        for c in contexts:
            context_tokens |= _tokenize(c)
        if not context_tokens:
            return 0.0
        return round(len(answer_tokens & context_tokens) / len(answer_tokens), 4)

    @staticmethod
    def _answer_relevancy(question: str, answer: str) -> float:
        q_tokens = _tokenize(question)
        a_tokens = _tokenize(answer)
        if not q_tokens or not a_tokens:
            return 0.0
        return round(len(q_tokens & a_tokens) / len(q_tokens), 4)

    @staticmethod
    def _context_recall(ground_truth: str, contexts: list[str]) -> float:
        gt_tokens = _tokenize(ground_truth)
        if not gt_tokens:
            return 0.0
        context_tokens = set()
        for c in contexts:
            context_tokens |= _tokenize(c)
        return round(len(gt_tokens & context_tokens) / len(gt_tokens), 4)

    @staticmethod
    def _context_precision(question: str, contexts: list[str]) -> float:
        q_tokens = _tokenize(question)
        if not q_tokens or not contexts:
            return 0.0
        scores = []
        for c in contexts:
            c_tokens = _tokenize(c)
            scores.append(len(q_tokens & c_tokens) / len(q_tokens) if q_tokens else 0.0)
        weights = [1.0 / math.log2(i + 2) for i in range(len(scores))]
        weighted = sum(s * w for s, w in zip(scores, weights)) / sum(weights)
        return round(weighted, 4)

    def evaluate_local(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        contexts: list[str],
    ) -> dict[str, float]:
        return {
            "faithfulness": self._faithfulness(answer, contexts),
            "answer_relevancy": self._answer_relevancy(question, answer),
            "context_precision": self._context_precision(question, contexts),
            "context_recall": self._context_recall(ground_truth, contexts),
        }

    # ---------- 官方实现 ----------

    def _evaluate_with_ragas(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        contexts: list[str],
    ) -> dict[str, float]:
        evaluate_fn = self._ensure_ragas()
        from datasets import Dataset

        llm = self._build_llm()
        embeddings = self._build_embeddings()
        metrics = self._select_metrics(llm, embeddings)
        if not metrics:
            raise RuntimeError("no ragas metric available")

        data = Dataset.from_dict(
            {
                "user_input": [question],
                "response": [answer],
                "reference": [ground_truth],
                "retrieved_contexts": [contexts],
            }
        )
        result = evaluate_fn(
            data,
            metrics=metrics,
            llm=llm,
            embeddings=embeddings,
            raise_exceptions=False,
            show_progress=False,
        )
        row = result.to_pandas().iloc[0]
        scores: dict[str, float] = {}
        for k, v in row.items():
            try:
                f = float(v)
            except (TypeError, ValueError):
                continue
            if not math.isnan(f):
                scores[str(k)] = f
        if not scores:
            raise RuntimeError("ragas returned no numeric score")
        # 部分指标因 LLM 输出异常未产出数值时，用本地近似值补齐，避免 NaN 污染汇总
        missing = [k for k in _METRIC_NAMES if k not in scores]
        if missing:
            logger.debug(f"ragas metrics missing {missing}, filled with local estimate")
            local = self.evaluate_local(question, answer, ground_truth, contexts)
            for k in missing:
                scores[k] = local[k]
        return {k: scores[k] for k in _METRIC_NAMES}

    def evaluate_single(
        self,
        question: str,
        answer: str,
        ground_truth: str,
        contexts: list[str],
    ) -> dict[str, float]:
        try:
            return self._evaluate_with_ragas(question, answer, ground_truth, contexts)
        except Exception as e:
            logger.debug(f"ragas evaluate failed ({type(e).__name__}: {e}), using local evaluator")
            return self.evaluate_local(question, answer, ground_truth, contexts)

    def evaluate_dataset(self, samples: list[dict[str, Any]]) -> dict[str, float]:
        """批量评测：samples 每项含 question/answer/ground_truth/contexts。"""
        if not samples:
            return {k: 0.0 for k in _METRIC_NAMES}
        totals = {k: 0.0 for k in _METRIC_NAMES}
        for s in samples:
            r = self.evaluate_single(
                s.get("question", ""),
                s.get("answer", ""),
                s.get("ground_truth", ""),
                s.get("contexts", []) or [],
            )
            for k in totals:
                totals[k] += float(r.get(k, 0.0))
        n = len(samples)
        return {k: round(v / n, 4) for k, v in totals.items()}


class SimpleEvaluator:
    """无 ragas 时的轻量评测（长度 + 覆盖率 + Guard 状态）"""

    def evaluate(self, question: str, answer: str, guard_decision: str) -> dict[str, Any]:
        return {
            "answer_length": len(answer),
            "has_evidence": "抱歉" not in answer and "暂未找到" not in answer,
            "guard_pass": guard_decision == "pass",
            "coverage_score": self._coverage(answer),
        }

    def _coverage(self, answer: str) -> float:
        if not answer:
            return 0.0
        keywords = ["症状", "治疗", "药物", "研究", "关联", "突变", "风险"]
        hits = sum(1 for kw in keywords if kw in answer)
        return round(hits / len(keywords), 2)
