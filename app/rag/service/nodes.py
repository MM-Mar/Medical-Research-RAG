from __future__ import annotations
import asyncio
from typing import Any
from app.rag.service.state import RagState
from app.rag.medical.normalizer import get_normalizer
from app.rag.medical.guard import get_guard
from app.rag.intent.classifier import IntentClassifier
from app.rag.rewrite.query_rewriter import QueryRewriter
from app.rag.retriever.vector_retriever import VectorRetriever
from app.rag.retriever.keyword_retriever import KeywordRetriever
from app.rag.retriever.fusion import RRFusion
from app.rag.retriever.budget import DEFAULT_BUDGET, build_budget_from_settings
from app.rag.retriever.scope import RetrievalScope, RetrievalScopeResolver
from app.rag.medical.graph_search import MedicalGraphSearch
from app.rag.generation.generator import RAGGenerator
from app.rag.source import SourcesAssembler
from app.infra.rerank import get_rerank
from app.infra.logger import logger


class RagNodes:
    """LangGraph 节点集合 —— 每个 async 方法对应一个 StateGraph 节点"""

    def __init__(self) -> None:
        self.normalizer = get_normalizer()
        self.guard = get_guard()
        self.fusion = RRFusion()
        self._intent_cls: IntentClassifier | None = None
        self._tree_cls = None
        self._intent_resolver = None
        self._guidance = None
        self._rewriter: QueryRewriter | None = None
        self._vector: VectorRetriever | None = None
        self._keyword: KeywordRetriever | None = None
        self._graph_search: MedicalGraphSearch | None = None
        self._generator: RAGGenerator | None = None
        self._reranker = None
        self._scope_resolver: RetrievalScopeResolver | None = None
        # 三段预算：启动即读取配置并校验漏斗单调（破坏不变式直接抛错）
        try:
            self.budget = build_budget_from_settings()
        except Exception as e:
            logger.warning(f"检索预算配置校验失败，回退默认预算: {e}")
            self.budget = DEFAULT_BUDGET

    @property
    def intent_cls(self) -> IntentClassifier:
        if self._intent_cls is None:
            self._intent_cls = IntentClassifier()
        return self._intent_cls

    @property
    def tree_cls(self):
        """树形意图分类器（惰性初始化；关闭开关时返回 None）。"""
        if self._tree_cls is None:
            from app.config import settings

            if not settings.retrieval.intent_tree_enabled:
                self._tree_cls = False
                return None
            try:
                from app.rag.intent.tree_classifier import TreeIntentClassifier

                self._tree_cls = TreeIntentClassifier()
            except Exception as e:
                logger.warning(f"树形意图分类器初始化失败，降级扁平分类: {e}")
                self._tree_cls = False
        return self._tree_cls or None

    @property
    def intent_resolver(self):
        if self._intent_resolver is None:
            from app.config import settings
            from app.rag.intent.tree_classifier import IntentResolver

            self._intent_resolver = IntentResolver(
                min_score=settings.retrieval.intent_min_score,
                max_intents=settings.retrieval.intent_max_count,
            )
        return self._intent_resolver

    @property
    def guidance(self):
        if self._guidance is None:
            from app.config import settings
            from app.rag.guidance.guidance_service import IntentGuidanceService

            self._guidance = IntentGuidanceService(max_options=settings.retrieval.guidance_max_options)
        return self._guidance

    @property
    def scope_resolver(self) -> RetrievalScopeResolver:
        if self._scope_resolver is None:
            from app.config import settings

            self._scope_resolver = RetrievalScopeResolver(
                confidence_threshold=settings.retrieval.scope_confidence_threshold,
                min_intent_score=settings.retrieval.scope_min_intent_score,
            )
        return self._scope_resolver

    @property
    def rewriter(self) -> QueryRewriter:
        if self._rewriter is None:
            self._rewriter = QueryRewriter()
        return self._rewriter

    @property
    def vector(self) -> VectorRetriever:
        if self._vector is None:
            self._vector = VectorRetriever(top_k=self.budget.recall_budget)
        return self._vector

    @property
    def keyword(self) -> KeywordRetriever:
        if self._keyword is None:
            self._keyword = KeywordRetriever(top_k=self.budget.recall_budget)
        return self._keyword

    @property
    def graph_search(self) -> MedicalGraphSearch:
        if self._graph_search is None:
            self._graph_search = MedicalGraphSearch()
        return self._graph_search

    @property
    def generator(self) -> RAGGenerator:
        if self._generator is None:
            self._generator = RAGGenerator()
        return self._generator

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = get_rerank()
        return self._reranker

    async def normalize_and_classify(self, state: RagState) -> RagState:
        question = state['question']
        # 域外/高风险问题（Guard 会拦截）不做 LLM 兜底，避免白等一次模型调用
        norm_text, resolved = await self.normalizer.anormalize(
            question, require_medical_domain=True
        )
        logger.info(f'[node.normalize] {question} -> {norm_text}, terms={len(resolved)}')
        intent = await self.intent_cls.aclassify(norm_text)
        logger.info(f'[node.intent] kind={intent.kind.value}, conf={intent.confidence:.2f}, multi_hop={intent.needs_multi_hop}')

        # 树形意图分类（Python 原生实现，对齐 Java DefaultIntentClassifier）：
        # 树为空 / LLM 不可用 / 解析失败 → 返回空列表，回退到旧 8 类扁平意图
        intents: list[Any] = []
        guidance_prompt: str | None = None
        classifier = self.tree_cls
        if classifier is not None:
            scores = await classifier.aclassify(norm_text)
            if scores:
                resolved_scores = self.intent_resolver.resolve([norm_text], [scores])[0]
                intents = resolved_scores
                logger.info(
                    f'[node.intent_tree] intents={[(s.node.id, round(s.score, 2)) for s in intents]}'
                )
                decision = self.guidance.detect_ambiguity(norm_text, intents, use_llm=False)
                if decision.is_prompt:
                    guidance_prompt = decision.prompt
                    logger.info(f'[node.guidance] 命中歧义澄清，短路返回: {question[:30]}')
        return {
            'normalized_question': norm_text,
            'resolved_terms': resolved,
            'intent': intent,
            'intents': intents,
            'guidance_prompt': guidance_prompt,
        }

    async def guard_check(self, state: RagState) -> RagState:
        question = state.get('normalized_question', state['question'])
        # 澄清引导命中时直接短路：不检索、不生成，返回澄清话术
        guidance_prompt = state.get('guidance_prompt')
        if guidance_prompt:
            logger.info('[node.guard] 澄清引导命中，短路返回')
            guard = self.guard.check(question, has_evidence=True)
            return {
                'guard_result': guard,
                'skip_retrieval': True,
                'skip_generation': True,
                'answer': guidance_prompt,
            }
        guard = self.guard.check(question, has_evidence=True)
        logger.info(f'[node.guard] decision={guard.decision}')
        skip = guard.decision != 'pass'
        return {
            'guard_result': guard,
            'skip_retrieval': skip,
            'skip_generation': skip,
            'answer': guard.message or '',
        }

    async def rewrite_query(self, state: RagState) -> RagState:
        if state.get('skip_retrieval'):
            return {}
        question = state.get('normalized_question', state['question'])
        intent = state.get('intent')
        needs_multi = intent.needs_multi_hop if hasattr(intent, 'needs_multi_hop') else False
        subs = await self.rewriter.arewrite(
            question,
            history_summary=state.get('history_summary', ''),
            force=needs_multi,
        )
        logger.info(f'[node.rewrite] {subs.original} -> {subs.sub_queries}')
        return {'sub_queries': subs.sub_queries}

    # ==================== 三通道并发召回（asyncio.gather） ====================

    def _build_scope(self, state: RagState) -> RetrievalScope:
        """解析检索作用域：KB 意图置信度够就收窄到意图绑定的 doc_ids。

        intents 是树形意图分类结果（IntentScore 列表）；为空时退化为全局作用域。
        """
        intents = state.get('intents') or []
        if not intents:
            return RetrievalScope.global_scope(0.0, [])
        scores = [(s.node.id, s.score, s.node.doc_ids) for s in intents]
        scope = self.scope_resolver.resolve(scores, [])
        logger.info(
            f'[node.scope] directed={scope.directed} top_score={scope.top_score:.2f} '
            f'target={len(scope.target_docs)} supplement={len(scope.supplement_docs)}'
        )
        return scope

    @staticmethod
    def _scope_filter(scope: RetrievalScope) -> dict | None:
        """把作用域翻译成 Chroma where 过滤条件；全局作用域不过滤。"""
        if not scope.directed or not scope.target_docs:
            return None
        if len(scope.target_docs) == 1:
            return {'doc_id': scope.target_docs[0]}
        return {'doc_id': {'$in': list(scope.target_docs)}}

    @staticmethod
    def _call_retrieve(retriever: Any, sq: str, where: dict | None) -> list:
        """调用通道 retrieve：支持 (q) 和 (q, top_k, where) 两种签名（兼容测试 fake）。"""
        if where is None:
            return retriever.retrieve(sq)
        try:
            return retriever.retrieve(sq, None, where)
        except TypeError:
            return retriever.retrieve(sq)

    async def _retrieve_vector(self, sub_queries: list[str], where: dict | None = None) -> list:
        chunks: list = []
        for sq in sub_queries:
            chunks.extend(await asyncio.to_thread(self._call_retrieve, self.vector, sq, where))
        return chunks

    async def _retrieve_keyword(self, sub_queries: list[str], where: dict | None = None) -> list:
        chunks: list = []
        for sq in sub_queries:
            chunks.extend(await asyncio.to_thread(self._call_retrieve, self.keyword, sq, where))
        return chunks

    async def _retrieve_graph(self, resolved: list) -> list:
        chunks: list = []
        for term in resolved:
            if term.entity_type not in ('disease', 'drug', 'gene'):
                continue
            try:
                chunks.extend(
                    await asyncio.to_thread(self.graph_search.search_by_entity, term.standard, term.entity_type)
                )
            except Exception as e:
                logger.warning(f'Graph search failed for {term.standard}: {e}')
        return chunks

    async def retrieve_channels(self, state: RagState) -> RagState:
        if state.get('skip_retrieval'):
            return {}
        sub_queries = state.get('sub_queries') or [state.get('normalized_question', state['question'])]
        resolved = state.get('resolved_terms', [])
        scope = self._build_scope(state)
        where = self._scope_filter(scope)

        vector_res, keyword_res, graph_res = await asyncio.gather(
            self._retrieve_vector(sub_queries, where),
            self._retrieve_keyword(sub_queries, where),
            self._retrieve_graph(resolved),
            return_exceptions=True,
        )

        def _unwrap(name: str, result: Any) -> list:
            if isinstance(result, BaseException):
                logger.warning(f'[node.retrieve] {name} channel failed: {result}')
                return []
            return result

        vector_chunks = _unwrap('vector', vector_res)
        keyword_chunks = _unwrap('keyword', keyword_res)
        graph_chunks = _unwrap('medical-graph', graph_res)
        logger.info(
            f'[node.retrieve] vector={len(vector_chunks)} keyword={len(keyword_chunks)} graph={len(graph_chunks)}'
        )
        return {
            'vector_chunks': vector_chunks,
            'keyword_chunks': keyword_chunks,
            'graph_chunks': graph_chunks,
            'retrieval_scope': {
                'directed': scope.directed,
                'top_score': scope.top_score,
                'target_docs': list(scope.target_docs),
                'supplement_docs': list(scope.supplement_docs),
            },
        }

    async def fuse_and_rerank(self, state: RagState) -> RagState:
        if state.get('skip_retrieval'):
            return {}
        channel_results = {
            'vector': state.get('vector_chunks', []),
            'keyword': state.get('keyword_chunks', []),
            'medical-graph': state.get('graph_chunks', []),
        }
        # 三段预算：融合前按 candidate_limit 截断，最终按 context_top_k 进 LLM
        fused = self.fusion.fuse(channel_results, top_k=self.budget.candidate_limit)
        if fused:
            reranked = await asyncio.to_thread(
                self.reranker.rerank,
                state.get('normalized_question', state['question']),
                fused,
                self.budget.context_top_k,
            )
            # rerank 截断后图谱证据仍可能被挤出（图谱 chunk 在融合里通常排在末尾），
            # 这里对图谱通道再做一次保底，保证最终上下文里至少保留图谱命中。
            kept_ids = {c.id for c in reranked}
            missing_graph = [
                c for c in fused if c.source == 'medical-graph' and c.id not in kept_ids
            ][:2]
            if missing_graph:
                reranked = list(reranked[: max(0, len(reranked) - len(missing_graph))]) + missing_graph
            reranked = reranked[: self.budget.context_top_k]
        else:
            reranked = []
        logger.info(f'[node.fuse] fused={len(fused)} -> reranked={len(reranked)}')
        has_evidence = len(reranked) > 0
        guard = state.get('guard_result')
        if guard and not has_evidence and guard.decision == 'pass':
            guard = self.guard.check(state.get('normalized_question', state['question']), has_evidence=False)
            if guard.decision != 'pass':
                return {
                    'fused_chunks': fused,
                    'reranked_chunks': reranked,
                    'guard_result': guard,
                    'skip_generation': True,
                    'answer': guard.message or '',
                }
        return {'fused_chunks': fused, 'reranked_chunks': reranked}

    async def generate_answer(self, state: RagState) -> RagState:
        if state.get('skip_generation'):
            return {}
        chunks = state.get('reranked_chunks', state.get('fused_chunks', []))
        question = state.get('normalized_question', state['question'])
        history = state.get('history_summary', '')
        if not chunks:
            return {'answer': '抱歉，我的知识库中暂未找到相关证据。'}
        answer = await self.generator.agenerate(question, chunks, history)
        logger.info(f'[node.generate] answer len={len(answer)}')
        # 文档级来源装配：按 doc_id 去重、最高分优先、统一编号（对标 Java SourcesAssembler）
        sources = SourcesAssembler().assemble(chunks)
        citations = SourcesAssembler().to_citations(sources)
        return {'answer': answer, 'citations': citations}
