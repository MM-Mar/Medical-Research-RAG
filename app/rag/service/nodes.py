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
        self._rewriter: QueryRewriter | None = None
        self._vector: VectorRetriever | None = None
        self._keyword: KeywordRetriever | None = None
        self._graph_search: MedicalGraphSearch | None = None
        self._generator: RAGGenerator | None = None
        self._reranker = None

    @property
    def intent_cls(self) -> IntentClassifier:
        if self._intent_cls is None:
            self._intent_cls = IntentClassifier()
        return self._intent_cls

    @property
    def rewriter(self) -> QueryRewriter:
        if self._rewriter is None:
            self._rewriter = QueryRewriter()
        return self._rewriter

    @property
    def vector(self) -> VectorRetriever:
        if self._vector is None:
            self._vector = VectorRetriever(top_k=10)
        return self._vector

    @property
    def keyword(self) -> KeywordRetriever:
        if self._keyword is None:
            self._keyword = KeywordRetriever(top_k=8)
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
        norm_text, resolved = await self.normalizer.anormalize(question)
        logger.info(f'[node.normalize] {question} -> {norm_text}, terms={len(resolved)}')
        intent = await self.intent_cls.aclassify(norm_text)
        logger.info(f'[node.intent] kind={intent.kind.value}, conf={intent.confidence:.2f}, multi_hop={intent.needs_multi_hop}')
        return {
            'normalized_question': norm_text,
            'resolved_terms': resolved,
            'intent': intent,
        }

    async def guard_check(self, state: RagState) -> RagState:
        question = state.get('normalized_question', state['question'])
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

    async def _retrieve_vector(self, sub_queries: list[str]) -> list:
        chunks: list = []
        for sq in sub_queries:
            chunks.extend(await asyncio.to_thread(self.vector.retrieve, sq))
        return chunks

    async def _retrieve_keyword(self, sub_queries: list[str]) -> list:
        chunks: list = []
        for sq in sub_queries:
            chunks.extend(await asyncio.to_thread(self.keyword.retrieve, sq))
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

        vector_res, keyword_res, graph_res = await asyncio.gather(
            self._retrieve_vector(sub_queries),
            self._retrieve_keyword(sub_queries),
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
        }

    async def fuse_and_rerank(self, state: RagState) -> RagState:
        if state.get('skip_retrieval'):
            return {}
        channel_results = {
            'vector': state.get('vector_chunks', []),
            'keyword': state.get('keyword_chunks', []),
            'medical-graph': state.get('graph_chunks', []),
        }
        fused = self.fusion.fuse(channel_results, top_k=15)
        if fused:
            reranked = await asyncio.to_thread(
                self.reranker.rerank, state.get('normalized_question', state['question']), fused, 10
            )
            # rerank 截断后图谱证据仍可能被挤出（图谱 chunk 在融合里通常排在末尾），
            # 这里对图谱通道再做一次保底，保证最终上下文里至少保留图谱命中。
            kept_ids = {c.id for c in reranked}
            missing_graph = [
                c for c in fused if c.source == 'medical-graph' and c.id not in kept_ids
            ][:2]
            if missing_graph:
                reranked = list(reranked[: max(0, len(reranked) - len(missing_graph))]) + missing_graph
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
