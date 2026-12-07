from __future__ import annotations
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
from app.infra.rerank import get_rerank
from app.infra.logger import logger


class RagNodes:
    """LangGraph 节点集合 —— 每个方法对应一个 StateGraph 节点"""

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

    def normalize_and_classify(self, state: RagState) -> RagState:
        question = state['question']
        norm_text, resolved = self.normalizer.normalize(question)
        logger.info(f'[node.normalize] {question} -> {norm_text}, terms={len(resolved)}')
        intent = self.intent_cls.classify(norm_text)
        logger.info(f'[node.intent] kind={intent.kind.value}, conf={intent.confidence:.2f}, multi_hop={intent.needs_multi_hop}')
        return {
            'normalized_question': norm_text,
            'resolved_terms': resolved,
            'intent': intent,
        }

    def guard_check(self, state: RagState) -> RagState:
        question = state.get('normalized_question', state['question'])
        guard = self.guard.check(question, has_evidence=False)
        logger.info(f'[node.guard] decision={guard.decision}')
        skip = guard.decision != 'pass'
        return {
            'guard_result': guard,
            'skip_retrieval': skip,
            'skip_generation': skip,
            'answer': guard.message or '',
        }

    def rewrite_query(self, state: RagState) -> RagState:
        if state.get('skip_retrieval'):
            return {}
        question = state.get('normalized_question', state['question'])
        intent = state.get('intent')
        needs_multi = intent.needs_multi_hop if hasattr(intent, 'needs_multi_hop') else False
        subs = self.rewriter.rewrite(
            question,
            history_summary=state.get('history_summary', ''),
            force=needs_multi,
        )
        logger.info(f'[node.rewrite] {subs.original} -> {subs.sub_queries}')
        return {'sub_queries': subs.sub_queries}

    def retrieve_vector(self, state: RagState) -> RagState:
        if state.get('skip_retrieval'):
            return {}
        all_chunks = []
        for sq in state.get('sub_queries', [state.get('normalized_question', state['question'])]):
            chunks = self.vector.retrieve(sq)
            all_chunks.extend(chunks)
        logger.info(f'[node.retrieve_vector] {len(all_chunks)} chunks')
        return {'vector_chunks': all_chunks}

    def retrieve_keyword(self, state: RagState) -> RagState:
        if state.get('skip_retrieval'):
            return {}
        all_chunks = []
        for sq in state.get('sub_queries', [state.get('normalized_question', state['question'])]):
            chunks = self.keyword.retrieve(sq)
            all_chunks.extend(chunks)
        logger.info(f'[node.retrieve_keyword] {len(all_chunks)} chunks')
        return {'keyword_chunks': all_chunks}

    def retrieve_graph(self, state: RagState) -> RagState:
        if state.get('skip_retrieval'):
            return {}
        resolved = state.get('resolved_terms', [])
        all_chunks = []
        for term in resolved:
            if term.entity_type in ('disease', 'drug', 'gene'):
                try:
                    chunks = self.graph_search.search_by_entity(term.standard, term.entity_type)
                    all_chunks.extend(chunks)
                except Exception as e:
                    logger.warning(f'Graph search failed for {term.standard}: {e}')
        logger.info(f'[node.retrieve_graph] {len(all_chunks)} chunks from {len(resolved)} entities')
        return {'graph_chunks': all_chunks}

    def fuse_and_rerank(self, state: RagState) -> RagState:
        if state.get('skip_retrieval'):
            return {}
        channel_results = {
            'vector': state.get('vector_chunks', []),
            'keyword': state.get('keyword_chunks', []),
            'medical-graph': state.get('graph_chunks', []),
        }
        fused = self.fusion.fuse(channel_results, top_k=15)
        if fused:
            reranked = self.reranker.rerank(state.get('normalized_question', state['question']), fused, top_n=10)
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

    def generate_answer(self, state: RagState) -> RagState:
        if state.get('skip_generation'):
            return {}
        chunks = state.get('reranked_chunks', state.get('fused_chunks', []))
        question = state.get('normalized_question', state['question'])
        history = state.get('history_summary', '')
        if not chunks:
            return {'answer': '抱歉，我的知识库中暂未找到相关证据。'}
        answer = self.generator.generate(question, chunks, history)
        logger.info(f'[node.generate] answer len={len(answer)}')
        citations = []
        for i, c in enumerate(chunks[:8], start=1):
            citations.append({
                'index': i,
                'source_type': c.source,
                'source_display': c.doc_name,
                'pmids': c.pmids,
                'graph_path': c.graph_path,
            })
        return {'answer': answer, 'citations': citations}
