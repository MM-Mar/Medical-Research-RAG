from __future__ import annotations
from langchain_core.tools import tool
from app.rag.service.graph import RAGService
from app.infra.logger import logger


_rag_service: RAGService | None = None


def _get_rag() -> RAGService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService()
    return _rag_service


@tool
def query_medical_knowledge(question: str) -> str:
    """查询医学知识库。用于回答医学问题，包括疾病症状、治疗方案、药物信息、基因与疾病关联等。输入自然语言问题，返回基于文献证据的答案和引用来源。

    Args:
        question: 具体的医学问题
    """
    try:
        result = _get_rag().query(question)
        answer = result.get('answer', '')
        citations = result.get('citations', [])
        guard = result.get('guard_result')
        if guard and guard.decision != 'pass':
            return f"[Guard {guard.decision}] {guard.message}"
        citation_text = ''
        if citations:
            parts = []
            for c in citations[:5]:
                src = c.get('source_display', c.get('source_type', ''))
                pmids = c.get('pmids', [])
                pmid_str = ', '.join(str(p) for p in pmids[:3]) if pmids else 'N/A'
                parts.append(f"[{c['index']}] {src} (PMIDs: {pmid_str})")
            citation_text = '\n'.join(parts)
        return f"{answer}\n\n引用来源:\n{citation_text}" if citation_text else answer
    except Exception as e:
        logger.error(f'query_medical_knowledge failed: {e}')
        return f"查询失败: {e}"


@tool
def search_literature(disease: str, gene: str | None = None) -> str:
    """搜索医学文献。用于查找特定疾病或基因相关的最新研究。

    Args:
        disease: 疾病名称，如 'Parkinson'、'Alzheimer'
        gene: 可选，基因符号，如 'LRRK2'、'APP'
    """
    try:
        query_parts = [disease]
        if gene:
            query_parts.append(gene)
        question = f"{' 和 '.join(query_parts)} 有什么关系？相关研究有哪些？"
        result = _get_rag().query(question)
        answer = result.get('answer', '')
        citations = result.get('citations', [])
        if citations:
            pmids: set[str] = set()
            for c in citations:
                pmids.update(str(p) for p in c.get('pmids', []) or [])
            return f"{answer}\n\n相关 PMID: {', '.join(sorted(pmids)[:10])}"
        return answer
    except Exception as e:
        logger.error(f'search_literature failed: {e}')
        return f"文献搜索失败: {e}"


@tool
def get_medical_term_aliases(term: str) -> str:
    """查询医学术语的同义词/别名。

    Args:
        term: 医学术语或缩写，如 'PD'、'AD'、'左旋多巴'
    """
    from app.rag.medical.normalizer import get_normalizer
    n = get_normalizer()
    _, resolved = n.normalize(term)
    if resolved:
        lines = [f"  {r.alias} → {r.standard} ({r.entity_type})" for r in resolved]
        return f"术语解析结果:\n" + '\n'.join(lines)
    return f"未找到 '{term}' 的同义词定义"


ALL_TOOLS = [query_medical_knowledge, search_literature, get_medical_term_aliases]
