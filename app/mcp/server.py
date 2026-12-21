from __future__ import annotations
import json
from mcp.server.mcpserver import MCPServer
from app.rag.service.graph import RAGService
from app.agent.multi_agent_graph import AgentService
from app.rag.medical.normalizer import get_normalizer
from app.rag.medical.guard import get_guard
from app.infra.logger import logger


mcp = MCPServer(
    name='MedicalResearchRAG',
    description='医学研究 RAG + Agent 协作系统',
    version='0.1.0',
)

_rag: RAGService | None = None
_agent: AgentService | None = None


def _get_rag() -> RAGService:
    global _rag
    if _rag is None:
        _rag = RAGService()
    return _rag


def _get_agent() -> AgentService:
    global _agent
    if _agent is None:
        _agent = AgentService()
    return _agent


@mcp.tool()
def query_medical_knowledge(question: str, use_agent: bool = True) -> str:
    """查询医学知识库。输入自然语言医学问题，返回基于文献证据的答案。
    覆盖领域：疾病症状、治疗方案、药物信息、基因-疾病关联、生物标志物。

    Args:
        question: 具体的医学问题
        use_agent: 是否启用多 Agent 协作（默认 True）
    """
    try:
        if use_agent:
            result = _get_agent().query(question)
            answer = result.get('final_answer', '')
        else:
            result = _get_rag().query(question)
            guard = result.get('guard_result')
            if guard and guard.decision != 'pass':
                return f'[Guard-{guard.decision}] {guard.message}'
            answer = result.get('answer', '')
            citations = result.get('citations', [])
            if citations:
                pmids = []
                for c in citations:
                    pmids.extend(c.get('pmids', []))
                if pmids:
                    answer += f'\n\n相关 PMID: {", ".join(str(p) for p in sorted(set(pmids))[:10])}'
        return answer or '知识库中暂未找到相关内容'
    except Exception as e:
        logger.error(f'MCP query failed: {e}')
        return f'查询失败: {e}'


@mcp.tool()
def search_disease_gene_relation(disease: str, gene: str | None = None) -> str:
    """查询疾病与基因的关联。

    Args:
        disease: 疾病名称
        gene: 可选基因符号
    """
    parts = [disease]
    if gene:
        parts.append(gene)
    question = f"{' 和 '.join(parts)} 有什么关系？请列出已知的基因突变、研究发现和治疗意义。"
    return query_medical_knowledge(question, use_agent=True)


@mcp.tool()
def lookup_term_alias(term: str) -> str:
    """查询医学术语的标准名和同义词。

    Args:
        term: 医学术语或缩写
    """
    normalizer = get_normalizer()
    _, resolved = normalizer.normalize(term)
    if resolved:
        results = [{'alias': r.alias, 'standard': r.standard, 'entity_type': r.entity_type} for r in resolved]
        return json.dumps(results, ensure_ascii=False, indent=2)
    return f"未在同义词表中找到 '{term}' 的定义"


@mcp.tool()
def check_medical_guard(question: str) -> str:
    """预检医学问题是否触发 Guard。

    Args:
        question: 预检的医学问题
    """
    guard = get_guard()
    result = guard.check(question, has_evidence=False)
    return json.dumps({
        'decision': result.decision,
        'message': result.message,
        'matched_keywords': result.matched_keywords,
    }, ensure_ascii=False, indent=2)


@mcp.resource("medical://{term}/terms")
def get_term_synonyms(term: str) -> str:
    """术语同义词资源：medical://PD/terms"""
    normalizer = get_normalizer()
    _, resolved = normalizer.normalize(term)
    if not resolved:
        return json.dumps({"term": term, "synonyms": []}, ensure_ascii=False)
    return json.dumps(
        {
            "term": term,
            "standard": resolved[0].standard,
            "entity_type": resolved[0].entity_type,
            "synonyms": [r.alias for r in resolved],
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.resource("medical://disease/{name}/genetic-links")
def get_genetic_links(name: str) -> str:
    """疾病-基因关联资源：medical://disease/帕金森/genetic-links"""
    from app.rag.medical.graph_search import MedicalGraphSearch

    search = MedicalGraphSearch()
    chunks = search.search_by_entity(name, "disease")
    return json.dumps(
        {
            "disease": name,
            "graph_available": search.available,
            "results": [{"text": c.text, "doc_name": c.doc_name, "graph_path": c.graph_path} for c in chunks],
        },
        ensure_ascii=False,
        indent=2,
    )


@mcp.prompt()
def eligibility_criteria_parser(raw_text: str) -> str:
    """纳排条件解析 Prompt 模板。"""
    return f"""你是临床研究纳排条件解析专家。请从以下文本中逐条提取纳排条件：

{raw_text}

请按以下结构输出：
1. 每条条件独立成项
2. 标注"纳入"或"排除"
3. 标注对应的医学术语（如疾病名、基因名、蛋白名）
4. 如果有数值指标，结构化提取（名称 + 阈值）"""


if __name__ == '__main__':
    import sys
    transport = sys.argv[1] if len(sys.argv) > 1 else 'stdio'
    mcp.run(transport=transport)

