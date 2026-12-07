"""
医学图谱多跳 Cypher 查询模板 —— 从 yiliaoRAG Java CypherTemplates.java 迁移

实体: Disease | Symptom | Gene | Protein | Drug | Literature
关系: CAUSES | TREATS | ASSOCIATED_WITH | TARGETS | EXPRESSES | CITED_IN

所有模板使用具名参数（$param），由 Neo4j Driver 做参数绑定防注入
"""

from __future__ import annotations


CYPHER_TEMPLATES: dict[str, str] = {
    "DISEASE_GENE_PROTEIN_DRUG": """MATCH (d:Disease {name: $disease})
            -[:ASSOCIATED_WITH]->(g:Gene)
            -[:EXPRESSES]->(p:Protein)
            <-[:TARGETS]-(drug:Drug)
            OPTIONAL MATCH (drug)-[:CITED_IN]->(lit:Literature)
            RETURN g.name AS gene, p.name AS protein, drug.name AS drug, collect(DISTINCT lit.pmid) AS pmids
            LIMIT $limit""",
    "DISEASE_SYMPTOMS": """MATCH (d:Disease {name: $disease})-[:CAUSES]->(s:Symptom)
            OPTIONAL MATCH (s)-[:CITED_IN]->(lit:Literature)
            RETURN s.name AS symptom, collect(DISTINCT lit.pmid) AS pmids
            LIMIT $limit""",
    "DRUG_PROTEIN_GENE_DISEASE": """MATCH (drug:Drug {name: $drug})-[:TARGETS]->(p:Protein)
            <-[:EXPRESSES]-(g:Gene)-[:ASSOCIATED_WITH]->(d:Disease)
            OPTIONAL MATCH (drug)-[:CITED_IN]->(lit:Literature)
            RETURN p.name AS protein, g.name AS gene, d.name AS disease, collect(DISTINCT lit.pmid) AS pmids
            LIMIT $limit""",
    "DRUG_TREATS_DISEASE": """MATCH (drug:Drug {name: $drug})-[:TREATS]->(d:Disease)
            OPTIONAL MATCH (drug)-[:CITED_IN]->(lit:Literature)
            RETURN d.name AS disease, collect(DISTINCT lit.pmid) AS pmids
            LIMIT $limit""",
    "DISEASE_TREATED_BY_DRUG": """MATCH (d:Disease {name: $disease})<-[:TREATS]-(drug:Drug)
            OPTIONAL MATCH (drug)-[:CITED_IN]->(lit:Literature)
            RETURN drug.name AS drug, collect(DISTINCT lit.pmid) AS pmids
            LIMIT $limit""",
    "GENE_ASSOCIATED_DISEASE": """MATCH (g:Gene {name: $gene})-[:ASSOCIATED_WITH]->(d:Disease)
            OPTIONAL MATCH (g)-[:CITED_IN]->(lit:Literature)
            RETURN d.name AS disease, collect(DISTINCT lit.pmid) AS pmids
            LIMIT $limit""",
    "FIND_ENTITY_BY_NAME": """MATCH (n)
            WHERE n.name CONTAINS $keyword
              AND labels(n) IN [['Disease'],['Symptom'],['Gene'],['Protein'],['Drug']]
            RETURN labels(n)[0] AS type, n.name AS name
            LIMIT $limit""",
}
