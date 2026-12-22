from __future__ import annotations
from dataclasses import dataclass
from typing import Any

from app.core.entities import RetrievedChunk, ResolvedTerm
from app.infra.logger import logger


@dataclass
class CypherTemplate:
    name: str
    query: str
    entity_type: str
    description: str
    param_name: str = "name"


# 7 条医学图谱查询模板 —— 使用具名参数 $name（防注入），与 data/cypher_templates.py 对齐
CYPHER_TEMPLATES: list[CypherTemplate] = [
    CypherTemplate(
        name="DISEASE_GENE_PROTEIN_DRUG",
        query="""MATCH (d:Disease {name: $name})-[r]-(n)
                RETURN d.name AS disease, labels(n) AS ntype, n.name AS target, type(r) AS relation
                LIMIT 20""",
        entity_type="disease",
        description="疾病-基因-蛋白-药物多跳",
    ),
    CypherTemplate(
        name="DISEASE_SYMPTOMS",
        query="""MATCH (d:Disease {name: $name})-[:HAS_SYMPTOM]->(s:Symptom)
                RETURN d.name AS disease, s.name AS symptom, s.description AS desc
                LIMIT 20""",
        entity_type="disease",
        description="疾病症状",
    ),
    CypherTemplate(
        name="DISEASE_TREATED_BY_DRUG",
        query="""MATCH (d:Disease {name: $name})-[:TREATED_BY]->(dr:Drug)
                RETURN d.name AS disease, dr.name AS drug, dr.mechanism AS mechanism
                LIMIT 20""",
        entity_type="disease",
        description="疾病治疗药物",
    ),
    CypherTemplate(
        name="DRUG_TARGET",
        query="""MATCH (dr:Drug {name: $name})-[:TARGETS]->(t)
                RETURN dr.name AS drug, labels(t) AS ttype, t.name AS target
                LIMIT 20""",
        entity_type="drug",
        description="药物靶点",
    ),
    CypherTemplate(
        name="GENE_DISEASE",
        query="""MATCH (g:Gene {name: $name})-[:ASSOCIATED_WITH]->(d:Disease)
                RETURN g.name AS gene, d.name AS disease, d.mechanism AS mechanism
                LIMIT 20""",
        entity_type="gene",
        description="基因-疾病关联",
    ),
    CypherTemplate(
        name="PROTEIN_DISEASE",
        query="""MATCH (p:Protein {name: $name})-[r]-(d:Disease)
                RETURN p.name AS protein, d.name AS disease, type(r) AS relation
                LIMIT 20""",
        entity_type="protein",
        description="蛋白-疾病关联",
    ),
    CypherTemplate(
        name="PATHWAY_COMPONENTS",
        query="""MATCH (pw:Pathway {name: $name})-[:HAS_COMPONENT]->(c)
                RETURN pw.name AS pathway, labels(c) AS ctype, c.name AS component
                LIMIT 20""",
        entity_type="pathway",
        description="通路组成",
    ),
]

# 兼容旧引用名
CYpher_TEMPLATES = CYPHER_TEMPLATES


class MedicalGraphSearch:
    """医学图谱检索通道 —— 对标 Java MedicalGraphSearchChannel。

    按实体类型分发 7 条 Cypher 模板；Neo4j 可用时走 Neo4j，
    否则降级到本地图谱（data/medical_graph.json），保证图谱通道始终有结果。
    """

    def __init__(self) -> None:
        self._neo4j = None
        self._templates = CYPHER_TEMPLATES
        self._local_graph = None

    @property
    def neo4j(self):
        if self._neo4j is None:
            from app.infra.neo4j_client import get_neo4j

            self._neo4j = get_neo4j()
        return self._neo4j

    @property
    def local_graph(self):
        if self._local_graph is None:
            from app.rag.medical.local_graph import LocalMedicalGraph

            self._local_graph = LocalMedicalGraph()
        return self._local_graph

    @property
    def available(self) -> bool:
        return self.neo4j.is_available or self.local_graph.available

    @property
    def backend(self) -> str:
        if self.neo4j.is_available:
            return "neo4j"
        if self.local_graph.available:
            return "local"
        return "none"

    def dispatch_by_entity(self, term: ResolvedTerm) -> list[RetrievedChunk]:
        return self.search_by_entity(term.standard, term.entity_type)

    def search_by_entity(
        self, entity_name: str, entity_type: str | None = None
    ) -> list[RetrievedChunk]:
        if self.backend == "neo4j":
            chunks = self._search_neo4j(entity_name, entity_type)
            if chunks:
                return chunks
        return self._search_local(entity_name, entity_type)

    def _search_neo4j(
        self, entity_name: str, entity_type: str | None = None
    ) -> list[RetrievedChunk]:
        chunks: list[RetrievedChunk] = []
        for tpl in self._templates:
            if entity_type and tpl.entity_type != entity_type:
                continue
            try:
                records = self.neo4j.run(tpl.query, {tpl.param_name: entity_name})
                if not records:
                    continue
                text_parts = []
                for rec in records[:5]:
                    fields = [f"{k}={v}" for k, v in rec.items() if v]
                    text_parts.append(" | ".join(fields))
                text = f"[{tpl.description}] " + "; ".join(text_parts)
                chunks.append(
                    RetrievedChunk(
                        id=f"graph_{tpl.name}_{entity_name}",
                        text=text,
                        score=0.6,
                        source="medical-graph",
                        doc_name=f"graph:{tpl.name}",
                        doc_id=f"graph:{tpl.name}:{entity_name}",
                        graph_path=tpl.name,
                    )
                )
            except Exception as e:
                logger.warning(f"Graph query {tpl.name} failed: {e}")
        logger.info(f"Graph search (neo4j) {entity_name}({entity_type}): {len(chunks)} chunks")
        return chunks

    def _search_local(
        self, entity_name: str, entity_type: str | None = None
    ) -> list[RetrievedChunk]:
        graph = self.local_graph
        if not graph.available:
            return []
        text = graph.describe(entity_name, depth=1)
        if not text:
            return []
        pmids = graph.citations(entity_name)
        chunk = RetrievedChunk(
            id=f"local_graph_{entity_name}",
            text=text,
            score=0.65,
            source="medical-graph",
            doc_name=f"graph:local:{entity_name}",
            doc_id=f"local_graph:{entity_name}",
            pmids=pmids,
            graph_path=f"local:{entity_name}",
        )
        logger.info(f"Graph search (local) {entity_name}({entity_type}): 1 chunk")
        return [chunk]
