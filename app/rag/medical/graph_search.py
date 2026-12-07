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


CYpher_TEMPLATES: list[CypherTemplate] = [
    CypherTemplate(
        name='DISEASE_GENE_PROTEIN_DRUG',
        query='''MATCH (d:Disease {name: })-[r]-(n)
                RETURN d.name as disease, labels(n) as ntype, n.name as target, type(r) as relation
                LIMIT 20''',
        entity_type='disease',
        description='疾病-基因-蛋白-药物多跳',
    ),
    CypherTemplate(
        name='DISEASE_SYMPTOMS',
        query='''MATCH (d:Disease {name: })-[:HAS_SYMPTOM]->(s:Symptom)
                RETURN d.name as disease, s.name as symptom, s.description as desc
                LIMIT 20''',
        entity_type='disease',
        description='疾病症状',
    ),
    CypherTemplate(
        name='DISEASE_TREATED_BY_DRUG',
        query='''MATCH (d:Disease {name: })-[:TREATED_BY]->(dr:Drug)
                RETURN d.name as disease, dr.name as drug, dr.mechanism as mechanism
                LIMIT 20''',
        entity_type='disease',
        description='疾病治疗药物',
    ),
    CypherTemplate(
        name='DRUG_TARGET',
        query='''MATCH (dr:Drug {name: })-[:TARGETS]->(t)
                RETURN dr.name as drug, labels(t) as ttype, t.name as target
                LIMIT 20''',
        entity_type='drug',
        description='药物靶点',
    ),
    CypherTemplate(
        name='GENE_DISEASE',
        query='''MATCH (g:Gene {name: })-[:ASSOCIATED_WITH]->(d:Disease)
                RETURN g.name as gene, d.name as disease, d.mechanism as mechanism
                LIMIT 20''',
        entity_type='gene',
        description='基因-疾病关联',
    ),
    CypherTemplate(
        name='PROTEIN_DISEASE',
        query='''MATCH (p:Protein {name: })-[r]-(d:Disease)
                RETURN p.name as protein, d.name as disease, type(r) as relation
                LIMIT 20''',
        entity_type='protein',
        description='蛋白-疾病关联',
    ),
    CypherTemplate(
        name='PATHWAY_COMPONENTS',
        query='''MATCH (pw:Pathway {name: })-[:HAS_COMPONENT]->(c)
                RETURN pw.name as pathway, labels(c) as ctype, c.name as component
                LIMIT 20''',
        entity_type='pathway',
        description='通路组成',
    ),
]


class MedicalGraphSearch:
    def __init__(self) -> None:
        self._neo4j = None
        self._templates = CYpher_TEMPLATES

    @property
    def neo4j(self):
        if self._neo4j is None:
            from app.infra.neo4j_client import get_neo4j
            self._neo4j = get_neo4j()
        return self._neo4j

    @property
    def available(self) -> bool:
        return self.neo4j.is_available

    def search_by_entity(self, entity_name: str, entity_type: str | None = None) -> list[RetrievedChunk]:
        if not self.available:
            return []

        chunks: list[RetrievedChunk] = []
        for tpl in self._templates:
            if entity_type and tpl.entity_type != entity_type:
                continue
            try:
                records = self.neo4j.run(tpl.query, {'entity': entity_name})
                if not records:
                    continue
                text_parts = []
                for rec in records[:5]:
                    fields = [f'{k}={v}' for k, v in rec.items() if v]
                    text_parts.append(' | '.join(fields))
                text = f'[{tpl.description}] ' + '; '.join(text_parts)
                chunks.append(RetrievedChunk(
                    text=text,
                    score=0.6,
                    source='medical-graph',
                    doc_name=f'graph:{tpl.name}',
                    graph_path=[tpl.name],
                ))
            except Exception as e:
                logger.warning(f'Graph query {tpl.name} failed: {e}')
        logger.info(f'Graph search {entity_name}({entity_type}): {len(chunks)} chunks')
        return chunks

    def dispatch_by_entity(self, term: ResolvedTerm) -> list[RetrievedChunk]:
        return self.search_by_entity(term.standard, term.entity_type)
