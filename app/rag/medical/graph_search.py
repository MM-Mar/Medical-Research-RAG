from __future__ import annotations
from typing import Any
from app.core.entities import RetrievedChunk, SourceRef
from app.infra.logger import logger
from app.infra.neo4j_client import get_neo4j
from data.cypher_templates import CYPHER_TEMPLATES


ENTITY_TYPE_MAP = {
    'disease': ['DISEASE_GENE_PROTEIN_DRUG', 'DISEASE_SYMPTOMS', 'DISEASE_TREATED_BY_DRUG'],
    'drug': ['DRUG_PROTEIN_GENE_DISEASE', 'DRUG_TREATS_DISEASE'],
    'gene': ['GENE_ASSOCIATED_DISEASE'],
    'protein': [],
    'symptom': [],
}


class MedicalGraphSearch:
    """医学图谱多跳检索 —— 对标 Java MedicalGraphSearchChannel dispatchByEntity"""

    def __init__(self) -> None:
        self.neo4j = get_neo4j()
        self.templates = CYPHER_TEMPLATES

    def search_by_entity(
        self,
        entity_name: str,
        entity_type: str,
        limit: int = 5,
    ) -> list[RetrievedChunk]:
        queries = ENTITY_TYPE_MAP.get(entity_type.lower(), [])
        if not queries:
            queries = ['FIND_ENTITY_BY_NAME']

        chunks: list[RetrievedChunk] = []
        for tmpl_name in queries:
            cypher = self.templates.get(tmpl_name)
            if not cypher:
                continue
            params = self._build_params(tmpl_name, entity_name, limit)
            try:
                records = self.neo4j.run(cypher, params)
                for rec in records:
                    chunk = self._record_to_chunk(rec, entity_name, tmpl_name)
                    if chunk:
                        chunks.append(chunk)
            except Exception as e:
                logger.warning(f'Graph query {tmpl_name} failed: {e}')

        return chunks[:limit]

    def _build_params(self, tmpl_name: str, entity: str, limit: int) -> dict[str, Any]:
        params: dict[str, Any] = {'limit': limit}
        if 'DISEASE' in tmpl_name.upper():
            params['disease'] = entity
        elif 'DRUG' in tmpl_name.upper():
            params['drug'] = entity
        elif 'GENE' in tmpl_name.upper():
            params['gene'] = entity
        elif 'FIND_ENTITY' in tmpl_name:
            params['keyword'] = entity
        return params

    def _record_to_chunk(self, record: dict, entity: str, tmpl: str) -> RetrievedChunk | None:
        try:
            text_parts = []
            for k, v in record.items():
                if k != 'pmids':
                    text_parts.append(f'{k}: {v}')
            text = f'[{entity} 图谱] ' + ' | '.join(text_parts)
            pmids = record.get('pmids', [])
            return RetrievedChunk(
                id=f'graph_{entity}_{tmpl}_{hash(text) & 0xFFFF}',
                text=text,
                score=0.85,
                source='medical-graph',
                doc_name='MedicalGraph',
                pmids=list(pmids) if isinstance(pmids, list) else [],
                graph_path=tmpl,
                payload=record,
            )
        except Exception as e:
            logger.warning(f'Failed to convert graph record: {e}')
            return None
