from __future__ import annotations

import pytest

from app.rag.memory.entity_memory import EntityMemory, get_entity_memory
from app.rag.source.grounding_assembler import GroundingChunksAssembler, SourcesAssembler
from app.core.entities import RetrievedChunk


def test_grounding_assembler_alias():
    chunks = [RetrievedChunk(id="1", text="t", score=0.5, source="vector", doc_name="d", doc_id="d1")]
    out = GroundingChunksAssembler().assemble(chunks)
    assert len(out) == 1
    assert out[0]["doc_name"] == "d"


def test_sources_assembler_alias():
    chunks = [RetrievedChunk(id="1", text="t", score=0.5, source="vector", doc_name="d", doc_id="d1")]
    assert len(SourcesAssembler().assemble(chunks)) == 1


def test_entity_memory_full_cycle():
    mem = EntityMemory()
    from app.core.entities import ResolvedTerm

    t = ResolvedTerm(alias="ad", standard="阿尔茨海默", entity_type="disease", source="dictionary", confidence=1.0)
    mem.remember("c1", t)
    mem.remember("c1", t)  # 幂等
    assert len(mem.recall("c1")) == 1
    mem.clear()
    assert mem.recall("c1") == []


def test_get_entity_memory_singleton():
    assert get_entity_memory() is get_entity_memory()


def test_remember_empty_conversation():
    EntityMemory().remember("", "term")
