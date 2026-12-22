from __future__ import annotations
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import argparse
import asyncio
import json

from app.rag.ingestion.pipeline import IngestionEngine
from app.rag.ingestion.nodes import (
    ChunkerNode,
    EnhancerNode,
    EnricherNode,
    IndexerNode,
    ParserNode,
)
from app.rag.parser.base import DocumentSource
from app.rag.parser import detect_doc_type


def collect_sources(data_dir: str) -> list[DocumentSource]:
    dir_path = Path(data_dir)
    if not dir_path.exists():
        return []
    sources: list[DocumentSource] = []
    for f in sorted(dir_path.iterdir()):
        if not f.is_file():
            continue
        doc_type = detect_doc_type(f.name)
        if doc_type in ("unknown", "json"):
            continue
        sources.append(DocumentSource(doc_name=f.name, path=str(f), doc_type=doc_type))
    return sources


async def ingest_dir(data_dir: str = "data/documents") -> list[dict]:
    sources = collect_sources(data_dir)
    if not sources:
        return []
    engine = IngestionEngine(
        nodes=[ParserNode(), ChunkerNode(), EnhancerNode(), EnricherNode(), IndexerNode()]
    )
    results = await engine.run(sources)
    return [r if isinstance(r, dict) else vars(r) for r in results]


def main() -> None:
    parser = argparse.ArgumentParser(description="批量入库文档")
    parser.add_argument("--data-dir", default="data/documents")
    args = parser.parse_args()
    results = asyncio.run(ingest_dir(args.data_dir))
    print(json.dumps(results, indent=2, ensure_ascii=False, default=str))


if __name__ == "__main__":
    main()
