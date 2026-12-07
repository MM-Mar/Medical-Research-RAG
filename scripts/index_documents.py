from __future__ import annotations
from pathlib import Path
from typing import Any
import json
from app.infra.vectorstore import get_vectorstore
from app.infra.embedding import get_embedding
from app.infra.logger import logger
from app.core.entities import RetrievedChunk


MEDICAL_SUFFIXES = {'.txt', '.md', '.json', '.pdf'}


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = ' '.join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def load_documents(data_dir: str = 'data/documents') -> list[dict[str, Any]]:
    dir_path = Path(data_dir)
    if not dir_path.exists():
        logger.warning(f'Documents dir not found: {data_dir}, creating empty')
        dir_path.mkdir(parents=True, exist_ok=True)
        return []

    docs = []
    for f in sorted(dir_path.rglob('*')):
        if f.suffix.lower() in MEDICAL_SUFFIXES and f.is_file():
            try:
                content = f.read_text(encoding='utf-8', errors='ignore')
                docs.append({
                    'source': str(f.relative_to(dir_path)),
                    'content': content,
                    'doc_name': f.stem,
                })
                logger.info(f'Loaded: {f.relative_to(dir_path)} ({len(content)} chars)')
            except Exception as e:
                logger.warning(f'Failed {f}: {e}')
    return docs


def build_index(data_dir: str = 'data/documents', collection: str | None = None) -> dict[str, int]:
    docs = load_documents(data_dir)
    if not docs:
        logger.warning('No documents found, returning empty index result')
        return {'documents': 0, 'chunks': 0}

    vs = get_vectorstore(collection_name=collection)

    all_chunks = []
    all_metadatas = []
    for doc in docs:
        chunks = chunk_text(doc['content'], chunk_size=512, overlap=64)
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_metadatas.append({
                'source': doc['source'],
                'doc_name': doc['doc_name'],
                'chunk_index': i,
                'pmids': json.dumps([]),
            })

    if not all_chunks:
        return {'documents': len(docs), 'chunks': 0}

    ids = [f'{doc["doc_name"]}_{i}' for i in range(len(all_chunks))]

    logger.info(f'Indexing {len(docs)} docs → {len(all_chunks)} chunks into {vs.collection.name}')
    vs.collection.add(ids=ids, documents=all_chunks, metadatas=all_metadatas)

    logger.info(f'Index complete: {vs.collection.count()} vectors in {vs.collection.name}')
    return {'documents': len(docs), 'chunks': len(all_chunks)}


if __name__ == '__main__':
    import sys
    data_dir = sys.argv[1] if len(sys.argv) > 1 else 'data/documents'
    result = build_index(data_dir)
    print(json.dumps(result, indent=2))
