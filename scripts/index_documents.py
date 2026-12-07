from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from typing import Any
import json
from app.infra.vectorstore import get_vectorstore
from app.infra.embedding import get_embedding
from app.infra.logger import logger

MEDICAL_SUFFIXES = {'.txt', '.md', '.json'}


def chunk_text(text: str, chunk_size: int = 512, overlap: int = 64) -> list[str]:
    words = text.split()
    if len(words) <= chunk_size:
        return [text]
    chunks = []
    for i in range(0, len(words), chunk_size - overlap):
        chunk = ' '.join(words[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
        if i + chunk_size >= len(words):
            break
    return chunks


def load_documents(data_dir: str) -> list[dict[str, Any]]:
    dir_path = Path(data_dir)
    if not dir_path.exists():
        logger.warning(f'Data dir not found: {data_dir}')
        return []

    docs = []
    for f in dir_path.iterdir():
        if f.suffix.lower() not in MEDICAL_SUFFIXES:
            continue
        if f.suffix == '.json':
            try:
                data = json.loads(f.read_text(encoding='utf-8'))
                if isinstance(data, list):
                    for item in data:
                        text = item.get('content', item.get('text', ''))
                        if text:
                            docs.append({'content': text, 'source': str(f), 'doc_name': f.stem})
                elif isinstance(data, dict):
                    text = data.get('content', data.get('text', ''))
                    if text:
                        docs.append({'content': text, 'source': str(f), 'doc_name': f.stem})
            except Exception as e:
                logger.warning(f'Failed to parse {f.name}: {e}')
        else:
            docs.append({'content': f.read_text(encoding='utf-8'), 'source': str(f), 'doc_name': f.stem})

    for d in docs:
        logger.info(f'Loaded: {Path(d["source"]).name} ({len(d["content"])} chars)')
    return docs


def build_index(data_dir: str = 'data/documents') -> dict[str, Any]:
    docs = load_documents(data_dir)
    if not docs:
        logger.warning('No documents found')
        return {'documents': 0, 'chunks': 0}

    vs = get_vectorstore()

    all_texts = []
    all_metadatas = []
    for doc in docs:
        chunks = chunk_text(doc['content'], chunk_size=512, overlap=64)
        for i, chunk in enumerate(chunks):
            all_texts.append(chunk)
            all_metadatas.append({
                'source': doc['source'],
                'doc_name': doc['doc_name'],
                'chunk_index': i,
            })

    if not all_texts:
        return {'documents': len(docs), 'chunks': 0}

    ids = [f'{m["doc_name"]}_{m["chunk_index"]}' for m in all_metadatas]

    before = vs.count()
    logger.info(f'Indexing {len(docs)} docs -> {len(all_texts)} chunks (before={before})')

    vs.upsert(ids=ids, texts=all_texts, metadatas=all_metadatas)

    after = vs.count()
    logger.info(f'Index complete: {after} vectors in store')
    return {'documents': len(docs), 'chunks': len(all_texts), 'before': before, 'after': after}


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-dir', default='data/documents')
    args = parser.parse_args()
    result = build_index(args.data_dir)
    print(json.dumps(result, indent=2))
