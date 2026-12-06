"""Load chunks.jsonl into the vector store (pgvector when DATABASE_URL is set).

usage: python -m src.build_index
"""
import json

from src.config import CHUNKS_PATH
from src.embeddings import get_embeddings
from src.store import add_chunks, get_store


def main() -> None:
    chunks = [json.loads(l) for l in open(CHUNKS_PATH, encoding="utf-8")]
    emb = get_embeddings()
    store = get_store(emb)
    n = add_chunks(store, chunks)
    print(f"indexed {n} chunks into {'pgvector' if store.__class__.__name__ != 'InMemoryVectorStore' else 'in-memory store'}")


if __name__ == "__main__":
    main()
