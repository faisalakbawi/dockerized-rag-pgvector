"""Vector store selection: pgvector when DATABASE_URL is set, in-memory otherwise.

The retrieval code is identical against both backends - only the store changes.
Production/CI/Docker run pgvector (Postgres); laptop runs without Docker fall
back to langchain-core's InMemoryVectorStore so tests and the API still work.
The CI workflow runs the eval against real pgvector and is the authoritative
check of the Postgres path (the dev sandbox used to write this repo has no
Docker, so pgvector itself is exercised in CI, not locally).
"""
from __future__ import annotations

from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStore

from src.config import COLLECTION, DATABASE_URL


def get_store(embeddings) -> VectorStore:
    if DATABASE_URL:
        from langchain_postgres import PGVector
        return PGVector(embeddings=embeddings, collection_name=COLLECTION,
                        connection=DATABASE_URL, use_jsonb=True)
    from langchain_core.vectorstores import InMemoryVectorStore
    return InMemoryVectorStore(embedding=embeddings)


def search(store: VectorStore, query: str, k: int = 5) -> list[dict]:
    """Ranked results as plain dicts with passage, title, url and score."""
    out = []
    for doc, score in store.similarity_search_with_score(query, k=k):
        m = doc.metadata
        out.append({"text": doc.page_content, "title": m.get("title", ""),
                    "url": m.get("url", ""), "score": float(score)})
    return out


def add_chunks(store: VectorStore, chunks: list[dict], batch: int = 64) -> int:
    docs = [Document(page_content=c["text"],
                     metadata={"title": c.get("title", ""), "url": c.get("url", ""),
                               "chunk_id": c.get("chunk_id", i)})
            for i, c in enumerate(chunks)]
    total = 0
    for i in range(0, len(docs), batch):
        store.add_documents(docs[i:i + batch])
        total += len(docs[i:i + batch])
    return total
