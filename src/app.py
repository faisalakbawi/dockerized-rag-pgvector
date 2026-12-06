"""FastAPI service over the vector store: /search, /health.

Reads DATABASE_URL like every other entry point: pgvector when set, in-memory
store otherwise (built from data/chunks.jsonl at startup).
"""
import json
import os
import time

from fastapi import FastAPI
from pydantic import BaseModel

from src.config import CHUNKS_PATH
from src.embeddings import get_embeddings
from src.store import add_chunks, get_store, search

app = FastAPI(title="dockerized-rag-pgvector")
_store = None


def get_app_store():
    global _store
    if _store is None:
        emb = get_embeddings()
        _store = get_store(emb)
        if _store.__class__.__name__ == "InMemoryVectorStore":
            chunks = [json.loads(l) for l in open(CHUNKS_PATH, encoding="utf-8")]
            add_chunks(_store, chunks)
    return _store


class SearchRequest(BaseModel):
    query: str
    k: int = 5


@app.get("/health")
def health():
    return {"status": "ok", "backend": get_app_store().__class__.__name__}


@app.post("/search")
def search_endpoint(req: SearchRequest):
    t0 = time.time()
    results = search(get_app_store(), req.query, k=max(1, min(req.k, 20)))
    return {"query": req.query, "latency_ms": round((time.time() - t0) * 1000, 1),
            "results": results}
