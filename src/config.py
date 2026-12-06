"""Shared config. Everything is overridable by env so CI and Docker can point elsewhere."""
import os

DATABASE_URL = os.environ.get("DATABASE_URL", "")  # e.g. postgresql+psycopg://rag:rag@db:5432/rag
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "intfloat/multilingual-e5-small")
COLLECTION = os.environ.get("RAG_COLLECTION", "finance_chunks")
CHUNKS_PATH = os.environ.get("CHUNKS_PATH", "data/chunks.jsonl")
QUESTIONS_PATH = os.environ.get("QUESTIONS_PATH", "eval/questions.jsonl")
