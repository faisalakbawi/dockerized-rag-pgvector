"""Retrieval tests on the in-memory backend (no Docker needed locally).

The same search() code runs against pgvector in CI; these tests pin the
behavior of the shared code path: chunking, e5 prefixes, result shape, and
that easy questions retrieve their gold article at rank 1.
"""
import json
import unittest

from src.chunk import chunk_document
from src.config import CHUNKS_PATH
from src.embeddings import get_embeddings
from src.store import add_chunks, get_store, search

STORE = None


def store_once():
    global STORE
    if STORE is None:
        emb = get_embeddings()
        STORE = get_store(emb)
        assert STORE.__class__.__name__ == "InMemoryVectorStore"  # no DATABASE_URL in tests
        chunks = [json.loads(l) for l in open(CHUNKS_PATH, encoding="utf-8")]
        add_chunks(STORE, chunks)
    return STORE


class TestChunking(unittest.TestCase):
    def test_chunks_carry_title_prefix_and_skip_reference_sections(self):
        text = ("The bank sets rates. " * 40 + "\n== History ==\n" + "It was founded in 1694. " * 40
                + "\n== References ==\n" + "citation " * 80)
        chunks = chunk_document("Test Bank", text)
        assert chunks and all(c["title"].startswith("Test Bank") for c in chunks)
        assert any("History" in c["title"] for c in chunks)
        assert not any("References" in c["title"] for c in chunks)
        assert not any("citation citation" in c["text"] for c in chunks)


class TestRetrieval(unittest.TestCase):
    def test_result_shape(self):
        res = search(store_once(), "What does a central bank do?", k=3)
        assert len(res) == 3
        for r in res:
            assert set(r) == {"text", "title", "url", "score"}
            assert r["url"].startswith("https://")

    def test_obvious_questions_hit_gold_at_rank_1(self):
        cases = [("What is the Z-spread of a bond?", "Z-spread"),
                 ("What does NAIRU stand for?", "NAIRU"),
                 ("What is the lipstick index?", "Lipstick index")]
        store = store_once()
        for q, gold in cases:
            top = search(store, q, k=1)[0]
            assert top["title"].split(" > ")[0] == gold, f"{q!r} -> {top['title']!r}"


if __name__ == "__main__":
    unittest.main()
