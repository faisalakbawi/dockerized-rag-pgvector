"""Build the demo corpus: finance/economics Wikipedia articles via the Hugging Face
datasets-server full-text search, chunked into ~150-word passages.

Same method as the arabic-english-finance-rag project this repo extends.
Wikipedia text is CC BY-SA 4.0; title and URL are kept on every chunk.

usage: python -m src.corpus [queries...]   # defaults to a small finance set
"""
import json
import sys
import urllib.parse
import urllib.request

from src.chunk import chunk_document
from src.config import CHUNKS_PATH

QUERIES = ["bitcoin", "inflation rate", "central bank monetary policy", "stock market",
           "bond market yield", "foreign exchange market", "recession economic growth",
           "stablecoin", "interest rates", "venture capital"]
PER_QUERY = 8  # articles per query; keeps the corpus ~400 chunks so CI stays fast


def search_wikipedia(query: str, limit: int) -> list[dict]:
    url = ("https://datasets-server.huggingface.co/search?" + urllib.parse.urlencode(
        {"dataset": "wikimedia/wikipedia", "config": "20231101.en",
         "split": "train", "query": query, "offset": 0, "length": limit}))
    with urllib.request.urlopen(url, timeout=90) as r:
        d = json.load(r)
    return [row["row"] for row in d.get("rows", [])]


def build_corpus(queries: list[str] | None = None, per_query: int = PER_QUERY) -> list[dict]:
    seen, chunks, cid = set(), [], 0
    for q in (queries or QUERIES):
        for row in search_wikipedia(q, per_query):
            if row["title"] in seen or len(row["text"]) < 1500:
                continue
            seen.add(row["title"])
            for ch in chunk_document(row["title"], row["text"]):
                chunks.append({"chunk_id": cid, "doc_title": row["title"],
                               "title": ch["title"], "url": row["url"], "text": ch["text"]})
                cid += 1
    return chunks


def main() -> None:
    queries = sys.argv[1:] or None
    chunks = build_corpus(queries)
    with open(CHUNKS_PATH, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    print(f"wrote {len(chunks)} chunks from {len({c['doc_title'] for c in chunks})} articles to {CHUNKS_PATH}")


if __name__ == "__main__":
    main()
