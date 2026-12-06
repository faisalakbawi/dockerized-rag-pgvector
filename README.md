# dockerized-rag-pgvector

A small retrieval service that keeps its document embeddings in **PostgreSQL
with pgvector** and reaches them through **LangChain** (`langchain-postgres`),
packaged as **docker-compose (api + db)** with a **GitHub Actions CI gate that
runs the retrieval eval against real pgvector**. Built with AI assistance.
It extends my earlier
[arabic-english-finance-rag](https://github.com/faisalakbawi/arabic-english-finance-rag)
project (same corpus method, same e5-small model) with a proper vector
database, LangChain plumbing, and CI.

**Not deployed.** Everything here runs free and locally / in CI; no hosting
account is attached yet.

## Architecture

```
src/corpus.py      -> data/chunks.jsonl   (247 chunks from 53 finance/economics Wikipedia articles,
                                           HF datasets-server search, CC BY-SA 4.0, titles+URLs kept)
src/embeddings.py  -> multilingual-e5-small with the "query: "/"passage: " prefixes it was trained with
src/store.py       -> pgvector (langchain-postgres PGVector) when DATABASE_URL is set,
                      InMemoryVectorStore (langchain-core) otherwise - same search code either way
src/build_index.py -> load chunks into the store
src/app.py         -> FastAPI /search /health
src/evaluate.py    -> hit@1 / hit@5 over eval/questions.jsonl, exit 1 below the floor (the CI gate)
```

## Run it

With Docker (the real pgvector path):

```bash
docker compose up --build        # db (pgvector/pgvector:pg17) -> index -> api on :8000
curl -X POST localhost:8000/search -H 'content-type: application/json' \
     -d '{"query": "what is a soft landing in economics", "k": 3}'
```

Without Docker (in-memory fallback, same retrieval code):

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
python -m pytest tests/ -q       # 5 tests: chunking, retrieval, API
python -m src.evaluate           # the eval against the in-memory store
uvicorn src.app:app
```

## Measured results

Corpus: 247 chunks from 53 articles (about 150 words per chunk, 30-word
overlap, Wikipedia section headings kept as "Title > Section" prefixes).
Eval: 22 hand-written questions (`eval/questions.jsonl`), gold = article title.

| Backend | hit@1 | hit@5 |
|---|---|---|
| In-memory (local run, this sandbox) | 1.000 | 1.000 |
| pgvector (GitHub Actions run) | see CI artifacts (`results/eval.json`) | |

Honest caveats: the corpus is small (247 chunks vs 26,900 in the earlier
project, where dense+BM25 hybrid scored hit@1 = 0.66 on 106 harder questions)
and these 22 questions were written with knowledge of which articles are in
the corpus, so 100% here means the pipeline works end to end, not that
retrieval is solved. The eval's job in this repo is to be a **regression gate
in CI** (hit@1 floor 0.50, exit 1 below it), not a research result.

## CI

`.github/workflows/ci.yml` on every push: starts `pgvector/pgvector:pg17` as a
service, runs the unit tests on the in-memory backend, builds the index into
real pgvector, runs the eval against it, and fails the build if hit@1 drops
below the floor. The eval JSON is uploaded as a build artifact.

## Honest limits

- The dev sandbox used to write this repo has no Docker, so the pgvector path
  is exercised **in CI**, not locally; the local tests cover the shared
  retrieval code against the in-memory backend. The two backends can drift
  (e.g. score scales differ); `search()` results are rank-stable but scores
  are not comparable across backends.
- The corpus builder hits the HF datasets-server search API, which is
  occasionally slow; `data/chunks.jsonl` is committed so normal runs and CI
  never need the network for data.
- English only here; the Arabic side of the earlier project (BM25
  normalisation + multilingual e5) is not ported.
- No answer generation (no LLM): the service returns ranked passages with
  sources, like the earlier project.
