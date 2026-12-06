"""Eval: hit@1 / hit@5 over eval/questions.jsonl against the vector store.

usage: python -m src.evaluate [--k 5]
Exit code 1 if hit@1 drops below the floor (used as the CI gate).
"""
import argparse
import json

from src.config import CHUNKS_PATH, QUESTIONS_PATH
from src.embeddings import get_embeddings
from src.store import add_chunks, get_store, search

FLOOR_HIT1 = 0.50  # small corpus, strong questions; see results/ for measured values


def run_eval(k: int = 5) -> dict:
    questions = [json.loads(l) for l in open(QUESTIONS_PATH, encoding="utf-8")]
    emb = get_embeddings()
    store = get_store(emb)
    chunks = [json.loads(l) for l in open(CHUNKS_PATH, encoding="utf-8")]
    add_chunks(store, chunks)
    hit1 = hitk = 0
    details = []
    for q in questions:
        res = search(store, q["question"], k=k)
        gold = q["gold_title"]
        ranks = [r["title"].split(" > ")[0] for r in res]
        h1 = ranks[0] == gold if ranks else False
        hk = gold in ranks
        hit1 += h1; hitk += hk
        details.append({"question": q["question"], "gold": gold,
                        "hit1": h1, "hitk": hk, "top1": ranks[0] if ranks else None})
    n = len(questions)
    return {"n": n, "k": k, "hit_at_1": round(hit1 / n, 3), f"hit_at_{k}": round(hitk / n, 3),
            "details": details}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--out", default="results/eval.json")
    args = ap.parse_args()
    import os
    os.makedirs("results", exist_ok=True)
    r = run_eval(args.k)
    with open(args.out, "w") as f:
        json.dump(r, f, indent=2)
    print(f"hit@1={r['hit_at_1']}  hit@{args.k}={r[f'hit_at_{args.k}']}  n={r['n']}")
    if r["hit_at_1"] < FLOOR_HIT1:
        print(f"FAIL: hit@1 {r['hit_at_1']} below floor {FLOOR_HIT1}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
