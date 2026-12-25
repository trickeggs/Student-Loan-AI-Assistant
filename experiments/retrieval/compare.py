"""Score fixed loan questions offline, or rebuild rankings against the full corpus."""
from __future__ import annotations

import argparse
import json
from copy import deepcopy
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DEFAULT = ROOT / "data/knowledge/doc2dial_gold/studentaid/chunks_section_small_v1.jsonl"
METHODS = ("bm25", "dense", "hybrid", "reranked")


def load():
    rows = [json.loads(line) for line in (HERE / "benchmark.jsonl").read_bytes().splitlines()]
    if len(rows) != 27 or len({r["id"] for r in rows}) != len(rows) or len({
        " ".join(r["query"].lower().split()) for r in rows
    }) != len(rows):
        raise ValueError("Missing or duplicate benchmark questions")
    if any(len(r[m]) != 20 for r in rows for m in METHODS):
        raise ValueError("Each saved ranking must contain 20 candidates")
    return rows


def rank(row, method):
    return next((i for i, n in enumerate(row[method], 1) if n in row["relevant"]), None)


def evaluate(rows, methods):
    for r in rows:
        if not r["relevant"] or not r["span_ids"]:
            raise ValueError(f"Missing relevance labels for {r['id']}")
        for m in methods:
            if not 0 < len(r[m]) <= 20 or len(r[m]) != len(set(r[m])) or not all(
                type(n) is int and 1 <= n <= 978 for n in r[m] + r["relevant"]
            ):
                raise ValueError(f"Invalid ranking for {r['id']} / {m}")
        if "reranked" in methods and (set(r["reranked"][:10]) != set(r["hybrid"][:10])
                                      or r["reranked"][10:] != r["hybrid"][10:]):
            raise ValueError("Reranking must only reorder the first ten candidates")
    print(f"Questions: {len(rows)}   Target documents: {len({r['doc_id'] for r in rows})}")
    print(f"{'Method':<12} {'Hits@3':>8} {'Hits@10':>8} {'Hits@20':>8} {'MRR@20':>9}")
    for method in methods:
        ranks = [rank(row, method) for row in rows]
        hits = [sum(r is not None and r <= k for r in ranks) for k in (3, 10, 20)]
        mrr = sum(1 / r for r in ranks if r) / len(rows)
        print(f"{method:<12} {hits[0]:>8} {hits[1]:>8} {hits[2]:>8} {mrr:>9.4f}")
    if "reranked" in methods:
        print("Top-3 changes after reranking (hybrid -> reranked):")
        for row in rows:
            a, b = rank(row, "hybrid"), rank(row, "reranked")
            if ((a or 21) <= 3) != ((b or 21) <= 3):
                print(f"  {a} -> {b}  {row['query']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT, help="Full section_small JSONL")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--bm25", action="store_true", help="Recompute BM25 without neural models")
    mode.add_argument("--models", type=Path, help="Recompute all rankings using this local models directory")
    args = parser.parse_args()
    rows = load()
    if not (args.bm25 or args.models):
        print("Offline scoring of saved first-pass rankings")
        evaluate(rows, METHODS)
        return
    from search import corpus, run
    docs = corpus(args.corpus, ROOT / "data/manifest.json", rows)
    methods = METHODS[:1] if args.bm25 else METHODS
    actual = deepcopy(rows)
    for case in actual:
        for name in METHODS:
            del case[name]
    run(actual, docs, args.models)
    print("Fresh search on the full corpus")
    evaluate(actual, methods)
    for m in methods:
        changed = sum(a[m] != b[m] for a, b in zip(actual, rows, strict=True))
        print(f"{m}: {changed} / {len(rows)} rankings differ from saved results")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, KeyError, ImportError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
