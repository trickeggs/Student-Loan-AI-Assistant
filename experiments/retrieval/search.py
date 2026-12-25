"""Recompute the StudentAid first-pass rankings. No model download or cache writes."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)?|[\u4e00-\u9fff]", re.I)
MODELS = ("bge-small-en-v1.5", "ms-marco-MiniLM-L-6-v2")


def corpus(path, manifest, cases):
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    spec = json.loads(manifest.read_bytes())["knowledge"]["views"]["section_small"]
    if hashlib.sha256(raw).hexdigest() != spec["sha256_lf"]:
        raise ValueError("Use the unmodified section_small corpus from scripts/build_knowledge.py")
    rows = {i: json.loads(line) for i, line in enumerate(raw.splitlines(), 1)}
    for case in cases:
        gold = [n for n, doc in rows.items() if doc["doc_id"] == case["doc_id"]
                and set(case["span_ids"]).intersection(doc["span_ids"])]
        if not gold or gold != case["relevant"]:
            raise ValueError(f"Gold spans do not match corpus for {case['id']}")
    return rows


def bm25_index(texts):
    # Same tokenizer, k1 and b as the product's BM25 index.
    counts = [Counter(TOKEN.findall(text.lower())) for text in texts]
    lengths = [sum(row.values()) for row in counts]
    avg = sum(lengths) / len(lengths)
    df = Counter(term for row in counts for term in row)
    idf = {w: math.log(1 + (len(counts) - n + .5) / (n + .5)) for w, n in df.items()}

    def score(query):
        terms = TOKEN.findall(query.lower())
        return [sum(idf[t] * tf[t] * 2.5 / (tf[t] + 1.5 * (.25 + .75 * size / avg))
                    for t in terms if t in tf) for tf, size in zip(counts, lengths, strict=True)]
    return score


def top20(scores):
    # The corpus is numbered from one. Stable sorting retains file order on ties.
    return sorted((i for i, score in enumerate(scores, 1) if score > 0),
                  key=lambda i: -scores[i - 1])[:20]


def fuse(sparse, dense, docs):
    weights = Counter()
    for ranking in (sparse, dense):
        for rank, n in enumerate(ranking, 1):
            weights[n] += 1 / (60 + rank)
    return sorted(weights, key=lambda n: (-weights[n], docs[n]["chunk_id"]))[:20]


def run(cases, docs, models):
    texts = [f"{d['title']}\n{d['content']}\n{' '.join(d['tags'])}".strip() for d in docs.values()]
    score = bm25_index(texts)
    for case in cases:
        case["bm25"] = top20(score(case["query"]))
    if models is None:
        return

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    bge, mini = [models / folder for folder in MODELS]
    for path in (bge, mini):
        if not (path / "model.safetensors").is_file():
            raise ValueError(f"Missing local model in {path}")
    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    torch.set_num_threads(min(6, os.cpu_count() or 1))
    encoder = SentenceTransformer(str(bge.resolve()), device="cpu")
    tokenizer = AutoTokenizer.from_pretrained(mini, local_files_only=True)
    ranker = AutoModelForSequenceClassification.from_pretrained(mini, local_files_only=True).eval()
    with torch.inference_mode():
        vectors = encoder.encode(texts, batch_size=48, normalize_embeddings=True, show_progress_bar=False)
        for case in cases:
            query = case["query"]
            vector = encoder.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
            case["dense"] = top20(vectors @ vector)
            case["hybrid"] = fuse(case["bm25"], case["dense"], docs)
            pool = case["hybrid"][:10]
            pairs = [f"{docs[i]['title']}\n{' '.join(docs[i]['tags'])}\n{docs[i]['content']}".strip()
                     for i in pool]
            batch = tokenizer([query] * len(pool), pairs, padding=True, truncation=True,
                              max_length=512, return_tensors="pt")
            scores = torch.sigmoid(ranker(**batch).logits.reshape(-1)).tolist()
            first = sorted(range(len(pool)), key=lambda j: -scores[j])
            case["reranked"] = [pool[j] for j in first] + case["hybrid"][10:]
