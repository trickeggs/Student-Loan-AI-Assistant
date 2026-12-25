"""Cached Doc2Dial sparse and dense search using repository chunk metadata."""
from __future__ import annotations

from dataclasses import replace
import hashlib
import os
from pathlib import Path
from uuid import uuid4

import numpy as np

from src.rag.embeddings import TfidfCharNgramEmbedder
from src.rag.knowledge import load_knowledge_chunks
from src.rag.retriever import Bm25Index
from src.runtime.demo_contracts import DOMAINS, ROOT
from src.runtime.types import RetrievalHit

MODELS = Path(os.environ.get("LOAN_MODELS", ROOT / "models")).resolve()
BGE = MODELS / "bge-small-en-v1.5"
MINILM = MODELS / "ms-marco-MiniLM-L-6-v2"
INDEX_ROOT = ROOT / ".cache/demo_vectors"
STRATEGIES = ("section_small", "section_medium", "span_atomic")


def encoder(device="cpu"):
    import torch
    from sentence_transformers import SentenceTransformer
    if device == "cpu":
        torch.set_num_threads(min(6, os.cpu_count() or 1))
    return SentenceTransformer(str(BGE), device=device)


def installed(model: Path):
    return all((model / file).is_file() for file in
               ("model.safetensors", "config.json", "tokenizer.json", "verified-demo.json"))


def corpus(domain, strategy):
    if domain not in DOMAINS or strategy not in STRATEGIES:
        raise ValueError("Unsupported Doc2Dial scope")
    return ROOT / f"data/knowledge/doc2dial_gold/{domain}/chunks_{strategy}_v1.jsonl"


def vector_path(source: Path) -> Path:
    # Hash both the exact corpus and model manifest. A new text layout must bump v1.
    fingerprint = hashlib.sha256(source.read_bytes() + (BGE / "verified-demo.json").read_bytes())
    return INDEX_ROOT / f"{source.parent.name}_{source.stem}_searchtext1_{fingerprint.hexdigest()[:16]}.npy"


class CorpusIndex:
    def __init__(self, domain, strategy):
        self.source = corpus(domain, strategy)
        self.chunks = load_knowledge_chunks((self.source,))
        self.texts = [item.search_text for item in self.chunks]
        self._bm25 = self._tfidf = self._sparse = self._matrix = None
        self._ids = {c.chunk_id for c in self.chunks}

    def contains(self, evidence_id):
        return evidence_id in self._ids

    def vectors(self, model):
        if self._matrix is not None:
            return self._matrix
        cache = vector_path(self.source)
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            encoded = model.encode(self.texts, batch_size=48, normalize_embeddings=True,
                                   show_progress_bar=False, convert_to_numpy=True)
            temp = cache.with_suffix(f".{uuid4().hex}.npy")
            np.save(temp, encoded.astype("float32"), allow_pickle=False)
            temp.replace(cache)
        matrix = np.load(cache, mmap_mode="r", allow_pickle=False)
        if matrix.shape != (len(self.texts), model.get_sentence_embedding_dimension()) or not np.isfinite(matrix).all():
            raise ValueError("Invalid cached vector index")
        self._matrix = matrix
        return self._matrix

    def search(self, method, query, k, model=None):
        if method == "bm25":
            if self._bm25 is None:
                self._bm25 = Bm25Index(self.texts)
            scores = np.asarray(self._bm25.score(query))
        elif method == "tfidf":
            if self._tfidf is None:
                self._tfidf = TfidfCharNgramEmbedder()
                self._tfidf.fit(self.texts)
                self._sparse = self._tfidf.encode(self.texts)
            scores = (self._sparse @ self._tfidf.encode([query]).T).toarray().ravel()
        elif method == "dense":
            q = model.encode([query], normalize_embeddings=True, show_progress_bar=False)[0]
            scores = self.vectors(model) @ q
        else:
            raise ValueError(method)
        hits = []
        for i in np.argsort(-scores, kind="stable")[:k]:
            c, score = self.chunks[i], float(scores[i])
            if score <= 0:
                continue
            hits.append(RetrievalHit(chunk_id=c.chunk_id, domain=c.domain, title=c.title,
                source=c.source, content=c.content, tags=c.tags, doc_id=c.doc_id, span_ids=c.span_ids,
                raw_score=score, score=score, retrieval_backend=method,
                score_components={method + "_rank": len(hits) + 1, method + "_score": score}))
        return hits


def rrf(sparse, dense, k, constant=60):
    """The same normalized reciprocal rank fusion as DomainRetriever, with both ranks."""
    union = {}
    for channel in (sparse, dense):
        for rank, hit in enumerate(channel, 1):
            entry = union.setdefault(hit.chunk_id, [hit, 0.0, {}])
            entry[1] += 1.0 / (constant + rank)
            entry[2].update(hit.score_components)
    ordered = sorted(union.values(), key=lambda item: (-item[1], item[0].chunk_id))
    return [replace(h, retrieval_backend="hybrid_rrf", raw_score=s * (constant + 1) / 2,
                    score=s * (constant + 1) / 2, score_components={**parts, "rrf_score": s})
            for h, s, parts in ordered[:k]]
