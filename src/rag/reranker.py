from __future__ import annotations

import math
import re
from pathlib import Path
from dataclasses import replace

from src.runtime.types import RetrievalHit


TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)?|[\u4e00-\u9fff]", re.IGNORECASE)
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "for",
    "from",
    "how",
    "i",
    "if",
    "in",
    "is",
    "it",
    "my",
    "of",
    "on",
    "or",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "who",
    "will",
    "with",
    "you",
    "your",
}


NORMALIZED_TOKENS = {
    "applied": "apply",
    "applying": "apply",
    "application": "apply",
    "applications": "apply",
    "certification": "certify",
    "certifications": "certify",
    "certified": "certify",
    "certify": "certify",
    "documentation": "document",
    "documents": "document",
    "recertification": "certify",
    "recertifications": "certify",
    "recertified": "certify",
    "recertify": "certify",
}


def normalize_token(token: str) -> str:
    lowered = token.lower()
    if lowered in NORMALIZED_TOKENS:
        return NORMALIZED_TOKENS[lowered]
    if len(lowered) > 4 and lowered.endswith("ies"):
        return f"{lowered[:-3]}y"
    if len(lowered) > 4 and lowered.endswith("es"):
        return lowered[:-2]
    if len(lowered) > 3 and lowered.endswith("s"):
        return lowered[:-1]
    return lowered


def tokenize(text: str) -> list[str]:
    return [normalize_token(match.group(0)) for match in TOKEN_PATTERN.finditer(text)]


def content_terms(text: str) -> list[str]:
    return [token for token in tokenize(text) if token not in STOPWORDS]


def _coverage(query_terms: list[str], candidate_text: str) -> float:
    if not query_terms:
        return 0.0
    candidate_terms = set(content_terms(candidate_text))
    if not candidate_terms:
        return 0.0
    return len(set(query_terms) & candidate_terms) / len(set(query_terms))


def _phrase_coverage(query_terms: list[str], candidate_text: str) -> float:
    if len(query_terms) < 2:
        return 0.0
    candidate = " ".join(content_terms(candidate_text))
    if not candidate:
        return 0.0
    query_phrases = [
        f"{left} {right}"
        for left, right in zip(query_terms, query_terms[1:], strict=False)
        if left != right
    ]
    if not query_phrases:
        return 0.0
    matched = sum(1 for phrase in query_phrases if phrase in candidate)
    return matched / len(query_phrases)


def _length_quality(hit: RetrievalHit) -> float:
    token_count = len(content_terms(hit.content))
    if token_count <= 0:
        return 0.0
    return min(1.0, math.log1p(token_count) / math.log1p(80))


def _rerank_score(query: str, hit: RetrievalHit, *, max_base_score: float) -> float:
    query_terms = content_terms(query)
    title_tag_text = " ".join([hit.title, *hit.tags])
    all_text = " ".join([hit.title, *hit.tags, hit.content])
    base_score = hit.score / max_base_score if max_base_score > 0.0 else 0.0

    title_tag_coverage = _coverage(query_terms, title_tag_text)
    content_coverage = _coverage(query_terms, hit.content)
    phrase_coverage = _phrase_coverage(query_terms, all_text)
    lexical_signal = max(title_tag_coverage, content_coverage, phrase_coverage)
    gated_base = base_score * min(1.0, lexical_signal * 2.0)

    return (
        0.35 * title_tag_coverage
        + 0.25 * content_coverage
        + 0.25 * phrase_coverage
        + 0.10 * gated_base
        + 0.05 * _length_quality(hit)
    )



class LexicalReranker:
    backend_name = "lexical"
    notes = ("fielded_lexical",)

    def rerank(self, query: str, hits: list[RetrievalHit]) -> list[RetrievalHit]:
        return rerank_hits(query, hits)


class CrossEncoderReranker:
    def __init__(
        self,
        model_name_or_path: str | Path,
        *,
        backend_name: str = "cross-encoder",
        batch_size: int = 8,
        max_length: int = 512,
        cpu_only: bool = False,
        top_n: int | None = None,
        fusion_weight: float = 1.0,
    ) -> None:
        self.backend_name = backend_name
        self.model_name_or_path = str(model_name_or_path)
        self.batch_size = batch_size
        self.max_length = max_length
        self.cpu_only = cpu_only
        self.top_n = top_n
        self.fusion_weight = fusion_weight
        self.notes = (
            f"model={self.model_name_or_path}",
            f"batch_size={batch_size}",
            f"max_length={max_length}",
            f"top_n={top_n}" if top_n else "top_n=all",
            f"fusion_weight={fusion_weight:.2f}",
        )
        self._tokenizer = None
        self._model = None
        self._device = None

    def _ensure_loaded(self) -> None:
        if self._tokenizer is not None and self._model is not None:
            return
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        from transformers.utils import logging as hf_logging
        import torch

        hf_logging.set_verbosity_error()
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name_or_path,
            local_files_only=True,
            use_fast=True,
        )
        self._model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name_or_path,
            local_files_only=True,
        )
        self._device = "cpu" if self.cpu_only or not torch.cuda.is_available() else "cuda"
        self._model.to(self._device)
        self._model.eval()

    def _document_text(self, hit: RetrievalHit) -> str:
        tag_text = " ".join(hit.tags)
        return f"{hit.title}\n{tag_text}\n{hit.content}".strip()

    def _score_hits(self, query: str, hits: list[RetrievalHit]) -> list[float]:
        if not hits:
            return []
        self._ensure_loaded()
        import torch

        assert self._tokenizer is not None
        assert self._model is not None
        assert self._device is not None

        scores: list[float] = []
        for start in range(0, len(hits), self.batch_size):
            batch = hits[start : start + self.batch_size]
            encoded = self._tokenizer(
                [query for _ in batch],
                [self._document_text(hit) for hit in batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self._device) for key, value in encoded.items()}
            with torch.no_grad():
                logits = self._model(**encoded).logits.reshape(-1)
                batch_scores = torch.sigmoid(logits).detach().cpu().tolist()
            scores.extend(float(score) for score in batch_scores)

        return scores

    def rerank(self, query: str, hits: list[RetrievalHit]) -> list[RetrievalHit]:
        if not hits:
            return []
        candidate_count = min(self.top_n or len(hits), len(hits))
        candidates = hits[:candidate_count]
        tail = hits[candidate_count:]
        scores = self._score_hits(query, candidates)
        max_raw = max((hit.evidence_score for hit in candidates), default=0.0)
        scored = []
        for index, (score, hit) in enumerate(zip(scores, candidates, strict=True)):
            original_score = hit.evidence_score
            normalized_original = original_score / max_raw if max_raw > 0.0 else original_score
            final_score = (
                self.fusion_weight * float(score)
                + (1.0 - self.fusion_weight) * float(normalized_original)
            )
            scored.append(
                (
                    final_score,
                    index,
                    replace(
                        hit,
                        score=float(final_score),
                        score_components={
                            **hit.score_components,
                            "cross_encoder_score": float(score),
                            "original_retrieval_score": float(original_score),
                            "normalized_original_retrieval_score": float(normalized_original),
                            "final_rerank_score": float(final_score),
                        },
                    ),
                )
            )
        scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        return [hit for _, _, hit in scored] + tail
