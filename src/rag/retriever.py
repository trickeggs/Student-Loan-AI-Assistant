from __future__ import annotations

import math
import re
from collections import Counter


TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)?|[\u4e00-\u9fff]", re.IGNORECASE)


def _tokenize(text: str) -> list[str]:
    return [match.group(0).lower() for match in TOKEN_PATTERN.finditer(text)]


class Bm25Index:
    def __init__(self, texts: list[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.doc_tokens = [_tokenize(text) for text in texts]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avg_doc_length = sum(self.doc_lengths) / len(self.doc_lengths) if self.doc_lengths else 0.0
        self.term_frequencies = [Counter(tokens) for tokens in self.doc_tokens]
        doc_frequencies: Counter[str] = Counter()
        for frequencies in self.term_frequencies:
            doc_frequencies.update(frequencies.keys())
        total_docs = len(self.doc_tokens)
        self.idf = {
            term: math.log(1.0 + (total_docs - frequency + 0.5) / (frequency + 0.5))
            for term, frequency in doc_frequencies.items()
        }

    def score(self, query: str) -> list[float]:
        query_terms = _tokenize(query)
        if not query_terms or not self.doc_tokens:
            return [0.0 for _ in self.doc_tokens]

        scores: list[float] = []
        for frequencies, doc_length in zip(self.term_frequencies, self.doc_lengths, strict=True):
            score = 0.0
            for term in query_terms:
                frequency = frequencies.get(term, 0)
                if not frequency:
                    continue
                denominator = frequency + self.k1 * (
                    1.0 - self.b + self.b * doc_length / (self.avg_doc_length or 1.0)
                )
                score += self.idf.get(term, 0.0) * (frequency * (self.k1 + 1.0)) / denominator
            scores.append(score)
        return scores
