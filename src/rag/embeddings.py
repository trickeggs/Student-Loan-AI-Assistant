from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer


class TfidfCharNgramEmbedder:
    backend_name = "tfidf"

    def __init__(self) -> None:
        self.vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 4))
        self.notes: tuple[str, ...] = ()

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)

    def encode(self, texts: list[str]):
        return self.vectorizer.transform(texts)
