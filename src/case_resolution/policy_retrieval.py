from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
from typing import Any, Mapping, Protocol, Sequence

from src.runtime.types import RetrievalHit


@dataclass(frozen=True)
class PolicyEvidence:
    evidence_id: str
    domain: str
    title: str
    source_uri: str
    content: str
    content_sha256: str
    score: float
    raw_score: float
    retrieval_backend: str
    doc_id: str = ""
    span_ids: tuple[str, ...] = ()

    @classmethod
    def from_hit(cls, hit: RetrievalHit) -> "PolicyEvidence":
        return cls(
            evidence_id=hit.chunk_id,
            domain=hit.domain,
            title=hit.title,
            source_uri=hit.source,
            content=hit.content,
            content_sha256=sha256(hit.content.encode("utf-8")).hexdigest(),
            score=max(0.0, min(1.0, float(hit.score))),
            raw_score=float(hit.evidence_score),
            retrieval_backend=hit.retrieval_backend,
            doc_id=hit.doc_id,
            span_ids=tuple(hit.span_ids),
        )

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["span_ids"] = list(self.span_ids)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "PolicyEvidence":
        content = str(payload["content"])
        return cls(
            evidence_id=str(payload["evidence_id"]),
            domain=str(payload["domain"]),
            title=str(payload["title"]),
            source_uri=str(payload["source_uri"]),
            content=content,
            content_sha256=str(
                payload.get("content_sha256")
                or sha256(content.encode("utf-8")).hexdigest()
            ),
            score=max(0.0, min(1.0, float(payload["score"]))),
            raw_score=float(payload.get("raw_score", payload["score"])),
            retrieval_backend=str(payload.get("retrieval_backend", "")),
            doc_id=str(payload.get("doc_id", "")),
            span_ids=tuple(str(item) for item in payload.get("span_ids", ())),
        )

    def to_hit(self) -> RetrievalHit:
        return RetrievalHit(
            chunk_id=self.evidence_id,
            domain=self.domain,
            title=self.title,
            source=self.source_uri,
            content=self.content,
            score=self.score,
            raw_score=self.raw_score,
            tags=(),
            retrieval_backend=self.retrieval_backend,
            doc_id=self.doc_id,
            span_ids=self.span_ids,
        )


class PolicyRetriever(Protocol):
    profile_id: str
    data_source: str

    def search(
        self,
        *,
        domain: str,
        query: str,
        top_k: int,
        dialog_history: tuple[str, ...] = (),
    ) -> "PolicyRetrievalResult": ...

    def has_evidence(self, evidence_id: str) -> bool: ...


@dataclass(frozen=True)
class PolicyRetrievalResult(Sequence[PolicyEvidence]):
    evidence: tuple[PolicyEvidence, ...]
    original_query: str
    retrieval_query: str
    status: str
    attempts: tuple[Mapping[str, Any], ...] = ()
    trace: tuple[Mapping[str, Any], ...] = ()

    def __len__(self) -> int:
        return len(self.evidence)

    def __getitem__(self, index: int) -> PolicyEvidence:
        return self.evidence[index]
