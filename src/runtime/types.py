from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class AgentRequest:
    query: str
    dialog_history: tuple[str, ...] = ()
    user_metadata: dict[str, Any] = field(default_factory=dict)
    debug: bool = False


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    title: str
    source: str
    score: float
    snippet: str

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["score"] = round(self.score, 4)
        return payload


@dataclass(frozen=True)
class RetrievalHit:
    chunk_id: str
    domain: str
    title: str
    source: str
    content: str
    score: float
    tags: tuple[str, ...]
    raw_score: float | None = None
    retrieval_backend: str = ""
    score_components: dict[str, float] = field(default_factory=dict)
    doc_id: str = ""
    span_ids: tuple[str, ...] = ()

    def preview(self, limit: int = 140) -> str:
        text = self.content.strip().replace("\n", " ")
        return text if len(text) <= limit else f"{text[: limit - 3]}..."

    @property
    def evidence_score(self) -> float:
        return self.raw_score if self.raw_score is not None else self.score

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "chunk_id": self.chunk_id,
            "domain": self.domain,
            "title": self.title,
            "source": self.source,
            "content": self.content,
            "score": round(self.score, 4),
            "raw_score": round(self.evidence_score, 4),
            "tags": list(self.tags),
            "retrieval_backend": self.retrieval_backend,
            "doc_id": self.doc_id,
            "span_ids": list(self.span_ids),
        }
        if self.score_components:
            payload["score_components"] = {
                key: round(value, 4) for key, value in self.score_components.items()
            }
        return payload

    def to_citation(self) -> Citation:
        return Citation(
            chunk_id=self.chunk_id,
            title=self.title,
            source=self.source,
            score=self.score,
            snippet=self.preview(),
        )


@dataclass(frozen=True)
class RouterDecision:
    domain: str
    confidence: float
    reason: str
    top2_domains: tuple[str, ...]
    raw_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "confidence": round(self.confidence, 4),
            "reason": self.reason,
            "top2_domains": list(self.top2_domains),
            "raw_scores": {key: round(value, 4) for key, value in self.raw_scores.items()},
        }


@dataclass(frozen=True)
class AgentResponse:
    domain: str
    answer: str
    citations: tuple[Citation, ...]
    needs_clarification: bool
    used_tool: str
    debug_trace: tuple[dict[str, Any], ...] = ()
    final_task_success: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "domain": self.domain,
            "answer": self.answer,
            "citations": [item.to_dict() for item in self.citations],
            "needs_clarification": self.needs_clarification,
            "used_tool": self.used_tool,
            "debug_trace": list(self.debug_trace),
            "final_task_success": self.final_task_success,
        }
