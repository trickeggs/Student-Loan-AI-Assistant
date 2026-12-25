"""English local demo API. No caller-controlled paths or internal tool payloads."""
from pathlib import Path
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]
DOMAINS = ("studentaid",)
ACTOR = {"user_id": "user-001", "session_id": "session-001"}


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True, allow_inf_nan=False)


class Retrieval(Contract):
    enabled: bool = True
    retrieval_mode: Literal["tfidf", "bm25", "dense", "hybrid"] = "hybrid"
    chunk_strategy: Literal["section_small", "section_medium", "span_atomic"] = "section_small"
    sparse_top_k: int = Field(default=20, ge=1, le=60)
    dense_top_k: int = Field(default=20, ge=1, le=60)
    candidate_k: int = Field(default=20, ge=1, le=40)
    rerank: Literal["none", "lexical", "cross_encoder"] = "cross_encoder"
    rerank_top_n: int = Field(default=10, ge=1, le=40)
    context_top_k: int = Field(default=3, ge=1, le=5)
    min_score: float | None = Field(default=None, ge=0, le=1)
    query_rewrite: Literal["auto", "off"] = "auto"
    max_retrieval_attempts: int = Field(default=2, ge=1, le=2)

    @model_validator(mode="after")
    def valid_limits(self):
        if self.enabled and self.context_top_k > self.candidate_k:
            raise ValueError("context_top_k exceeds candidate_k")
        if self.enabled and self.rerank != "none" and self.context_top_k > self.rerank_top_n:
            raise ValueError("context_top_k exceeds rerank_top_n")
        return self


class Model(Contract):
    version: Literal["base"] = "base"
    max_new_tokens: int = Field(default=256, ge=32, le=512)


class Agent(Contract):
    enabled: bool = True
    execution_mode: Literal["auto", "workflow", "react", "plan_execute"] = "auto"
    allow_ticket_draft: bool = False


class Review(Contract):
    enabled: bool = True


class Question(Contract):
    """Only user-authored text and a retry key cross the loan page boundary."""
    client_request_id: str = Field(min_length=1, max_length=100, pattern=r"^[A-Za-z0-9_.:-]+$")
    query: str = Field(min_length=2, max_length=1200)


class LoanQuestion(Question):
    """Only the previous response ID can link two turns. Never accept client-side memory."""
    reply_to: str | None = Field(default=None, pattern=r"^demo-[a-f0-9]{32}$")

    @model_validator(mode="after")
    def simulated_data_only(self):
        if re.search(r"\b\d{3}-\d{2}-\d{4}\b|\b(?:\d[ -]?){10,18}\d\b|[\w.+-]+@[\w.-]+\.[a-z]{2,}", self.query, re.I):
            raise ValueError("Use simulated identifiers only.")
        return self


class Request(Question):
    domain: Literal["auto", "studentaid"] = "auto"
    model: Model = Field(default_factory=Model)
    rag: Retrieval = Field(default_factory=Retrieval)
    agent: Agent = Field(default_factory=Agent)
    review: Review = Field(default_factory=Review)


class StudentLoanRequest(Request, LoanQuestion):
    """A server-selected product scope, independent of example choice or order."""
    surface: Literal["student_loans"] = "student_loans"
    domain: Literal["studentaid"] = "studentaid"


class Compare(Contract):
    request: Request
    axis: Literal["execution"]


class Confirm(Contract):
    confirmation_request_id: str = Field(pattern=r"^[a-zA-Z0-9_.:-]{1,120}$")
    payload_sha256: str = Field(pattern="^[0-9a-f]{64}$")
