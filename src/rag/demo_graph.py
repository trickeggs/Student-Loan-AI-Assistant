"""One stage-observable retrieval graph shared by direct and tool-based search."""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import replace
from time import perf_counter
import re
from threading import RLock
from typing import TypedDict

from langgraph.graph import END, StateGraph

from src.case_resolution.policy_retrieval import PolicyEvidence, PolicyRetrievalResult
from src.rag.demo_index import BGE, MINILM, CorpusIndex, encoder, installed, rrf
from src.rag.reranker import CrossEncoderReranker, LexicalReranker, STOPWORDS
from src.runtime.demo_contracts import Retrieval
from src.runtime.query_expansion import expand_query_for_domain
from src.runtime.types import RetrievalHit

OPTIONS: ContextVar[Retrieval | None] = ContextVar("demo_retrieval", default=None)
TOPIC: ContextVar[str] = ContextVar("demo_topic", default="")


def terms(text):
    return {word for word in re.findall("[a-z0-9]+", text.lower())
            if len(word) >= 3 and word not in STOPWORDS and
            word not in {"tell", "please", "would", "could", "about", "need", "help", "does"}}


def pack(hits):
    return [dict(hit.to_dict(), rank=n) for n, hit in enumerate(hits, 1)]


class Search(TypedDict, total=False):
    domain: str
    query: str
    original: str
    options: Retrieval
    sparse: list[RetrievalHit]
    dense: list[RetrievalHit]
    candidates: list[RetrievalHit]
    scored: list[RetrievalHit]
    selected: list[RetrievalHit]
    attempts: list[dict]
    retry_query: str
    events: list[dict]


def timed(name, fn):
    def node(state):
        t = perf_counter()
        result = fn(state)
        output = {k: len(v) for k, v in result.items() if isinstance(v, list)}
        event = dict(node=name, elapsed_ms=round((perf_counter() - t) * 1000, 3),
                     query=state["query"], output=output)
        result["events"] = [*state["events"], event]
        return result
    return node


class DemoRetriever:
    data_source = "local_doc2dial_public_dataset"
    profile_id = "demo_doc2dial_staged_v1"

    def __init__(self):
        self.indexes = {}
        self.lock = RLock()
        self.encoder = None
        self.reorder = CrossEncoderReranker(MINILM, cpu_only=True, batch_size=10)
        self.checked = set()
        graph = StateGraph(Search)
        for name in ("retrieve", "fuse", "rerank", "evaluate_evidence", "repair_query"):
            graph.add_node(name, timed(name, getattr(self, name)))
        graph.set_entry_point("retrieve")
        graph.add_conditional_edges("retrieve", lambda s: "fuse" if s["options"].retrieval_mode == "hybrid" else "rerank")
        graph.add_edge("fuse", "rerank")
        graph.add_edge("rerank", "evaluate_evidence")
        graph.add_conditional_edges("evaluate_evidence", lambda s: "repair_query" if s["retry_query"] else END)
        graph.add_edge("repair_query", "retrieve")
        self.graph = graph.compile()

    def retrieve(self, state):
        opts = state["options"]
        key = (state["domain"], opts.chunk_strategy)
        if key not in self.indexes:
            self.indexes[key] = CorpusIndex(*key)
        index = self.indexes[key]
        query, mode = state["query"], opts.retrieval_mode
        sparse, dense = [], []
        if mode in ("hybrid", "bm25", "tfidf"):
            channel = "tfidf" if mode == "tfidf" else "bm25"
            sparse = index.search(channel, query, opts.sparse_top_k)
            self.checked.add(channel)
        if mode in ("hybrid", "dense"):
            if self.encoder is None:
                if not installed(BGE):
                    raise FileNotFoundError("BGE files missing")
                self.encoder = encoder("cpu")
            dense = index.search("dense", query, opts.dense_top_k, self.encoder)
            self.checked.add("dense")
        return {"sparse": sparse, "dense": dense, "candidates": (sparse or dense)[:opts.candidate_k]}

    def fuse(self, state):
        candidates = rrf(state["sparse"], state["dense"], state["options"].candidate_k)
        self.checked.add("hybrid")
        return {"candidates": candidates}

    def rerank(self, state):
        opts = state["options"]
        items = state["candidates"]
        if opts.rerank == "none":
            return {"scored": items}
        pool = items[:opts.rerank_top_n]
        if opts.rerank == "lexical":
            ranked = LexicalReranker().rerank(state["query"], pool)
        else:
            if not installed(MINILM):
                raise FileNotFoundError("MiniLM files missing")
            ranked = self.reorder.rerank(state["query"], pool)
        if ranked:
            self.checked.add(opts.rerank)
        return {"scored": ranked}

    def evaluate_evidence(self, state):
        opts = state["options"]
        neural = opts.rerank == "cross_encoder"
        threshold = opts.min_score
        if threshold is None:
            threshold = 0.01 if neural else {
                "tfidf": 0.10, "bm25": 0, "dense": 0.45, "hybrid": 0.45
            }[opts.retrieval_mode]
        selected, rejected = [], []
        q_terms = terms(state["original"])
        for hit in state["scored"]:
            score = hit.score if neural else hit.evidence_score
            overlap = q_terms & terms(hit.title + " " + hit.content + " " + " ".join(hit.tags))
            if score < threshold or (not overlap and (not neural or score < 0.5)):
                rejected.append({"id": hit.chunk_id, "reason": "below_threshold" if score < threshold else "no_topic_overlap"})
            elif len(selected) < opts.context_top_k:
                selected.append(hit)
        attempt = dict(query=state["query"], threshold=threshold,
                       threshold_metric="cross_encoder" if neural else opts.retrieval_mode,
                       sparse_results=pack(state["sparse"]), dense_results=pack(state["dense"]),
                       candidates=pack(state["candidates"]), rerank_results=pack(state["scored"]),
                       rerank_applied=opts.rerank != "none" and bool(state["scored"]),
                       rejected=rejected, selected_ids=[h.chunk_id for h in selected])
        attempts = [*state["attempts"], attempt]
        repair = ""
        if not selected and len(attempts) < opts.max_retrieval_attempts and opts.query_rewrite == "auto":
            expanded, _ = expand_query_for_domain(state["original"], state["domain"])
            if TOPIC.get() == "verification" and state["domain"] == "studentaid":
                expanded = "FAFSA verification documents for federal student aid applications"
            elif expanded == state["original"]:
                expanded = " ".join(dict.fromkeys(w for w in re.findall("[a-z0-9]+", expanded.lower())
                                                   if w in q_terms))
            if expanded.lower().strip(" ?") != state["query"].lower().strip(" ?") and len(expanded) >= 3:
                repair = expanded[:500]
        return {"selected": selected, "attempts": attempts, "retry_query": repair}

    def repair_query(self, state):
        return {"query": state["retry_query"]}

    def run(self, domain, query, opts):
        if not opts.enabled:
            raise ValueError("A disabled retriever cannot be called")
        with self.lock:
            t = perf_counter()
            result = self.graph.invoke(Search(query=query, original=query, domain=domain,
                                              options=opts, attempts=[], events=[]))
            selected = tuple(PolicyEvidence.from_hit(hit) for hit in result["selected"])
            trace = dict(graph="doc2dial_retrieval", domain=domain, options=opts.model_dump(),
                         embedding=BGE.name if opts.retrieval_mode in ("dense", "hybrid") else None,
                         reranker=MINILM.name if opts.rerank == "cross_encoder" else opts.rerank,
                         events=result["events"], original_query=query, final_query=result["query"],
                         attempts=result["attempts"], elapsed_ms=round((perf_counter() - t) * 1000, 3))
            return PolicyRetrievalResult(evidence=selected, original_query=query, retrieval_query=result["query"],
                status="supported_candidates" if selected else "insufficient_evidence",
                attempts=tuple({"query": a["query"], "selected_ids": a["selected_ids"]} for a in result["attempts"]),
                trace=(trace,))

    def search(self, *, domain, query, top_k, dialog_history=()):
        opts = OPTIONS.get()
        if opts is None:
            # Preserve the original /v1/policy/search endpoint's top_k semantics.
            opts = Retrieval(retrieval_mode="tfidf", rerank="none",
                query_rewrite="off", context_top_k=min(5, top_k))
            if top_k > 5:
                opts = opts.model_copy(update={"context_top_k": top_k})
        return self.run(domain, query, opts)

    def has_evidence(self, evidence_id):
        return any(index.contains(evidence_id) for index in self.indexes.values())
