"""Instrument the existing HTTP simulator, retaining its ACL and request IDs."""
from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse
from pydantic import ValidationError

from src.case_resolution.service import create_app
from src.rag.demo_graph import DemoRetriever, OPTIONS, TOPIC
from src.rag.demo_index import BGE, MINILM, installed, STRATEGIES
from src.runtime.demo_contracts import Retrieval
from pathlib import Path


def make_service(db_path: Path):
    policy = DemoRetriever()
    service = create_app(db_path=db_path, policy_retriever=policy)

    @service.middleware("http")
    async def scope(request: Request, call_next):
        raw = request.headers.get("x-demo-retrieval")
        if not raw or request.url.path != "/v1/policy/search":
            return await call_next(request)
        try:
            settings = Retrieval.model_validate_json(raw)
        except ValidationError:
            return JSONResponse({"detail": "invalid retrieval settings"}, 422)
        if not settings.enabled:
            return JSONResponse({"detail": "RAG is disabled"}, 409)
        token = OPTIONS.set(settings)
        topic = TOPIC.set(request.headers.get("X-Demo-Topic", ""))
        try:
            return await call_next(request)
        finally:
            TOPIC.reset(topic)
            OPTIONS.reset(token)

    @service.get("/v1/demo/assets")
    def assets():
        return {"bge": installed(BGE), "minilm": installed(MINILM),
                "verified": sorted(policy.checked), "chunk_strategies": STRATEGIES,
                "simulation": True}

    return service
