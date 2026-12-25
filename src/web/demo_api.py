"""Local student loan UI and read-only execution comparison."""
from __future__ import annotations

from hashlib import sha256
from fastapi import APIRouter, Depends, Header, HTTPException
from pydantic import ValidationError
import httpx
from typing import Literal

from src.case_resolution.runtime import RuntimeExecutionError
from src.case_resolution.workflow import WriteExecutionError
from src.runtime.demo_contracts import (
    ACTOR, Compare, Confirm, LoanQuestion, Request, StudentLoanRequest,
)
from src.web.demo_jobs import Conflict, Jobs


def actor(x_user_id: str = Header(...), x_session_id: str = Header(...)):
    if (x_user_id, x_session_id) != (ACTOR["user_id"], ACTOR["session_id"]):
        raise HTTPException(403, "Incorrect simulator identity or session.")


def variants(settings: Compare):
    query = settings.request
    if query.agent.allow_ticket_draft or "ticket" in query.query.lower():
        raise Conflict("Comparison is read-only. Remove the ticket request.")
    if not query.agent.enabled:
        raise Conflict("Enable the simulated Agent to compare execution modes.")
    if not query.rag.enabled or not query.review.enabled:
        raise Conflict("The comparison needs policy retrieval and review.")
    group_id = sha256(query.client_request_id.encode()).hexdigest()
    for i, value in enumerate(("workflow", "react", "plan_execute")):
        payload = query.model_dump()
        payload["client_request_id"] = f"compare-{group_id}:{settings.axis}:{i}"
        payload["agent"]["execution_mode"] = value
        yield str(value), Request(**payload)


def demo_router(jobs: Jobs):
    router = APIRouter(prefix="/api/demo")
    private = APIRouter(dependencies=[Depends(actor)])

    def get(rid):
        try:
            return jobs.read(rid)
        except KeyError:
            raise HTTPException(404, "Run not found")

    def assets():
        try:
            with httpx.Client(trust_env=False, timeout=5) as client:
                r = client.get(jobs.core.base_url + "/v1/demo/assets")
                r.raise_for_status()
                return r.json()
        except (httpx.HTTPError, ValueError):
            return {}

    @router.get("/health")
    def health():
        downstream = assets()
        info = jobs.core.model.available()
        return {"status": "ok" if downstream.get("bge") and downstream.get("minilm") and info["models"][0]["files_present"] else "degraded",
                "graph": "langgraph", "business_service": bool(downstream),
                "model_verified": info["models"][0]["verified"], "model_worker": info["worker_pid"],
                "versions_verified": [m["version"] for m in info["models"] if m["verified"]],
                "versions_missing": [m["version"] for m in info["models"] if not m["files_present"]],
                "retrieval_missing": [s for s in ("bge","minilm") if not downstream.get(s)],
                "retrieval_verified": downstream.get("verified", []), "simulated": True}

    def submit(body: Request):
        try:
            return jobs.submit(body)
        except Conflict as exc:
            raise HTTPException(409, str(exc))

    @private.post("/loans", status_code=202)
    def submit_loan_question(body: LoanQuestion):
        return submit(StudentLoanRequest(**body.model_dump()))

    @private.get("/loans")
    def loan_history():
        return {"items": jobs.loan_history()}

    @private.get("/loans/{rid}")
    def loan_thread(rid: str):
        try:
            return jobs.loan_thread(rid)
        except KeyError:
            raise HTTPException(404, "Conversation not found")

    @private.post("/compare", status_code=202)
    def compare(body: Compare):
        try:
            options = list(variants(body))
            submitted = jobs.submit_group([spec for _,spec in options])
            return {"axis": body.axis, "runs": [dict(label=label, **item)
                    for (label,_),item in zip(options,submitted)]}
        except ValidationError as exc:
            raise HTTPException(422, exc.errors()[0]["msg"])
        except Conflict as exc:
            raise HTTPException(409, str(exc))

    @private.get("/runs/{rid}")
    def read_run(rid: str):
        return get(rid)

    def decision(rid, payload):
        try:
            return jobs.decide(rid, payload)
        except KeyError:
            raise HTTPException(404, "Run not found")
        except (Conflict, RuntimeExecutionError) as exc:
            raise HTTPException(409, str(exc))
        except WriteExecutionError as exc:
            raise HTTPException(503, str(exc))

    @private.post("/runs/{rid}/confirm")
    def confirm(rid: str, body: Confirm):
        return decision(rid, body)

    @private.post("/runs/{rid}/cancel")
    def cancel(rid: str):
        return decision(rid, None)

    @private.post("/runs/{rid}/{action}")
    def set_draft_attention(rid: str, action: Literal["pause", "resume"]):
        try:
            return jobs.park(rid, action == "pause")
        except KeyError:
            raise HTTPException(404, "Run not found")
        except Conflict as exc:
            raise HTTPException(409, str(exc))

    router.include_router(private)
    return router
