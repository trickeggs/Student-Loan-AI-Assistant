from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager, closing
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from threading import Lock
import time
from typing import Any, Iterator, Literal, Mapping
from uuid import uuid4

from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field

from .policy_retrieval import PolicyRetriever


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SEED_PATH = PROJECT_ROOT / "data" / "case_resolution" / "seed_v1.json"


def _canonical_json_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


def _content_sha256(content: str) -> str:
    return sha256(content.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RequestContext:
    request_id: str
    user_id: str
    session_id: str


class PolicySearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    domain: Literal["studentaid"]
    query: str = Field(min_length=2, max_length=500)
    top_k: int = Field(default=3, ge=1, le=20)
    dialog_history: list[str] = Field(default_factory=list, max_length=20)


class RequiredDocumentsRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=3, max_length=80)
    status_code: str = Field(min_length=3, max_length=80)
    evidence_ids: list[str] = Field(min_length=1, max_length=20)


class ChecklistValidationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=3, max_length=80)
    candidate_document_ids: list[str] = Field(max_length=50)
    required_document_ids: list[str] = Field(min_length=1, max_length=50)
    evidence_ids: list[str] = Field(min_length=1, max_length=20)


class SupportTicketPayload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    case_id: str = Field(min_length=3, max_length=80)
    summary: str = Field(min_length=3, max_length=1000)
    open_external_issues: list[str] = Field(min_length=1, max_length=20)


class ConfirmationCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    payload: SupportTicketPayload
    ttl_seconds: int = Field(default=300, ge=30, le=900)


class CaseResolutionStore:
    def __init__(self, db_path: Path, seed_path: Path) -> None:
        self.db_path = Path(db_path)
        self.seed_path = Path(seed_path)
        self._init_lock = Lock()
        self._initialized = False

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=3.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def initialize(self) -> None:
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            seed = json.loads(self.seed_path.read_text(encoding="utf-8"))
            with closing(self._connect()) as connection, connection:
                connection.executescript(
                    """
                    CREATE TABLE IF NOT EXISTS users (
                        user_id TEXT PRIMARY KEY,
                        roles_json TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS sessions (
                        session_id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL,
                        active INTEGER NOT NULL,
                        FOREIGN KEY(user_id) REFERENCES users(user_id)
                    );
                    CREATE TABLE IF NOT EXISTS applications (
                        application_id TEXT PRIMARY KEY,
                        user_id TEXT NOT NULL,
                        status_code TEXT NOT NULL,
                        missing_document_ids_json TEXT NOT NULL,
                        FOREIGN KEY(user_id) REFERENCES users(user_id)
                    );
                    CREATE TABLE IF NOT EXISTS loans (
                        account_last4 TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        payment_status_code TEXT NOT NULL,
                        servicer_message TEXT NOT NULL,
                        PRIMARY KEY(account_last4, user_id),
                        FOREIGN KEY(user_id) REFERENCES users(user_id)
                    );
                    CREATE TABLE IF NOT EXISTS policies (
                        evidence_id TEXT PRIMARY KEY,
                        title TEXT NOT NULL,
                        source_uri TEXT NOT NULL,
                        content TEXT NOT NULL,
                        tags_json TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS document_rules (
                        status_code TEXT NOT NULL,
                        document_id TEXT NOT NULL,
                        label TEXT NOT NULL,
                        evidence_id TEXT NOT NULL,
                        PRIMARY KEY(status_code, document_id),
                        FOREIGN KEY(evidence_id) REFERENCES policies(evidence_id)
                    );
                    CREATE TABLE IF NOT EXISTS request_log (
                        request_id TEXT PRIMARY KEY,
                        operation TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        created_at_ms INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS confirmations (
                        confirmation_id TEXT PRIMARY KEY,
                        case_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        payload_sha256 TEXT NOT NULL,
                        issued_at_ms INTEGER NOT NULL,
                        expires_at_ms INTEGER NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS support_tickets (
                        ticket_id TEXT PRIMARY KEY,
                        case_id TEXT NOT NULL,
                        user_id TEXT NOT NULL,
                        session_id TEXT NOT NULL,
                        summary TEXT NOT NULL,
                        open_external_issues_json TEXT NOT NULL,
                        confirmation_id TEXT NOT NULL UNIQUE,
                        payload_sha256 TEXT NOT NULL,
                        idempotency_key TEXT NOT NULL UNIQUE,
                        created_at_ms INTEGER NOT NULL,
                        FOREIGN KEY(confirmation_id) REFERENCES confirmations(confirmation_id)
                    );
                    """
                )
                connection.executemany(
                    "INSERT OR IGNORE INTO users(user_id, roles_json) VALUES (?, ?)",
                    [
                        (item["user_id"], json.dumps(item["roles"], ensure_ascii=False))
                        for item in seed["users"]
                    ],
                )
                connection.executemany(
                    "INSERT OR IGNORE INTO sessions(session_id, user_id, active) VALUES (?, ?, ?)",
                    [
                        (item["session_id"], item["user_id"], int(item["active"]))
                        for item in seed["sessions"]
                    ],
                )
                connection.executemany(
                    """
                    INSERT OR IGNORE INTO applications(
                        application_id, user_id, status_code, missing_document_ids_json
                    ) VALUES (?, ?, ?, ?)
                    """,
                    [
                        (
                            item["application_id"],
                            item["user_id"],
                            item["status_code"],
                            json.dumps(item["missing_document_ids"], ensure_ascii=False),
                        )
                        for item in seed["applications"]
                    ],
                )
                connection.executemany(
                    """
                    INSERT OR IGNORE INTO loans(
                        account_last4, user_id, payment_status_code, servicer_message
                    ) VALUES (?, ?, ?, ?)
                    """,
                    [
                        (
                            item["account_last4"],
                            item["user_id"],
                            item["payment_status_code"],
                            item["servicer_message"],
                        )
                        for item in seed["loans"]
                    ],
                )
                connection.executemany(
                    """
                    INSERT OR IGNORE INTO policies(
                        evidence_id, title, source_uri, content, tags_json
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            item["evidence_id"],
                            item["title"],
                            item["source_uri"],
                            item["content"],
                            json.dumps(item["tags"], ensure_ascii=False),
                        )
                        for item in seed["policies"]
                    ],
                )
                connection.executemany(
                    """
                    INSERT OR IGNORE INTO document_rules(
                        status_code, document_id, label, evidence_id
                    ) VALUES (?, ?, ?, ?)
                    """,
                    [
                        (
                            item["status_code"],
                            item["document_id"],
                            item["label"],
                            item["evidence_id"],
                        )
                        for item in seed["document_rules"]
                    ],
                )
            self._initialized = True

    def authenticate(self, context: RequestContext) -> tuple[bool, str]:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT user_id, active FROM sessions WHERE session_id = ?",
                (context.session_id,),
            ).fetchone()
        if row is None:
            return False, "session_not_found"
        if not bool(row["active"]):
            return False, "session_inactive"
        if row["user_id"] != context.user_id:
            return False, "acl_denied"
        return True, ""

    def claim_request(self, operation: str, context: RequestContext, now_ms: int) -> bool:
        try:
            with closing(self._connect()) as connection, connection:
                connection.execute(
                    """
                    INSERT INTO request_log(
                        request_id, operation, user_id, session_id, created_at_ms
                    ) VALUES (?, ?, ?, ?, ?)
                    """,
                    (
                        context.request_id,
                        operation,
                        context.user_id,
                        context.session_id,
                        now_ms,
                    ),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def get_application(self, application_id: str, user_id: str) -> sqlite3.Row | None:
        with closing(self._connect()) as connection:
            return connection.execute(
                """
                SELECT application_id, user_id, status_code, missing_document_ids_json
                FROM applications WHERE application_id = ? AND user_id = ?
                """,
                (application_id.upper(), user_id),
            ).fetchone()

    def application_exists(self, application_id: str) -> bool:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT 1 FROM applications WHERE application_id = ?",
                (application_id.upper(),),
            ).fetchone()
        return row is not None

    def get_loan(self, account_last4: str, user_id: str) -> sqlite3.Row | None:
        with closing(self._connect()) as connection:
            return connection.execute(
                """
                SELECT account_last4, user_id, payment_status_code, servicer_message
                FROM loans WHERE account_last4 = ? AND user_id = ?
                """,
                (account_last4, user_id),
            ).fetchone()

    def loan_exists(self, account_last4: str) -> bool:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT 1 FROM loans WHERE account_last4 = ?",
                (account_last4,),
            ).fetchone()
        return row is not None

    def search_policies(self, query: str, top_k: int) -> list[dict[str, Any]]:
        query_terms = {term.lower() for term in query.replace("-", " ").split() if term}
        with closing(self._connect()) as connection:
            rows = connection.execute(
                "SELECT evidence_id, title, source_uri, content, tags_json FROM policies"
            ).fetchall()
        scored: list[tuple[float, dict[str, Any]]] = []
        for row in rows:
            tags = json.loads(row["tags_json"])
            haystack_terms = {
                term.lower()
                for term in f'{row["title"]} {row["content"]} {" ".join(tags)}'
                .replace("-", " ")
                .split()
            }
            overlap = len(query_terms & haystack_terms)
            score = overlap / max(1, len(query_terms))
            if overlap:
                scored.append(
                    (
                        score,
                        {
                            "evidence_id": row["evidence_id"],
                            "title": row["title"],
                            "source_uri": row["source_uri"],
                            "content": row["content"],
                            "content_sha256": _content_sha256(row["content"]),
                            "score": round(score, 6),
                        },
                    )
                )
        scored.sort(key=lambda item: (-item[0], item[1]["evidence_id"]))
        return [item[1] for item in scored[:top_k]]

    def policy_evidence(self, evidence_ids: set[str]) -> list[dict[str, Any]]:
        if not evidence_ids:
            return []
        placeholders = ",".join("?" for _ in evidence_ids)
        with closing(self._connect()) as connection:
            rows = connection.execute(
                f"""
                SELECT evidence_id, title, source_uri, content
                FROM policies WHERE evidence_id IN ({placeholders})
                ORDER BY evidence_id
                """,
                tuple(sorted(evidence_ids)),
            ).fetchall()
        return [
            {
                "evidence_id": row["evidence_id"],
                "domain": "studentaid",
                "title": row["title"],
                "source_uri": row["source_uri"],
                "content": row["content"],
                "content_sha256": _content_sha256(row["content"]),
                "score": 1.0,
                "raw_score": 1.0,
                "retrieval_backend": "local_simulated_document_rules",
                "doc_id": "",
                "span_ids": [],
            }
            for row in rows
        ]

    def required_documents(self, status_code: str) -> list[dict[str, str]]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT document_id, label, evidence_id FROM document_rules
                WHERE status_code = ? ORDER BY document_id
                """,
                (status_code,),
            ).fetchall()
        return [dict(row) for row in rows]

    def evidence_exists(self, evidence_id: str) -> bool:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT 1 FROM policies WHERE evidence_id = ?",
                (evidence_id,),
            ).fetchone()
        return row is not None

    def create_confirmation(
        self,
        *,
        context: RequestContext,
        payload: Mapping[str, Any],
        ttl_seconds: int,
        now_ms: int,
    ) -> dict[str, Any]:
        confirmation_id = f"confirm-{uuid4().hex}"
        payload_sha256 = _canonical_json_sha256(payload)
        expires_at_ms = now_ms + ttl_seconds * 1000
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                INSERT INTO confirmations(
                    confirmation_id, case_id, user_id, session_id, payload_sha256,
                    issued_at_ms, expires_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    confirmation_id,
                    payload["case_id"],
                    context.user_id,
                    context.session_id,
                    payload_sha256,
                    now_ms,
                    expires_at_ms,
                ),
            )
        return {
            "confirmation_id": confirmation_id,
            "case_id": payload["case_id"],
            "user_id": context.user_id,
            "session_id": context.session_id,
            "payload_sha256": payload_sha256,
            "issued_at_ms": now_ms,
            "expires_at_ms": expires_at_ms,
        }

    def create_support_ticket(
        self,
        *,
        context: RequestContext,
        payload: Mapping[str, Any],
        confirmation_id: str,
        idempotency_key: str,
        now_ms: int,
    ) -> tuple[dict[str, Any] | None, str]:
        payload_sha256 = _canonical_json_sha256(payload)
        with closing(self._connect()) as connection, connection:
            existing = connection.execute(
                """
                SELECT ticket_id, case_id, user_id, session_id, confirmation_id,
                       payload_sha256, created_at_ms
                FROM support_tickets WHERE idempotency_key = ?
                """,
                (idempotency_key,),
            ).fetchone()
            if existing is not None:
                if (
                    existing["user_id"] != context.user_id
                    or existing["session_id"] != context.session_id
                ):
                    return None, "idempotency_actor_mismatch"
                if (
                    existing["payload_sha256"] != payload_sha256
                    or existing["confirmation_id"] != confirmation_id
                ):
                    return None, "idempotency_conflict"
                return (
                    {
                        "ticket_id": existing["ticket_id"],
                        "case_id": existing["case_id"],
                        "confirmation_id": existing["confirmation_id"],
                        "payload_sha256": existing["payload_sha256"],
                        "idempotent_replay": True,
                        "created_at_ms": existing["created_at_ms"],
                    },
                    "",
                )

            confirmation = connection.execute(
                """
                SELECT case_id, user_id, session_id, payload_sha256,
                       issued_at_ms, expires_at_ms
                FROM confirmations WHERE confirmation_id = ?
                """,
                (confirmation_id,),
            ).fetchone()
            if confirmation is None:
                return None, "confirmation_not_found"
            if (
                confirmation["user_id"] != context.user_id
                or confirmation["session_id"] != context.session_id
            ):
                return None, "confirmation_actor_mismatch"
            if confirmation["case_id"] != payload["case_id"]:
                return None, "confirmation_case_mismatch"
            if confirmation["payload_sha256"] != payload_sha256:
                return None, "confirmation_payload_mismatch"
            if now_ms < confirmation["issued_at_ms"]:
                return None, "confirmation_not_yet_valid"
            if now_ms > confirmation["expires_at_ms"]:
                return None, "confirmation_expired"

            confirmation_ticket = connection.execute(
                """
                SELECT ticket_id, idempotency_key, payload_sha256, created_at_ms
                FROM support_tickets WHERE confirmation_id = ?
                """,
                (confirmation_id,),
            ).fetchone()
            if confirmation_ticket is not None:
                return None, "confirmation_already_used"

            ticket_id = f"ticket-{uuid4().hex}"
            connection.execute(
                """
                INSERT INTO support_tickets(
                    ticket_id, case_id, user_id, session_id, summary,
                    open_external_issues_json, confirmation_id, payload_sha256,
                    idempotency_key, created_at_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    ticket_id,
                    payload["case_id"],
                    context.user_id,
                    context.session_id,
                    payload["summary"],
                    json.dumps(payload["open_external_issues"], ensure_ascii=False),
                    confirmation_id,
                    payload_sha256,
                    idempotency_key,
                    now_ms,
                ),
            )
        return (
            {
                "ticket_id": ticket_id,
                "case_id": payload["case_id"],
                "confirmation_id": confirmation_id,
                "payload_sha256": payload_sha256,
                "idempotent_replay": False,
                "created_at_ms": now_ms,
            },
            "",
        )


def _request_context(
    x_request_id: str = Header(alias="X-Request-ID", min_length=3, max_length=128),
    x_user_id: str = Header(alias="X-User-ID", min_length=3, max_length=128),
    x_session_id: str = Header(alias="X-Session-ID", min_length=3, max_length=128),
) -> RequestContext:
    return RequestContext(
        request_id=x_request_id.strip(),
        user_id=x_user_id.strip(),
        session_id=x_session_id.strip(),
    )


def _raise_error(
    *,
    status_code: int,
    code: str,
    message: str,
    request_id: str,
    retryable: bool = False,
) -> None:
    raise HTTPException(
        status_code=status_code,
        detail={
            "code": code,
            "message": message,
            "request_id": request_id,
            "retryable": retryable,
        },
    )


def create_app(
    *,
    db_path: Path,
    seed_path: Path | None = None,
    allow_fault_injection: bool = False,
    timeout_delay_seconds: float = 0.2,
    clock_ms: Any | None = None,
    policy_retriever: PolicyRetriever,
) -> FastAPI:
    store = CaseResolutionStore(
        db_path=db_path,
        seed_path=seed_path or DEFAULT_SEED_PATH,
    )
    now_ms = clock_ms or (lambda: int(time.time() * 1000))
    active_policy_retriever = policy_retriever

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> Iterator[None]:
        store.initialize()
        yield

    service = FastAPI(
        title="Student Loan Simulator",
        version="1.0.0",
        lifespan=lifespan,
    )
    service.state.store = store
    service.state.service_level = "local_simulated_business_service"
    service.state.policy_retriever = active_policy_retriever
    service.state.policy_data_source = active_policy_retriever.data_source

    def prepare(operation: str, context: RequestContext) -> None:
        authenticated, auth_error = store.authenticate(context)
        if not authenticated:
            _raise_error(
                status_code=403,
                code=auth_error,
                message="The user/session context is not authorized.",
                request_id=context.request_id,
            )
        if not store.claim_request(operation, context, now_ms()):
            _raise_error(
                status_code=409,
                code="duplicate_request_id",
                message="The request ID has already been used.",
                request_id=context.request_id,
            )

    async def inject_fault(
        operation: str,
        fault_mode: str,
        context: RequestContext,
    ) -> Response | None:
        del operation
        mode = fault_mode.strip().lower()
        if not mode or mode == "success":
            return None
        if not allow_fault_injection:
            _raise_error(
                status_code=400,
                code="fault_injection_disabled",
                message="Fault injection is disabled for this service instance.",
                request_id=context.request_id,
            )
        if mode == "timeout":
            await asyncio.sleep(timeout_delay_seconds)
            return JSONResponse(
                status_code=504,
                content={
                    "detail": {
                        "code": "timeout",
                        "message": "Injected upstream timeout.",
                        "request_id": context.request_id,
                        "retryable": True,
                    }
                },
            )
        if mode == "429":
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": "0"},
                content={
                    "detail": {
                        "code": "rate_limited",
                        "message": "Injected rate limit.",
                        "request_id": context.request_id,
                        "retryable": True,
                    }
                },
            )
        if mode == "5xx":
            return JSONResponse(
                status_code=503,
                content={
                    "detail": {
                        "code": "upstream_unavailable",
                        "message": "Injected transient server failure.",
                        "request_id": context.request_id,
                        "retryable": True,
                    }
                },
            )
        if mode == "invalid_json":
            return Response(
                status_code=200,
                content="{this-is-not-json",
                media_type="application/json",
            )
        if mode == "schema_mismatch":
            return JSONResponse(
                status_code=200,
                content={"request_id": context.request_id, "unexpected": True},
            )
        _raise_error(
            status_code=400,
            code="unknown_fault_mode",
            message=f"Unsupported fault mode: {mode}",
            request_id=context.request_id,
        )
        return None

    @service.get("/health")
    def health() -> dict[str, str]:
        return {
            "status": "ok",
            "service_level": "local_simulated_business_service",
        }

    @service.get("/v1/applications/{application_id}", response_model=None)
    async def application_status(
        application_id: str,
        context: RequestContext = Depends(_request_context),
        x_fault_mode: str = Header(default="", alias="X-Fault-Mode"),
    ) -> Response | dict[str, Any]:
        prepare("application_status", context)
        fault = await inject_fault("application_status", x_fault_mode, context)
        if fault is not None:
            return fault
        row = store.get_application(application_id, context.user_id)
        if row is None:
            code = "acl_denied" if store.application_exists(application_id) else "not_found"
            _raise_error(
                status_code=403 if code == "acl_denied" else 404,
                code=code,
                message="Application is not available to this user.",
                request_id=context.request_id,
            )
        return {
            "request_id": context.request_id,
            "application_id": row["application_id"],
            "status_code": row["status_code"],
            "missing_document_ids": json.loads(row["missing_document_ids_json"]),
            "data_source": "local_simulated_sqlite",
        }

    @service.get("/v1/loans/{account_last4}", response_model=None)
    async def loan_status(
        account_last4: str,
        context: RequestContext = Depends(_request_context),
        x_fault_mode: str = Header(default="", alias="X-Fault-Mode"),
    ) -> Response | dict[str, Any]:
        prepare("loan_status", context)
        fault = await inject_fault("loan_status", x_fault_mode, context)
        if fault is not None:
            return fault
        row = store.get_loan(account_last4, context.user_id)
        if row is None:
            code = "acl_denied" if store.loan_exists(account_last4) else "not_found"
            _raise_error(
                status_code=403 if code == "acl_denied" else 404,
                code=code,
                message="Loan account is not available to this user.",
                request_id=context.request_id,
            )
        return {
            "request_id": context.request_id,
            "account_last4": row["account_last4"],
            "payment_status_code": row["payment_status_code"],
            "servicer_message": row["servicer_message"],
            "data_source": "local_simulated_sqlite",
        }

    @service.post("/v1/policy/search", response_model=None)
    async def policy_search(
        request: PolicySearchRequest,
        context: RequestContext = Depends(_request_context),
        x_fault_mode: str = Header(default="", alias="X-Fault-Mode"),
    ) -> Response | dict[str, Any]:
        prepare("policy_search", context)
        fault = await inject_fault("policy_search", x_fault_mode, context)
        if fault is not None:
            return fault
        retrieval = active_policy_retriever.search(
            domain=request.domain,
            query=request.query,
            top_k=request.top_k,
            dialog_history=tuple(request.dialog_history),
        )
        evidence = [item.to_dict() for item in retrieval]
        return {
            "request_id": context.request_id,
            "domain": request.domain,
            "query": request.query,
            "evidence": evidence,
            "evidence_ids": [item["evidence_id"] for item in evidence],
            "retrieval_profile": active_policy_retriever.profile_id,
            "retrieval_query": retrieval.retrieval_query,
            "retrieval_status": retrieval.status,
            "retrieval_attempts": [dict(item) for item in retrieval.attempts],
            "retrieval_trace": [dict(item) for item in retrieval.trace],
            "data_source": active_policy_retriever.data_source,
        }

    @service.post("/v1/cases/required-documents", response_model=None)
    async def required_documents(
        request: RequiredDocumentsRequest,
        context: RequestContext = Depends(_request_context),
        x_fault_mode: str = Header(default="", alias="X-Fault-Mode"),
    ) -> Response | dict[str, Any]:
        prepare("required_documents", context)
        fault = await inject_fault("required_documents", x_fault_mode, context)
        if fault is not None:
            return fault
        unknown_evidence = [
            evidence_id
            for evidence_id in request.evidence_ids
            if not store.evidence_exists(evidence_id)
            and not active_policy_retriever.has_evidence(evidence_id)
        ]
        if unknown_evidence:
            _raise_error(
                status_code=422,
                code="evidence_not_found",
                message="One or more evidence IDs are unknown.",
                request_id=context.request_id,
            )
        documents = store.required_documents(request.status_code)
        supporting_ids = {item["evidence_id"] for item in documents}
        has_doc2dial_context = any(
            active_policy_retriever.has_evidence(evidence_id)
            and not store.evidence_exists(evidence_id)
            for evidence_id in request.evidence_ids
        )
        if (
            documents
            and not has_doc2dial_context
            and not supporting_ids.issubset(set(request.evidence_ids))
        ):
            _raise_error(
                status_code=422,
                code="evidence_insufficient",
                message="The supplied evidence does not support every required document.",
                request_id=context.request_id,
            )
        return {
            "request_id": context.request_id,
            "case_id": request.case_id,
            "status_code": request.status_code,
            "documents": documents,
            "document_ids": [item["document_id"] for item in documents],
            "evidence_ids": sorted(supporting_ids),
            "rule_evidence": store.policy_evidence(supporting_ids),
            "policy_context_evidence_ids": list(request.evidence_ids),
            "data_source": "local_simulated_document_rules",
        }

    @service.post("/v1/checklists/validate", response_model=None)
    async def validate_checklist(
        request: ChecklistValidationRequest,
        context: RequestContext = Depends(_request_context),
        x_fault_mode: str = Header(default="", alias="X-Fault-Mode"),
    ) -> Response | dict[str, Any]:
        prepare("checklist_validation", context)
        fault = await inject_fault("checklist_validation", x_fault_mode, context)
        if fault is not None:
            return fault
        unknown_evidence = [
            evidence_id
            for evidence_id in request.evidence_ids
            if not store.evidence_exists(evidence_id)
        ]
        candidate_ids = request.candidate_document_ids
        required_ids = list(dict.fromkeys(request.required_document_ids))
        seen: set[str] = set()
        duplicates: list[str] = []
        for document_id in candidate_ids:
            if document_id in seen and document_id not in duplicates:
                duplicates.append(document_id)
            seen.add(document_id)
        missing = [item for item in required_ids if item not in seen]
        conflicts = [item for item in seen if item not in set(required_ids)]
        supported = [item for item in required_ids if item in seen]
        is_valid = not any((unknown_evidence, missing, duplicates, conflicts))
        return {
            "request_id": context.request_id,
            "case_id": request.case_id,
            "is_valid": is_valid,
            "supported_item_ids": supported,
            "missing_item_ids": missing,
            "duplicate_item_ids": duplicates,
            "conflicting_item_ids": sorted(conflicts),
            "evidence_ids": request.evidence_ids if not unknown_evidence else [],
            "evidence_failures": unknown_evidence,
            "data_source": "local_simulated_checklist_validator",
        }

    @service.post("/v1/confirmations", response_model=None)
    async def create_confirmation(
        request: ConfirmationCreateRequest,
        context: RequestContext = Depends(_request_context),
        x_fault_mode: str = Header(default="", alias="X-Fault-Mode"),
    ) -> Response | dict[str, Any]:
        prepare("create_confirmation", context)
        fault = await inject_fault("create_confirmation", x_fault_mode, context)
        if fault is not None:
            return fault
        payload = request.payload.model_dump(mode="json")
        receipt = store.create_confirmation(
            context=context,
            payload=payload,
            ttl_seconds=request.ttl_seconds,
            now_ms=now_ms(),
        )
        return {
            "request_id": context.request_id,
            "confirmation_receipt": receipt,
        }

    @service.post("/v1/support-tickets", response_model=None)
    async def create_support_ticket(
        request: SupportTicketPayload,
        context: RequestContext = Depends(_request_context),
        x_confirmation_id: str = Header(
            default="", alias="X-Confirmation-ID", max_length=128
        ),
        x_idempotency_key: str = Header(
            default="", alias="Idempotency-Key", max_length=128
        ),
        x_fault_mode: str = Header(default="", alias="X-Fault-Mode"),
    ) -> Response | dict[str, Any]:
        prepare("support_ticket", context)
        post_commit_timeout = x_fault_mode.strip().lower() == "response_lost_after_commit"
        if post_commit_timeout and not allow_fault_injection:
            _raise_error(
                status_code=400,
                code="fault_injection_disabled",
                message="Fault injection is disabled for this service instance.",
                request_id=context.request_id,
            )
        if not post_commit_timeout:
            fault = await inject_fault("support_ticket", x_fault_mode, context)
            if fault is not None:
                return fault
        if not x_confirmation_id.strip():
            _raise_error(
                status_code=403,
                code="confirmation_missing",
                message="A bound confirmation receipt is required.",
                request_id=context.request_id,
            )
        if not x_idempotency_key.strip():
            _raise_error(
                status_code=422,
                code="idempotency_key_missing",
                message="An idempotency key is required for this write.",
                request_id=context.request_id,
            )
        ticket, error_code = store.create_support_ticket(
            context=context,
            payload=request.model_dump(mode="json"),
            confirmation_id=x_confirmation_id.strip(),
            idempotency_key=x_idempotency_key.strip(),
            now_ms=now_ms(),
        )
        if error_code:
            conflict_codes = {
                "idempotency_conflict",
                "confirmation_already_used",
            }
            _raise_error(
                status_code=409 if error_code in conflict_codes else 403,
                code=error_code,
                message="The support-ticket write contract was rejected.",
                request_id=context.request_id,
            )
        if post_commit_timeout:
            await asyncio.sleep(timeout_delay_seconds)
            return JSONResponse(
                status_code=504,
                content={
                    "detail": {
                        "code": "response_lost_after_commit",
                        "message": "The write committed but its response was intentionally delayed.",
                        "request_id": context.request_id,
                        "retryable": True,
                    }
                },
            )
        return {
            "request_id": context.request_id,
            **(ticket or {}),
            "data_source": "local_simulated_sqlite",
        }

    return service
