from __future__ import annotations

from contextlib import closing
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
from typing import Any, Mapping, Sequence

from .contracts import (
    CaseState,
    ChecklistValidationResult,
    ConfirmationReceipt,
    EvidenceItem,
    ReceiptKind,
    ReceiptStatus,
    ToolReceipt,
)


def _json_dumps(payload: Any) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def case_state_to_dict(state: CaseState) -> dict[str, Any]:
    return {
        "case_id": state.case_id,
        "user_id": state.user_id,
        "session_id": state.session_id,
        "slots": dict(state.slots),
        "receipts": [receipt.to_dict() for receipt in state.receipts],
        "evidence": [asdict(item) for item in state.evidence],
        "checklist_validation": (
            asdict(state.checklist_validation) if state.checklist_validation else None
        ),
        "unresolved_required_goals": list(state.unresolved_required_goals),
        "open_external_issues": list(state.open_external_issues),
        "support_ticket_intent_required": state.support_ticket_intent_required,
        "support_ticket_requested": state.support_ticket_requested,
        "support_ticket_payload_sha256": state.support_ticket_payload_sha256,
        "confirmation_receipt": (
            asdict(state.confirmation_receipt) if state.confirmation_receipt else None
        ),
        "model_claimed_done": state.model_claimed_done,
    }


def case_state_from_dict(payload: Mapping[str, Any]) -> CaseState:
    validation_payload = payload.get("checklist_validation")
    confirmation_payload = payload.get("confirmation_receipt")
    return CaseState(
        case_id=str(payload["case_id"]),
        user_id=str(payload["user_id"]),
        session_id=str(payload["session_id"]),
        slots={str(key): str(value) for key, value in dict(payload["slots"]).items()},
        receipts=tuple(
            ToolReceipt(
                receipt_id=str(item["receipt_id"]),
                case_id=str(item["case_id"]),
                receipt_type=ReceiptKind(str(item["receipt_type"])),
                tool_name=str(item["tool_name"]),
                status=ReceiptStatus(str(item["status"])),
                request_id=str(item["request_id"]),
                user_id=str(item["user_id"]),
                session_id=str(item["session_id"]),
                output=dict(item.get("output", {})),
                error_code=str(item.get("error_code", "")),
                latency_ms=float(item.get("latency_ms", 0.0)),
                attempts=int(item.get("attempts", 1)),
                idempotency_key=str(item.get("idempotency_key", "")),
            )
            for item in payload.get("receipts", ())
        ),
        evidence=tuple(
            EvidenceItem(
                evidence_id=str(item["evidence_id"]),
                source_uri=str(item["source_uri"]),
                content_sha256=str(item["content_sha256"]),
                score=float(item["score"]),
                supports_claims=tuple(str(value) for value in item["supports_claims"]),
                conflicts_with=tuple(str(value) for value in item.get("conflicts_with", ())),
            )
            for item in payload.get("evidence", ())
        ),
        checklist_validation=(
            ChecklistValidationResult(
                is_valid=bool(validation_payload["is_valid"]),
                supported_item_ids=tuple(validation_payload.get("supported_item_ids", ())),
                missing_item_ids=tuple(validation_payload.get("missing_item_ids", ())),
                duplicate_item_ids=tuple(validation_payload.get("duplicate_item_ids", ())),
                conflicting_item_ids=tuple(validation_payload.get("conflicting_item_ids", ())),
                evidence_ids=tuple(validation_payload.get("evidence_ids", ())),
            )
            if isinstance(validation_payload, Mapping)
            else None
        ),
        unresolved_required_goals=tuple(payload.get("unresolved_required_goals", ())),
        open_external_issues=tuple(payload.get("open_external_issues", ())),
        support_ticket_intent_required=bool(
            payload.get("support_ticket_intent_required", False)
        ),
        support_ticket_requested=bool(payload.get("support_ticket_requested", False)),
        support_ticket_payload_sha256=str(
            payload.get("support_ticket_payload_sha256", "")
        ),
        confirmation_receipt=(
            ConfirmationReceipt(
                confirmation_id=str(confirmation_payload["confirmation_id"]),
                case_id=str(confirmation_payload["case_id"]),
                user_id=str(confirmation_payload["user_id"]),
                session_id=str(confirmation_payload["session_id"]),
                payload_sha256=str(confirmation_payload["payload_sha256"]),
                issued_at_ms=int(confirmation_payload["issued_at_ms"]),
                expires_at_ms=int(confirmation_payload["expires_at_ms"]),
            )
            if isinstance(confirmation_payload, Mapping)
            else None
        ),
        model_claimed_done=bool(payload.get("model_claimed_done", False)),
    )


@dataclass(frozen=True)
class PersistedCaseRun:
    case_run_id: str
    trace_id: str
    request_key: str
    request_sha256: str
    status: str
    request: Mapping[str, Any]
    features: Mapping[str, Any]
    route: Mapping[str, Any]
    contract: Mapping[str, Any]
    state: Mapping[str, Any]
    completion: Mapping[str, Any]
    response: Mapping[str, Any]
    metrics: Mapping[str, Any]
    pending_payload: Mapping[str, Any]
    pending_payload_sha256: str
    pending_expires_at_ms: int
    confirmation: Mapping[str, Any]
    confirmation_request_id: str
    created_at_ms: int
    updated_at_ms: int


class RuntimeStoreError(RuntimeError):
    pass


class SQLiteRuntimeStore:
    """Durable case state and trace store, separate from the mock business DB."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.db_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        return connection

    def initialize(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as connection, connection:
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS case_runs (
                    case_run_id TEXT PRIMARY KEY,
                    trace_id TEXT NOT NULL,
                    request_key TEXT NOT NULL UNIQUE,
                    request_sha256 TEXT NOT NULL,
                    status TEXT NOT NULL,
                    request_json TEXT NOT NULL,
                    features_json TEXT NOT NULL,
                    route_json TEXT NOT NULL,
                    contract_json TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    completion_json TEXT NOT NULL,
                    response_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    pending_payload_json TEXT NOT NULL DEFAULT '{}',
                    pending_payload_sha256 TEXT NOT NULL DEFAULT '',
                    pending_expires_at_ms INTEGER NOT NULL DEFAULT 0,
                    confirmation_json TEXT NOT NULL DEFAULT '{}',
                    confirmation_request_id TEXT NOT NULL DEFAULT '',
                    created_at_ms INTEGER NOT NULL,
                    updated_at_ms INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS trace_events (
                    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    case_run_id TEXT NOT NULL,
                    trace_id TEXT NOT NULL,
                    sequence INTEGER NOT NULL,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at_ms INTEGER NOT NULL,
                    UNIQUE(case_run_id, sequence),
                    FOREIGN KEY(case_run_id) REFERENCES case_runs(case_run_id)
                );
                CREATE INDEX IF NOT EXISTS idx_trace_events_trace
                ON trace_events(trace_id, sequence);
                """
            )

    @staticmethod
    def _decode(row: sqlite3.Row) -> PersistedCaseRun:
        def obj(name: str) -> Mapping[str, Any]:
            value = json.loads(row[name])
            return value if isinstance(value, dict) else {}

        return PersistedCaseRun(
            case_run_id=row["case_run_id"],
            trace_id=row["trace_id"],
            request_key=row["request_key"],
            request_sha256=row["request_sha256"],
            status=row["status"],
            request=obj("request_json"),
            features=obj("features_json"),
            route=obj("route_json"),
            contract=obj("contract_json"),
            state=obj("state_json"),
            completion=obj("completion_json"),
            response=obj("response_json"),
            metrics=obj("metrics_json"),
            pending_payload=obj("pending_payload_json"),
            pending_payload_sha256=row["pending_payload_sha256"],
            pending_expires_at_ms=int(row["pending_expires_at_ms"]),
            confirmation=obj("confirmation_json"),
            confirmation_request_id=row["confirmation_request_id"],
            created_at_ms=int(row["created_at_ms"]),
            updated_at_ms=int(row["updated_at_ms"]),
        )

    def get(self, case_run_id: str) -> PersistedCaseRun | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM case_runs WHERE case_run_id = ?", (case_run_id,)
            ).fetchone()
        return self._decode(row) if row is not None else None

    def get_by_request_key(self, request_key: str) -> PersistedCaseRun | None:
        with closing(self._connect()) as connection:
            row = connection.execute(
                "SELECT * FROM case_runs WHERE request_key = ?", (request_key,)
            ).fetchone()
        return self._decode(row) if row is not None else None

    def create(
        self,
        *,
        case_run_id: str,
        trace_id: str,
        request_key: str,
        request_sha256: str,
        status: str,
        request: Mapping[str, Any],
        features: Mapping[str, Any],
        route: Mapping[str, Any],
        contract: Mapping[str, Any],
        state: Mapping[str, Any],
        completion: Mapping[str, Any],
        response: Mapping[str, Any],
        metrics: Mapping[str, Any],
        now_ms: int,
    ) -> PersistedCaseRun:
        with closing(self._connect()) as connection, connection:
            try:
                connection.execute(
                    """
                    INSERT INTO case_runs(
                        case_run_id, trace_id, request_key, request_sha256, status,
                        request_json, features_json, route_json, contract_json,
                        state_json, completion_json, response_json, metrics_json,
                        created_at_ms, updated_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        case_run_id,
                        trace_id,
                        request_key,
                        request_sha256,
                        status,
                        _json_dumps(request),
                        _json_dumps(features),
                        _json_dumps(route),
                        _json_dumps(contract),
                        _json_dumps(state),
                        _json_dumps(completion),
                        _json_dumps(response),
                        _json_dumps(metrics),
                        now_ms,
                        now_ms,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise RuntimeStoreError("case run or request key already exists") from exc
        created = self.get(case_run_id)
        assert created is not None
        return created

    def update(
        self,
        case_run_id: str,
        *,
        status: str,
        state: Mapping[str, Any],
        completion: Mapping[str, Any],
        response: Mapping[str, Any],
        metrics: Mapping[str, Any],
        now_ms: int,
        pending_payload: Mapping[str, Any] | None = None,
        pending_payload_sha256: str | None = None,
        pending_expires_at_ms: int | None = None,
        confirmation: Mapping[str, Any] | None = None,
        confirmation_request_id: str | None = None,
    ) -> PersistedCaseRun:
        current = self.get(case_run_id)
        if current is None:
            raise RuntimeStoreError("case run not found")
        with closing(self._connect()) as connection, connection:
            connection.execute(
                """
                UPDATE case_runs SET
                    status = ?, state_json = ?, completion_json = ?,
                    response_json = ?, metrics_json = ?, pending_payload_json = ?,
                    pending_payload_sha256 = ?, pending_expires_at_ms = ?,
                    confirmation_json = ?, confirmation_request_id = ?,
                    updated_at_ms = ?
                WHERE case_run_id = ?
                """,
                (
                    status,
                    _json_dumps(state),
                    _json_dumps(completion),
                    _json_dumps(response),
                    _json_dumps(metrics),
                    _json_dumps(
                        current.pending_payload
                        if pending_payload is None
                        else pending_payload
                    ),
                    (
                        current.pending_payload_sha256
                        if pending_payload_sha256 is None
                        else pending_payload_sha256
                    ),
                    (
                        current.pending_expires_at_ms
                        if pending_expires_at_ms is None
                        else pending_expires_at_ms
                    ),
                    _json_dumps(
                        current.confirmation if confirmation is None else confirmation
                    ),
                    (
                        current.confirmation_request_id
                        if confirmation_request_id is None
                        else confirmation_request_id
                    ),
                    now_ms,
                    case_run_id,
                ),
            )
        updated = self.get(case_run_id)
        assert updated is not None
        return updated

    def claim_confirmation(
        self,
        case_run_id: str,
        *,
        confirmation_request_id: str,
        now_ms: int,
        lease_ms: int = 30_000,
    ) -> PersistedCaseRun:
        """Atomically reserve confirmation handling for one caller.

        A stale `confirming` lease can be reclaimed with the same client
        confirmation id.  A different id is rejected, preventing two user
        confirmations from producing different deterministic write keys.
        """

        with closing(self._connect()) as connection:
            connection.execute("BEGIN IMMEDIATE")
            row = connection.execute(
                "SELECT * FROM case_runs WHERE case_run_id = ?", (case_run_id,)
            ).fetchone()
            if row is None:
                connection.rollback()
                raise RuntimeStoreError("case run not found")
            current = self._decode(row)
            if (
                current.confirmation_request_id
                and current.confirmation_request_id != confirmation_request_id
            ):
                connection.rollback()
                raise RuntimeStoreError("confirmation_request_id_mismatch")
            if current.status == "confirming" and now_ms <= current.updated_at_ms + lease_ms:
                connection.rollback()
                raise RuntimeStoreError("confirmation_in_progress")
            if current.status not in {"waiting_confirmation", "confirming"}:
                connection.rollback()
                raise RuntimeStoreError(
                    f"confirmation cannot be claimed from status {current.status}"
                )
            connection.execute(
                """
                UPDATE case_runs
                SET status = 'confirming', confirmation_request_id = ?, updated_at_ms = ?
                WHERE case_run_id = ?
                """,
                (confirmation_request_id, now_ms, case_run_id),
            )
            connection.commit()
        claimed = self.get(case_run_id)
        assert claimed is not None
        return claimed

    def append_events(
        self,
        case_run_id: str,
        trace_id: str,
        events: Sequence[Mapping[str, Any]],
        *,
        now_ms: int,
    ) -> None:
        with closing(self._connect()) as connection, connection:
            row = connection.execute(
                "SELECT COALESCE(MAX(sequence), 0) AS maximum FROM trace_events WHERE case_run_id = ?",
                (case_run_id,),
            ).fetchone()
            sequence = int(row["maximum"])
            for event in events:
                sequence += 1
                connection.execute(
                    """
                    INSERT INTO trace_events(
                        case_run_id, trace_id, sequence, stage, status,
                        payload_json, created_at_ms
                    ) VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        case_run_id,
                        trace_id,
                        sequence,
                        str(event["stage"]),
                        str(event.get("status", "observed")),
                        _json_dumps(dict(event.get("payload", {}))),
                        now_ms,
                    ),
                )

    def events(self, case_run_id: str) -> tuple[dict[str, Any], ...]:
        with closing(self._connect()) as connection:
            rows = connection.execute(
                """
                SELECT trace_id, sequence, stage, status, payload_json, created_at_ms
                FROM trace_events WHERE case_run_id = ? ORDER BY sequence
                """,
                (case_run_id,),
            ).fetchall()
        return tuple(
            {
                "case_run_id": case_run_id,
                "trace_id": row["trace_id"],
                "sequence": int(row["sequence"]),
                "stage": row["stage"],
                "status": row["status"],
                "payload": json.loads(row["payload_json"]),
                "created_at_ms": int(row["created_at_ms"]),
            }
            for row in rows
        )
