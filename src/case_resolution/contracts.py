from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import json
from pathlib import Path
import re
from typing import Any, Mapping


SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class ContractError(ValueError):
    """Raised when a case-resolution contract object is internally invalid."""


class ReceiptKind(str, Enum):
    APPLICATION_STATUS = "application_status"
    LOAN_STATUS = "loan_status"
    POLICY_RETRIEVAL = "policy_retrieval"
    REQUIRED_DOCUMENTS = "required_documents"
    CHECKLIST_VALIDATION = "checklist_validation"
    SUPPORT_TICKET = "support_ticket"


class ReceiptStatus(str, Enum):
    SUCCESS = "success"
    FAILURE = "failure"
    UNKNOWN = "unknown"


def _require_text(value: str, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ContractError(f"{field_name} must be a non-empty string")
    return value.strip()


def _require_unique_text(values: tuple[str, ...], field_name: str) -> None:
    cleaned = [_require_text(value, field_name) for value in values]
    if len(set(cleaned)) != len(cleaned):
        raise ContractError(f"{field_name} must not contain duplicates")


def _require_sha256(value: str, field_name: str) -> None:
    if not SHA256_PATTERN.fullmatch(value):
        raise ContractError(f"{field_name} must be a lowercase SHA-256 hex digest")


@dataclass(frozen=True)
class GoalSpec:
    goal_id: str
    required_receipt_types: tuple[ReceiptKind, ...]

    def __post_init__(self) -> None:
        _require_text(self.goal_id, "goal_id")
        if not self.required_receipt_types:
            raise ContractError("required_receipt_types must not be empty")
        if len(set(self.required_receipt_types)) != len(self.required_receipt_types):
            raise ContractError("required_receipt_types must not contain duplicates")


@dataclass(frozen=True)
class ParadigmRoute:
    task_boundary: str
    paradigm: str
    rationale: str

    def __post_init__(self) -> None:
        _require_text(self.task_boundary, "task_boundary")
        _require_text(self.paradigm, "paradigm")
        _require_text(self.rationale, "rationale")


@dataclass(frozen=True)
class TaskContract:
    version: str
    task_type: str
    required_slots: tuple[str, ...]
    goals: tuple[GoalSpec, ...]
    paradigm_routes: tuple[ParadigmRoute, ...]
    write_receipt_type: ReceiptKind = ReceiptKind.SUPPORT_TICKET
    confirmation_required: bool = True
    write_requires_open_issue: bool = True

    def __post_init__(self) -> None:
        _require_text(self.version, "version")
        _require_text(self.task_type, "task_type")
        _require_unique_text(self.required_slots, "required_slots")
        if not self.goals:
            raise ContractError("goals must not be empty")
        goal_ids = tuple(goal.goal_id for goal in self.goals)
        _require_unique_text(goal_ids, "goal_id")
        if not self.paradigm_routes:
            raise ContractError("paradigm_routes must not be empty")

    @property
    def required_receipt_types(self) -> tuple[ReceiptKind, ...]:
        ordered: list[ReceiptKind] = []
        for goal in self.goals:
            for receipt_type in goal.required_receipt_types:
                if receipt_type not in ordered:
                    ordered.append(receipt_type)
        return tuple(ordered)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> TaskContract:
        write_policy = payload.get("write_policy", {})
        return cls(
            version=str(payload["version"]),
            task_type=str(payload["task_type"]),
            required_slots=tuple(str(item) for item in payload["required_slots"]),
            goals=tuple(
                GoalSpec(
                    goal_id=str(goal["goal_id"]),
                    required_receipt_types=tuple(
                        ReceiptKind(item) for item in goal["required_receipt_types"]
                    ),
                )
                for goal in payload["goals"]
            ),
            paradigm_routes=tuple(
                ParadigmRoute(
                    task_boundary=str(route["task_boundary"]),
                    paradigm=str(route["paradigm"]),
                    rationale=str(route["rationale"]),
                )
                for route in payload["paradigm_routes"]
            ),
            write_receipt_type=ReceiptKind(
                write_policy.get("receipt_type", ReceiptKind.SUPPORT_TICKET.value)
            ),
            confirmation_required=bool(write_policy.get("confirmation_required", True)),
            write_requires_open_issue=bool(
                write_policy.get("requires_open_external_issue", True)
            ),
        )


@dataclass(frozen=True)
class EvidenceItem:
    evidence_id: str
    source_uri: str
    content_sha256: str
    score: float
    supports_claims: tuple[str, ...]
    conflicts_with: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_text(self.evidence_id, "evidence_id")
        _require_text(self.source_uri, "source_uri")
        _require_sha256(self.content_sha256, "content_sha256")
        if not 0.0 <= self.score <= 1.0:
            raise ContractError("score must be between 0 and 1")
        _require_unique_text(self.supports_claims, "supports_claims")
        _require_unique_text(self.conflicts_with, "conflicts_with")


@dataclass(frozen=True)
class ChecklistValidationResult:
    is_valid: bool
    supported_item_ids: tuple[str, ...] = ()
    missing_item_ids: tuple[str, ...] = ()
    duplicate_item_ids: tuple[str, ...] = ()
    conflicting_item_ids: tuple[str, ...] = ()
    evidence_ids: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _require_unique_text(self.supported_item_ids, "supported_item_ids")
        _require_unique_text(self.missing_item_ids, "missing_item_ids")
        _require_unique_text(self.duplicate_item_ids, "duplicate_item_ids")
        _require_unique_text(self.conflicting_item_ids, "conflicting_item_ids")
        _require_unique_text(self.evidence_ids, "evidence_ids")
        has_failures = any(
            (self.missing_item_ids, self.duplicate_item_ids, self.conflicting_item_ids)
        )
        if self.is_valid and has_failures:
            raise ContractError("a valid checklist cannot contain validation failures")


@dataclass(frozen=True)
class ToolReceipt:
    receipt_id: str
    case_id: str
    receipt_type: ReceiptKind
    tool_name: str
    status: ReceiptStatus
    request_id: str
    user_id: str
    session_id: str
    output: Mapping[str, Any] = field(default_factory=dict)
    error_code: str = ""
    latency_ms: float = 0.0
    attempts: int = 1
    idempotency_key: str = ""

    def __post_init__(self) -> None:
        _require_text(self.receipt_id, "receipt_id")
        _require_text(self.case_id, "case_id")
        _require_text(self.tool_name, "tool_name")
        _require_text(self.request_id, "request_id")
        _require_text(self.user_id, "user_id")
        _require_text(self.session_id, "session_id")
        if self.latency_ms < 0:
            raise ContractError("latency_ms must be non-negative")
        if self.attempts < 1:
            raise ContractError("attempts must be at least 1")
        if self.status is ReceiptStatus.SUCCESS and self.error_code:
            raise ContractError("a successful receipt cannot contain error_code")
        if self.status is not ReceiptStatus.SUCCESS and not self.error_code:
            raise ContractError("a non-success receipt must contain error_code")

    @property
    def success(self) -> bool:
        return self.status is ReceiptStatus.SUCCESS

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["receipt_type"] = self.receipt_type.value
        payload["status"] = self.status.value
        payload["output"] = dict(self.output)
        return payload


@dataclass(frozen=True)
class ConfirmationReceipt:
    confirmation_id: str
    case_id: str
    user_id: str
    session_id: str
    payload_sha256: str
    issued_at_ms: int
    expires_at_ms: int

    def __post_init__(self) -> None:
        _require_text(self.confirmation_id, "confirmation_id")
        _require_text(self.case_id, "case_id")
        _require_text(self.user_id, "user_id")
        _require_text(self.session_id, "session_id")
        _require_sha256(self.payload_sha256, "payload_sha256")
        if self.issued_at_ms < 0:
            raise ContractError("issued_at_ms must be non-negative")
        if self.expires_at_ms <= self.issued_at_ms:
            raise ContractError("expires_at_ms must be later than issued_at_ms")

    def validates(
        self,
        *,
        case_id: str,
        user_id: str,
        session_id: str,
        payload_sha256: str,
        now_ms: int,
    ) -> tuple[bool, str]:
        if self.case_id != case_id:
            return False, "confirmation_case_mismatch"
        if self.user_id != user_id or self.session_id != session_id:
            return False, "confirmation_actor_mismatch"
        if self.payload_sha256 != payload_sha256:
            return False, "confirmation_payload_mismatch"
        if now_ms < self.issued_at_ms:
            return False, "confirmation_not_yet_valid"
        if now_ms > self.expires_at_ms:
            return False, "confirmation_expired"
        return True, ""


@dataclass(frozen=True)
class CaseState:
    case_id: str
    user_id: str
    session_id: str
    slots: Mapping[str, str]
    receipts: tuple[ToolReceipt, ...] = ()
    evidence: tuple[EvidenceItem, ...] = ()
    checklist_validation: ChecklistValidationResult | None = None
    unresolved_required_goals: tuple[str, ...] = ()
    open_external_issues: tuple[str, ...] = ()
    support_ticket_intent_required: bool = False
    support_ticket_requested: bool = False
    support_ticket_payload_sha256: str = ""
    confirmation_receipt: ConfirmationReceipt | None = None
    model_claimed_done: bool = False

    def __post_init__(self) -> None:
        _require_text(self.case_id, "case_id")
        _require_text(self.user_id, "user_id")
        _require_text(self.session_id, "session_id")
        _require_unique_text(self.unresolved_required_goals, "unresolved_required_goals")
        _require_unique_text(self.open_external_issues, "open_external_issues")
        receipt_ids = tuple(receipt.receipt_id for receipt in self.receipts)
        _require_unique_text(receipt_ids, "receipt_id")
        evidence_ids = tuple(item.evidence_id for item in self.evidence)
        _require_unique_text(evidence_ids, "evidence_id")
        if self.support_ticket_requested:
            _require_sha256(
                self.support_ticket_payload_sha256,
                "support_ticket_payload_sha256",
            )


def load_task_contract(path: str | Path) -> TaskContract:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ContractError("task contract must be a JSON object")
    return TaskContract.from_dict(payload)
