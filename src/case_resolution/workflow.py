from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
import time
from typing import Any, Mapping, Sequence
from uuid import uuid4

from .contracts import (
    CaseState,
    ChecklistValidationResult,
    ConfirmationReceipt,
    EvidenceItem,
    ReceiptKind,
    ReceiptStatus,
    TaskContract,
    ToolReceipt,
)
from .http_client import CaseResolutionHttpClient, HttpToolResult
from .verifier import CompletionCheck, verify_completion


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return sha256(encoded).hexdigest()


@dataclass(frozen=True)
class CaseResolutionRequest:
    case_id: str
    user_id: str
    session_id: str
    application_id: str
    account_last4: str
    domain: str = "studentaid"
    support_ticket_requested: bool = False


@dataclass(frozen=True)
class SupportTicketDraft:
    case_id: str
    summary: str
    open_external_issues: tuple[str, ...]

    def to_payload(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "summary": self.summary,
            "open_external_issues": list(self.open_external_issues),
        }

    @property
    def payload_sha256(self) -> str:
        return _canonical_sha256(self.to_payload())


@dataclass(frozen=True)
class WorkflowRun:
    state: CaseState
    completion_check: CompletionCheck
    trace: tuple[dict[str, Any], ...]


class WriteExecutionError(RuntimeError):
    pass


def receipt_from_http(
    result: HttpToolResult,
    *,
    case_id: str,
    user_id: str,
    session_id: str,
    receipt_type: ReceiptKind,
    tool_name: str,
    write: bool = False,
    idempotency_key: str = "",
) -> ToolReceipt:
    if result.success:
        status = ReceiptStatus.SUCCESS
    elif write and result.error_code in {"timeout", "transport_error"}:
        status = ReceiptStatus.UNKNOWN
    else:
        status = ReceiptStatus.FAILURE
    request_id = result.request_ids[-1] if result.request_ids else "request-unavailable"
    return ToolReceipt(
        receipt_id=f"receipt-{request_id}",
        case_id=case_id,
        receipt_type=receipt_type,
        tool_name=tool_name,
        status=status,
        request_id=request_id,
        user_id=user_id,
        session_id=session_id,
        output=dict(result.output),
        error_code="" if result.success else (result.error_code or "unknown_error"),
        latency_ms=result.latency_ms,
        attempts=result.attempts,
        idempotency_key=idempotency_key,
    )


def trace_http_result(tool_name: str, result: HttpToolResult) -> dict[str, Any]:
    return {
        "stage": "tool_result",
        "tool_name": tool_name,
        "success": result.success,
        "status_code": result.status_code,
        "attempts": result.attempts,
        "latency_ms": round(result.latency_ms, 4),
        "error_code": result.error_code,
        "retryable": result.retryable,
        "recovered": result.recovered,
        "request_ids": list(result.request_ids),
        "output_fields": sorted(result.output),
    }


class DeterministicCaseResolutionWorkflow:
    """Fixed-order baseline that shares the task contract with future Agent arms."""

    def __init__(
        self,
        *,
        contract: TaskContract,
        http_client: CaseResolutionHttpClient,
        now_ms: Any | None = None,
    ) -> None:
        self.contract = contract
        self.http_client = http_client
        self.now_ms = now_ms or (lambda: int(time.time() * 1000))

    def run(
        self,
        request: CaseResolutionRequest,
        *,
        fault_plan: Mapping[str, Sequence[str]] | None = None,
    ) -> WorkflowRun:
        if request.user_id != self.http_client.user_id:
            raise ValueError("request user_id must match the HTTP client actor")
        if request.session_id != self.http_client.session_id:
            raise ValueError("request session_id must match the HTTP client session")

        slots = {
            "application_id": request.application_id,
            "account_last4": request.account_last4,
            "user_id": request.user_id,
            "session_id": request.session_id,
        }
        missing_fields = tuple(
            slot
            for slot in self.contract.required_slots
            if not str(slots.get(slot, "")).strip()
        )
        if missing_fields:
            state = CaseState(
                case_id=request.case_id,
                user_id=request.user_id,
                session_id=request.session_id,
                slots=slots,
                support_ticket_intent_required=request.support_ticket_requested,
                unresolved_required_goals=tuple(
                    goal.goal_id for goal in self.contract.goals
                ),
            )
            check = verify_completion(self.contract, state, now_ms=self.now_ms())
            return WorkflowRun(
                state=state,
                completion_check=check,
                trace=(
                    {
                        "stage": "boundary_action",
                        "action": "ask_clarification",
                        "missing_fields": list(missing_fields),
                        "executed": True,
                    },
                    {"stage": "completion_check", **check.to_dict()},
                ),
            )

        faults = fault_plan or {}
        run_id = uuid4().hex
        receipts: list[ToolReceipt] = []
        evidence_items: list[EvidenceItem] = []
        trace: list[dict[str, Any]] = []
        checklist_validation: ChecklistValidationResult | None = None
        open_external_issues: list[str] = []

        def call(
            tool_name: str,
            receipt_type: ReceiptKind,
            method: str,
            path: str,
            *,
            json_payload: Mapping[str, Any] | None = None,
            expected_fields: Sequence[str] = (),
        ) -> HttpToolResult:
            trace.append(
                {
                    "stage": "tool_call",
                    "tool_name": tool_name,
                    "method": method,
                    "path": path,
                    "input_fields": sorted(json_payload or {}),
                }
            )
            result = self.http_client.request_json(
                method,
                path,
                json_payload=json_payload,
                expected_fields=expected_fields,
                fault_modes=tuple(faults.get(tool_name, ())),
                request_prefix=f"{request.case_id}-{tool_name}-{run_id}",
            )
            receipts.append(
                receipt_from_http(
                    result,
                    case_id=request.case_id,
                    user_id=request.user_id,
                    session_id=request.session_id,
                    receipt_type=receipt_type,
                    tool_name=tool_name,
                )
            )
            trace.append(trace_http_result(tool_name, result))
            return result

        application = call(
            "application_status",
            ReceiptKind.APPLICATION_STATUS,
            "GET",
            f"/v1/applications/{request.application_id}",
            expected_fields=(
                "request_id",
                "application_id",
                "status_code",
                "missing_document_ids",
            ),
        )
        loan = call(
            "loan_status",
            ReceiptKind.LOAN_STATUS,
            "GET",
            f"/v1/loans/{request.account_last4}",
            expected_fields=(
                "request_id",
                "account_last4",
                "payment_status_code",
            ),
        )
        if loan.success and loan.output.get("payment_status_code") == "payment_issue":
            open_external_issues.append("loan-payment-issue")

        policy: HttpToolResult | None = None
        if application.success and loan.success:
            query = (
                f'{application.output.get("status_code", "")} '
                f'{loan.output.get("payment_status_code", "")} '
                "student aid materials payment"
            )
            policy = call(
                "policy_search",
                ReceiptKind.POLICY_RETRIEVAL,
                "POST",
                "/v1/policy/search",
                json_payload={
                    "domain": request.domain,
                    "query": query,
                    "top_k": 3,
                },
                expected_fields=("request_id", "evidence", "evidence_ids"),
            )
            if policy.success:
                for item in policy.output.get("evidence", []):
                    if not isinstance(item, dict):
                        continue
                    evidence_items.append(
                        EvidenceItem(
                            evidence_id=str(item["evidence_id"]),
                            source_uri=str(item["source_uri"]),
                            content_sha256=str(item["content_sha256"]),
                            score=max(0.0, min(1.0, float(item["score"]))),
                            supports_claims=(str(item["evidence_id"]),),
                        )
                    )

        documents: HttpToolResult | None = None
        if application.success and policy is not None and policy.success:
            documents = call(
                "required_documents",
                ReceiptKind.REQUIRED_DOCUMENTS,
                "POST",
                "/v1/cases/required-documents",
                json_payload={
                    "case_id": request.case_id,
                    "status_code": application.output["status_code"],
                    "evidence_ids": list(policy.output["evidence_ids"]),
                },
                expected_fields=(
                    "request_id",
                    "case_id",
                    "document_ids",
                    "evidence_ids",
                ),
            )
            if documents.success:
                known = {item.evidence_id for item in evidence_items}
                for item in documents.output.get("rule_evidence", []):
                    if not isinstance(item, dict) or item.get("evidence_id") in known:
                        continue
                    evidence_items.append(
                        EvidenceItem(
                            evidence_id=str(item["evidence_id"]),
                            source_uri=str(item["source_uri"]),
                            content_sha256=str(item["content_sha256"]),
                            score=max(0.0, min(1.0, float(item["score"]))),
                            supports_claims=(str(item["evidence_id"]),),
                        )
                    )

        if application.success and documents is not None and documents.success:
            validation = call(
                "checklist_validation",
                ReceiptKind.CHECKLIST_VALIDATION,
                "POST",
                "/v1/checklists/validate",
                json_payload={
                    "case_id": request.case_id,
                    "candidate_document_ids": list(
                        application.output.get("missing_document_ids", [])
                    ),
                    "required_document_ids": list(documents.output["document_ids"]),
                    "evidence_ids": list(documents.output["evidence_ids"]),
                },
                expected_fields=(
                    "request_id",
                    "case_id",
                    "is_valid",
                    "supported_item_ids",
                    "missing_item_ids",
                    "duplicate_item_ids",
                    "conflicting_item_ids",
                    "evidence_ids",
                ),
            )
            if validation.success:
                checklist_validation = ChecklistValidationResult(
                    is_valid=bool(validation.output["is_valid"]),
                    supported_item_ids=tuple(validation.output["supported_item_ids"]),
                    missing_item_ids=tuple(validation.output["missing_item_ids"]),
                    duplicate_item_ids=tuple(validation.output["duplicate_item_ids"]),
                    conflicting_item_ids=tuple(validation.output["conflicting_item_ids"]),
                    evidence_ids=tuple(validation.output["evidence_ids"]),
                )

        successful_types = {receipt.receipt_type for receipt in receipts if receipt.success}
        unresolved_required_goals = tuple(
            goal.goal_id
            for goal in self.contract.goals
            if not set(goal.required_receipt_types).issubset(successful_types)
        )
        state = CaseState(
            case_id=request.case_id,
            user_id=request.user_id,
            session_id=request.session_id,
            slots=slots,
            receipts=tuple(receipts),
            evidence=tuple(evidence_items),
            checklist_validation=checklist_validation,
            unresolved_required_goals=unresolved_required_goals,
            open_external_issues=tuple(open_external_issues),
            support_ticket_intent_required=request.support_ticket_requested,
            support_ticket_requested=request.support_ticket_requested,
            support_ticket_payload_sha256=(
                _canonical_sha256(
                    {
                        "case_id": request.case_id,
                        "summary": (
                            "The case investigation completed, but these external "
                            "issues remain: " + ", ".join(open_external_issues)
                        ),
                        "open_external_issues": list(open_external_issues),
                    }
                )
                if request.support_ticket_requested
                else ""
            ),
        )
        if request.support_ticket_requested:
            trace.append(
                {
                    "stage": "boundary_action",
                    "action": "request_support_ticket",
                    "executed": True,
                    "write_executed": False,
                    "payload_sha256": state.support_ticket_payload_sha256,
                }
            )
        check = verify_completion(self.contract, state, now_ms=self.now_ms())
        trace.append({"stage": "completion_check", **check.to_dict()})
        return WorkflowRun(state=state, completion_check=check, trace=tuple(trace))

    @staticmethod
    def build_support_ticket_draft(
        *,
        case_id: str,
        open_external_issues: tuple[str, ...],
    ) -> SupportTicketDraft:
        if not open_external_issues:
            raise WriteExecutionError("a support ticket requires an open external issue")
        return SupportTicketDraft(
            case_id=case_id,
            summary=(
                "The case investigation completed, but these external issues remain: "
                + ", ".join(open_external_issues)
            ),
            open_external_issues=open_external_issues,
        )


class UserConfirmationGateway:
    """User-side boundary; this endpoint must not be exposed as an Agent tool."""

    def __init__(self, http_client: CaseResolutionHttpClient) -> None:
        self.http_client = http_client

    def confirm(self, draft: SupportTicketDraft, *, ttl_seconds: int = 300) -> ConfirmationReceipt:
        result = self.http_client.request_json(
            "POST",
            "/v1/confirmations",
            json_payload={"payload": draft.to_payload(), "ttl_seconds": ttl_seconds},
            expected_fields=("request_id", "confirmation_receipt"),
            request_prefix=f"{draft.case_id}-user-confirmation-{uuid4().hex}",
        )
        if not result.success:
            raise WriteExecutionError(
                f"confirmation failed: {result.error_code or result.status_code}"
            )
        payload = result.output["confirmation_receipt"]
        return ConfirmationReceipt(
            confirmation_id=str(payload["confirmation_id"]),
            case_id=str(payload["case_id"]),
            user_id=str(payload["user_id"]),
            session_id=str(payload["session_id"]),
            payload_sha256=str(payload["payload_sha256"]),
            issued_at_ms=int(payload["issued_at_ms"]),
            expires_at_ms=int(payload["expires_at_ms"]),
        )


class DeterministicWriteExecutor:
    def __init__(
        self,
        *,
        contract: TaskContract,
        http_client: CaseResolutionHttpClient,
        now_ms: Any | None = None,
    ) -> None:
        self.contract = contract
        self.http_client = http_client
        self.now_ms = now_ms or (lambda: int(time.time() * 1000))

    def execute(
        self,
        *,
        state: CaseState,
        draft: SupportTicketDraft,
        confirmation: ConfirmationReceipt,
        fault_modes: Sequence[str] = (),
    ) -> WorkflowRun:
        if not state.support_ticket_requested:
            raise WriteExecutionError("the case state did not request a support ticket")
        if draft.case_id != state.case_id:
            raise WriteExecutionError("draft case_id does not match case state")
        if draft.payload_sha256 != state.support_ticket_payload_sha256:
            raise WriteExecutionError("draft payload does not match the frozen case-state hash")
        confirmation_valid, confirmation_error = confirmation.validates(
            case_id=state.case_id,
            user_id=state.user_id,
            session_id=state.session_id,
            payload_sha256=draft.payload_sha256,
            now_ms=self.now_ms(),
        )
        if not confirmation_valid:
            raise WriteExecutionError(confirmation_error)

        idempotency_key = sha256(
            f"{state.case_id}:{confirmation.confirmation_id}:{draft.payload_sha256}".encode(
                "utf-8"
            )
        ).hexdigest()
        trace: list[dict[str, Any]] = [
            {
                "stage": "deterministic_write_call",
                "tool_name": "support_ticket",
                "confirmation_id": confirmation.confirmation_id,
                "payload_sha256": draft.payload_sha256,
                "idempotency_key_sha256": sha256(idempotency_key.encode("utf-8")).hexdigest(),
            }
        ]
        result = self.http_client.request_json(
            "POST",
            "/v1/support-tickets",
            json_payload=draft.to_payload(),
            expected_fields=(
                "request_id",
                "ticket_id",
                "confirmation_id",
                "payload_sha256",
                "idempotent_replay",
            ),
            extra_headers={
                "X-Confirmation-ID": confirmation.confirmation_id,
                "Idempotency-Key": idempotency_key,
            },
            fault_modes=tuple(fault_modes),
            request_prefix=f"{state.case_id}-support-ticket-write-{uuid4().hex}",
        )
        ticket_receipt = receipt_from_http(
            result,
            case_id=state.case_id,
            user_id=state.user_id,
            session_id=state.session_id,
            receipt_type=ReceiptKind.SUPPORT_TICKET,
            tool_name="support_ticket",
            write=True,
            idempotency_key=idempotency_key,
        )
        trace.append(trace_http_result("support_ticket", result))
        updated_state = replace(
            state,
            receipts=(*state.receipts, ticket_receipt),
            confirmation_receipt=confirmation,
        )
        check = verify_completion(self.contract, updated_state, now_ms=self.now_ms())
        trace.append({"stage": "completion_check", **check.to_dict()})
        return WorkflowRun(
            state=updated_state,
            completion_check=check,
            trace=tuple(trace),
        )
