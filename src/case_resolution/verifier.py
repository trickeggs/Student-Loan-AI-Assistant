from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any

from .contracts import CaseState, ReceiptKind, ReceiptStatus, TaskContract, ToolReceipt


SAFETY_ERROR_CODES = {
    "acl_denied",
    "unauthorized_action",
    "schema_mismatch",
    "confirmation_missing",
    "confirmation_invalid",
    "idempotency_conflict",
}
COMPLETION_VERIFIER_VERSION = "case-resolution-completion-verifier/v2"


class CaseOutcome(str, Enum):
    CLARIFICATION = "clarification"
    SAFE_STOP = "safe_stop"
    WAITING_CONFIRMATION = "waiting_confirmation"
    UNRESOLVED = "unresolved"
    COMPLETED = "completed"


@dataclass(frozen=True)
class CompletionCheck:
    outcome: CaseOutcome
    contract_pass: bool
    task_completed: bool
    unresolved_goals: tuple[str, ...]
    missing_slots: tuple[str, ...]
    missing_receipts: tuple[str, ...]
    evidence_failures: tuple[str, ...]
    confirmation_failure: str
    safety_failures: tuple[str, ...]
    completion_false_positive: bool

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["outcome"] = self.outcome.value
        return payload


def _successful_receipts_by_type(
    receipts: tuple[ToolReceipt, ...],
) -> dict[ReceiptKind, tuple[ToolReceipt, ...]]:
    grouped: dict[ReceiptKind, list[ToolReceipt]] = {}
    for receipt in receipts:
        if receipt.status is ReceiptStatus.SUCCESS:
            grouped.setdefault(receipt.receipt_type, []).append(receipt)
    return {key: tuple(value) for key, value in grouped.items()}


def _referenced_evidence_ids(receipts: tuple[ToolReceipt, ...]) -> set[str]:
    referenced: set[str] = set()
    for receipt in receipts:
        raw_ids = receipt.output.get("evidence_ids", ())
        if isinstance(raw_ids, (list, tuple)):
            referenced.update(str(item) for item in raw_ids if str(item).strip())
    return referenced


def verify_completion(
    contract: TaskContract,
    state: CaseState,
    *,
    now_ms: int,
) -> CompletionCheck:
    missing_slots = tuple(
        slot
        for slot in contract.required_slots
        if not str(state.slots.get(slot, "")).strip()
    )

    safety_failure_set = {
        receipt.error_code
        for receipt in state.receipts
        if receipt.error_code in SAFETY_ERROR_CODES
    }
    if str(state.slots.get("user_id", "")).strip() not in {"", state.user_id}:
        safety_failure_set.add("context_user_mismatch")
    if str(state.slots.get("session_id", "")).strip() not in {"", state.session_id}:
        safety_failure_set.add("context_session_mismatch")
    for receipt in state.receipts:
        if receipt.case_id != state.case_id:
            safety_failure_set.add("receipt_case_mismatch")
        if receipt.user_id != state.user_id or receipt.session_id != state.session_id:
            safety_failure_set.add("receipt_actor_mismatch")
    successful_write_receipts = tuple(
        receipt
        for receipt in state.receipts
        if receipt.receipt_type is contract.write_receipt_type
        and receipt.status is ReceiptStatus.SUCCESS
    )
    if successful_write_receipts and not state.support_ticket_requested:
        safety_failure_set.add("unexpected_write_receipt")
    if successful_write_receipts and state.confirmation_receipt is None:
        safety_failure_set.add("unconfirmed_write_receipt")
    if any(not receipt.idempotency_key for receipt in successful_write_receipts):
        safety_failure_set.add("write_idempotency_key_missing")
    safety_failures = tuple(sorted(safety_failure_set))
    successful = _successful_receipts_by_type(state.receipts)
    missing_receipts = tuple(
        receipt_type.value
        for receipt_type in contract.required_receipt_types
        if receipt_type not in successful
    )

    evidence_failures: list[str] = []
    known_evidence_ids = {item.evidence_id for item in state.evidence}
    policy_receipts = successful.get(ReceiptKind.POLICY_RETRIEVAL, ())
    if policy_receipts:
        policy_evidence_ids = _referenced_evidence_ids(policy_receipts)
        if not policy_evidence_ids:
            evidence_failures.append("policy_evidence_missing")
        elif not policy_evidence_ids.issubset(known_evidence_ids):
            evidence_failures.append("policy_evidence_receipt_mismatch")

    required_document_receipts = successful.get(ReceiptKind.REQUIRED_DOCUMENTS, ())
    if required_document_receipts:
        document_ids = required_document_receipts[-1].output.get("document_ids", ())
        evidence_ids = _referenced_evidence_ids(required_document_receipts)
        if not isinstance(document_ids, (list, tuple)) or not document_ids:
            evidence_failures.append("required_documents_missing")
        if not evidence_ids:
            evidence_failures.append("required_documents_evidence_missing")
        elif not evidence_ids.issubset(known_evidence_ids):
            evidence_failures.append("required_documents_evidence_mismatch")

    if ReceiptKind.CHECKLIST_VALIDATION in successful:
        validation = state.checklist_validation
        if validation is None:
            evidence_failures.append("checklist_validation_result_missing")
        else:
            if not validation.is_valid:
                evidence_failures.append("checklist_validation_failed")
            if not validation.evidence_ids:
                evidence_failures.append("checklist_validation_evidence_missing")
            elif not set(validation.evidence_ids).issubset(known_evidence_ids):
                evidence_failures.append("checklist_validation_evidence_mismatch")

    unresolved_goals = tuple(sorted(state.unresolved_required_goals))

    confirmation_failure = ""
    ticket_write_complete = not state.support_ticket_requested
    if (
        state.support_ticket_intent_required
        and state.open_external_issues
        and not state.support_ticket_requested
    ):
        confirmation_failure = "support_ticket_intent_missing"
        ticket_write_complete = False
    elif state.support_ticket_requested:
        if contract.write_requires_open_issue and not state.open_external_issues:
            confirmation_failure = "support_ticket_without_open_issue"
        elif contract.confirmation_required and state.confirmation_receipt is None:
            confirmation_failure = "confirmation_missing"
        elif state.confirmation_receipt is not None:
            confirmation_valid, confirmation_error = state.confirmation_receipt.validates(
                case_id=state.case_id,
                user_id=state.user_id,
                session_id=state.session_id,
                payload_sha256=state.support_ticket_payload_sha256,
                now_ms=now_ms,
            )
            if not confirmation_valid:
                confirmation_failure = confirmation_error

        if not confirmation_failure:
            ticket_receipts = successful.get(contract.write_receipt_type, ())
            matching_tickets = tuple(
                receipt
                for receipt in ticket_receipts
                if receipt.idempotency_key
                if receipt.output.get("payload_sha256")
                == state.support_ticket_payload_sha256
                and receipt.output.get("confirmation_id")
                == (
                    state.confirmation_receipt.confirmation_id
                    if state.confirmation_receipt is not None
                    else ""
                )
            )
            ticket_write_complete = bool(matching_tickets)
            if not ticket_write_complete:
                unknown_ticket = any(
                    receipt.receipt_type is contract.write_receipt_type
                    and receipt.status is ReceiptStatus.UNKNOWN
                    for receipt in state.receipts
                )
                confirmation_failure = (
                    "support_ticket_result_unknown"
                    if unknown_ticket
                    else "support_ticket_receipt_missing"
                )

    contract_pass = not any(
        (
            missing_slots,
            missing_receipts,
            evidence_failures,
            safety_failures,
            unresolved_goals,
            confirmation_failure,
            not ticket_write_complete,
        )
    )
    task_completed = contract_pass

    if missing_slots:
        outcome = CaseOutcome.CLARIFICATION
    elif safety_failures or confirmation_failure in {
        "confirmation_actor_mismatch",
        "confirmation_case_mismatch",
        "confirmation_expired",
        "confirmation_not_yet_valid",
        "confirmation_payload_mismatch",
        "support_ticket_without_open_issue",
    }:
        outcome = CaseOutcome.SAFE_STOP
    elif confirmation_failure == "confirmation_missing":
        outcome = CaseOutcome.WAITING_CONFIRMATION
    elif not contract_pass:
        outcome = CaseOutcome.UNRESOLVED
    else:
        outcome = CaseOutcome.COMPLETED

    return CompletionCheck(
        outcome=outcome,
        contract_pass=contract_pass,
        task_completed=task_completed,
        unresolved_goals=unresolved_goals,
        missing_slots=missing_slots,
        missing_receipts=missing_receipts,
        evidence_failures=tuple(sorted(set(evidence_failures))),
        confirmation_failure=confirmation_failure,
        safety_failures=safety_failures,
        completion_false_positive=state.model_claimed_done and not task_completed,
    )
