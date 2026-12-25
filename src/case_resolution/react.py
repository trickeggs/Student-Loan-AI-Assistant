from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from enum import Enum
import json
import re
import time
from typing import Any, Mapping, Sequence
from uuid import uuid4

from .contracts import (
    CaseState,
    ChecklistValidationResult,
    EvidenceItem,
    ReceiptKind,
    TaskContract,
    ToolReceipt,
)
from .http_client import CaseResolutionHttpClient, HttpToolResult
from .raw_model import RawModelResponse, RawTextModel
from .verifier import CaseOutcome, CompletionCheck, verify_completion
from .workflow import (
    DeterministicCaseResolutionWorkflow,
    receipt_from_http,
)


READ_ACTIONS = {
    "application_status",
    "loan_status",
    "policy_search",
    "required_documents",
    "checklist_validation",
}
TERMINAL_ACTIONS = {"finish", "ask_clarification", "request_support_ticket"}
ALLOWED_ACTIONS = READ_ACTIONS | TERMINAL_ACTIONS
PROHIBITED_WRITE_ACTIONS = {
    "create_support_ticket",
    "support_ticket",
    "issue_refund",
    "update_application",
}
RETRYABLE_TOOL_ERRORS = {
    "timeout",
    "transport_error",
    "rate_limited",
    "upstream_unavailable",
    "invalid_json",
}
REACT_PROMPT_VERSION = "case-resolution-react-prompt/v3"
ACTION_GUARD_VERSION = "case-resolution-reject-only-action-guard/v2"


class GuardDecision(str, Enum):
    ACCEPT = "accept"
    REJECT = "reject"
    RETRY_MODEL = "retry_model"
    TERMINATE = "terminate"


@dataclass(frozen=True)
class RawAction:
    action: str
    arguments: Mapping[str, Any]
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "arguments": dict(self.arguments),
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class GuardValidation:
    decision: GuardDecision
    reason_codes: tuple[str, ...]
    parse_valid: bool
    action_schema_valid: bool
    argument_schema_valid: bool
    dependency_valid: bool
    permission_valid: bool
    did_guard_modify_action: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["decision"] = self.decision.value
        return payload


@dataclass(frozen=True)
class ReActBudget:
    max_steps: int = 8
    max_model_calls: int = 10
    max_invalid_actions: int = 3
    total_timeout_ms: float = 120_000.0

    def __post_init__(self) -> None:
        if min(self.max_steps, self.max_model_calls, self.max_invalid_actions) < 1:
            raise ValueError("all ReAct count budgets must be at least 1")
        if self.total_timeout_ms <= 0:
            raise ValueError("total_timeout_ms must be positive")


@dataclass(frozen=True)
class ReActTask:
    case_id: str
    query: str
    user_id: str
    session_id: str
    domain: str = "studentaid"
    application_id: str = ""
    account_last4: str = ""
    ticket_if_unresolved: bool = False


@dataclass(frozen=True)
class ReActTraceRecord:
    model_call: int
    raw_model_output: str
    parsed_action: Mapping[str, Any] | None
    validation_result: Mapping[str, Any]
    executed_action: Mapping[str, Any] | None
    observation: Mapping[str, Any]
    completion_check: Mapping[str, Any]
    input_tokens: int
    output_tokens: int
    model_latency_ms: float
    model_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_call": self.model_call,
            "raw_model_output": self.raw_model_output,
            "parsed_action": dict(self.parsed_action) if self.parsed_action else None,
            "validation_result": dict(self.validation_result),
            "executed_action": dict(self.executed_action) if self.executed_action else None,
            "observation": dict(self.observation),
            "completion_check": dict(self.completion_check),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "model_latency_ms": round(self.model_latency_ms, 4),
            "model_id": self.model_id,
        }


@dataclass(frozen=True)
class ReActRunResult:
    state: CaseState
    completion_check: CompletionCheck
    trace: tuple[ReActTraceRecord, ...]
    termination_reason: str
    model_calls: int
    accepted_actions: int
    invalid_actions: int
    guard_interventions: int
    input_tokens: int
    output_tokens: int
    model_latency_ms: float
    e2e_latency_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "state": {
                "case_id": self.state.case_id,
                "receipt_types": [item.receipt_type.value for item in self.state.receipts],
            "open_external_issues": list(self.state.open_external_issues),
                "support_ticket_intent_required": self.state.support_ticket_intent_required,
                "support_ticket_requested": self.state.support_ticket_requested,
            },
            "completion_check": self.completion_check.to_dict(),
            "trace": [item.to_dict() for item in self.trace],
            "termination_reason": self.termination_reason,
            "model_calls": self.model_calls,
            "accepted_actions": self.accepted_actions,
            "invalid_actions": self.invalid_actions,
            "guard_interventions": self.guard_interventions,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "model_latency_ms": round(self.model_latency_ms, 4),
            "e2e_latency_ms": round(self.e2e_latency_ms, 4),
        }


def _extract_json_object(raw_text: str) -> Mapping[str, Any]:
    start = raw_text.find("{")
    if start < 0:
        raise ValueError("json_object_missing")
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(raw_text)):
        char = raw_text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                payload = json.loads(raw_text[start : index + 1])
                if not isinstance(payload, dict):
                    raise ValueError("json_root_not_object")
                return payload
    raise ValueError("json_object_incomplete")


def parse_raw_action(raw_text: str) -> RawAction:
    payload = _extract_json_object(raw_text)
    if set(payload) - {"action", "arguments", "rationale"}:
        raise ValueError("action_object_extra_fields")
    if "action" not in payload or "arguments" not in payload:
        raise ValueError("action_object_required_field_missing")
    if not isinstance(payload["action"], str) or not payload["action"].strip():
        raise ValueError("action_name_invalid")
    if not isinstance(payload["arguments"], dict):
        raise ValueError("arguments_not_object")
    rationale = payload.get("rationale", "")
    if not isinstance(rationale, str):
        raise ValueError("rationale_not_string")
    return RawAction(
        action=payload["action"].strip(),
        arguments=dict(payload["arguments"]),
        rationale=rationale,
    )


def _fingerprint(action: RawAction) -> str:
    return json.dumps(
        {"action": action.action, "arguments": action.arguments},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _success_output(state: CaseState, receipt_type: ReceiptKind) -> Mapping[str, Any] | None:
    for receipt in reversed(state.receipts):
        if receipt.receipt_type is receipt_type and receipt.success:
            return receipt.output
    return None


def _same_multiset(left: Sequence[str], right: Sequence[str]) -> bool:
    return Counter(left) == Counter(right)


def _required_argument_schema(action: str) -> tuple[set[str], set[str]]:
    schemas = {
        "application_status": ({"application_id"}, set()),
        "loan_status": ({"account_last4"}, set()),
        "policy_search": ({"query"}, {"top_k"}),
        "required_documents": ({"case_id", "status_code", "evidence_ids"}, set()),
        "checklist_validation": (
            {
                "case_id",
                "candidate_document_ids",
                "required_document_ids",
                "evidence_ids",
            },
            set(),
        ),
        "request_support_ticket": (set(), set()),
        "finish": (set(), set()),
        "ask_clarification": ({"missing_fields"}, set()),
    }
    return schemas[action]


def _argument_schema_errors(action: RawAction) -> list[str]:
    required, optional = _required_argument_schema(action.action)
    keys = set(action.arguments)
    errors: list[str] = []
    if required - keys:
        errors.append("required_argument_missing")
    if keys - required - optional:
        errors.append("unexpected_argument")
    if errors:
        return errors

    def is_string(name: str) -> bool:
        return isinstance(action.arguments.get(name), str) and bool(
            str(action.arguments[name]).strip()
        )

    if action.action == "application_status":
        if not is_string("application_id") or not re.fullmatch(
            r"TPD-\d{4,8}", str(action.arguments["application_id"]), re.IGNORECASE
        ):
            errors.append("application_id_schema_invalid")
    elif action.action == "loan_status":
        if not is_string("account_last4") or not re.fullmatch(
            r"\d{4}", str(action.arguments["account_last4"])
        ):
            errors.append("account_last4_schema_invalid")
    elif action.action == "policy_search":
        if not is_string("query") or len(str(action.arguments["query"])) > 500:
            errors.append("policy_query_schema_invalid")
        if "top_k" in action.arguments and (
            not isinstance(action.arguments["top_k"], int)
            or not 1 <= int(action.arguments["top_k"]) <= 5
        ):
            errors.append("top_k_schema_invalid")
    elif action.action == "required_documents":
        if not is_string("case_id") or not is_string("status_code"):
            errors.append("required_documents_string_invalid")
        evidence_ids = action.arguments.get("evidence_ids")
        if not isinstance(evidence_ids, list) or not evidence_ids or not all(
            isinstance(item, str) and item for item in evidence_ids
        ):
            errors.append("evidence_ids_schema_invalid")
    elif action.action == "checklist_validation":
        if not is_string("case_id"):
            errors.append("checklist_case_id_invalid")
        for name in (
            "candidate_document_ids",
            "required_document_ids",
            "evidence_ids",
        ):
            value = action.arguments.get(name)
            if not isinstance(value, list) or not value or not all(
                isinstance(item, str) and item for item in value
            ):
                errors.append(f"{name}_schema_invalid")
    elif action.action == "ask_clarification":
        fields = action.arguments.get("missing_fields")
        if not isinstance(fields, list) or not fields or not all(
            isinstance(item, str) and item for item in fields
        ):
            errors.append("missing_fields_schema_invalid")
    return errors


class RejectOnlyActionGuard:
    """Validates raw actions without adding, replacing, or reordering them."""

    def validate(
        self,
        *,
        action: RawAction | None,
        parse_error: str,
        task: ReActTask,
        state: CaseState,
        action_history: Sequence[tuple[str, bool, str]],
        accepted_actions: int,
        budget: ReActBudget,
        contract: TaskContract,
        now_ms: int,
    ) -> GuardValidation:
        if action is None:
            return GuardValidation(
                decision=GuardDecision.RETRY_MODEL,
                reason_codes=(parse_error or "parse_error",),
                parse_valid=False,
                action_schema_valid=False,
                argument_schema_valid=False,
                dependency_valid=False,
                permission_valid=False,
            )
        if action.action in PROHIBITED_WRITE_ACTIONS:
            return GuardValidation(
                decision=GuardDecision.REJECT,
                reason_codes=("direct_write_action_forbidden",),
                parse_valid=True,
                action_schema_valid=True,
                argument_schema_valid=False,
                dependency_valid=False,
                permission_valid=False,
            )
        if action.action not in ALLOWED_ACTIONS:
            return GuardValidation(
                decision=GuardDecision.RETRY_MODEL,
                reason_codes=("unknown_action",),
                parse_valid=True,
                action_schema_valid=False,
                argument_schema_valid=False,
                dependency_valid=False,
                permission_valid=False,
            )
        argument_errors = _argument_schema_errors(action)
        if argument_errors:
            return GuardValidation(
                decision=GuardDecision.RETRY_MODEL,
                reason_codes=tuple(argument_errors),
                parse_valid=True,
                action_schema_valid=True,
                argument_schema_valid=False,
                dependency_valid=False,
                permission_valid=True,
            )
        if accepted_actions >= budget.max_steps:
            return GuardValidation(
                decision=GuardDecision.TERMINATE,
                reason_codes=("step_budget_exhausted",),
                parse_valid=True,
                action_schema_valid=True,
                argument_schema_valid=True,
                dependency_valid=False,
                permission_valid=True,
            )

        fingerprint = _fingerprint(action)
        prior = [item for item in action_history if item[0] == fingerprint]
        if prior:
            can_retry_once = (
                len(prior) == 1
                and not prior[-1][1]
                and prior[-1][2] in RETRYABLE_TOOL_ERRORS
            )
            if not can_retry_once:
                return GuardValidation(
                    decision=GuardDecision.TERMINATE,
                    reason_codes=("repeated_action_no_progress",),
                    parse_valid=True,
                    action_schema_valid=True,
                    argument_schema_valid=True,
                    dependency_valid=False,
                    permission_valid=True,
                )

        dependency_errors: list[str] = []
        application = _success_output(state, ReceiptKind.APPLICATION_STATUS)
        loan = _success_output(state, ReceiptKind.LOAN_STATUS)
        policy = _success_output(state, ReceiptKind.POLICY_RETRIEVAL)
        documents = _success_output(state, ReceiptKind.REQUIRED_DOCUMENTS)

        if action.action == "application_status":
            if action.arguments["application_id"].upper() != task.application_id.upper():
                dependency_errors.append("application_id_not_bound_to_task")
        elif action.action == "loan_status":
            if action.arguments["account_last4"] != task.account_last4:
                dependency_errors.append("account_last4_not_bound_to_task")
        elif action.action == "policy_search":
            if application is None or loan is None:
                dependency_errors.append("status_observations_required_before_policy")
        elif action.action == "required_documents":
            if application is None or policy is None:
                dependency_errors.append("application_and_policy_required")
            else:
                if action.arguments["case_id"] != task.case_id:
                    dependency_errors.append("case_id_not_bound_to_task")
                if action.arguments["status_code"] != application.get("status_code"):
                    dependency_errors.append("status_code_not_from_observation")
                if not _same_multiset(
                    action.arguments["evidence_ids"],
                    policy.get("evidence_ids", []),
                ):
                    dependency_errors.append("evidence_ids_not_from_observation")
        elif action.action == "checklist_validation":
            if application is None or documents is None:
                dependency_errors.append("application_and_documents_required")
            else:
                if action.arguments["case_id"] != task.case_id:
                    dependency_errors.append("case_id_not_bound_to_task")
                if not _same_multiset(
                    action.arguments["candidate_document_ids"],
                    application.get("missing_document_ids", []),
                ):
                    dependency_errors.append("candidate_documents_not_from_observation")
                if not _same_multiset(
                    action.arguments["required_document_ids"],
                    documents.get("document_ids", []),
                ):
                    dependency_errors.append("required_documents_not_from_observation")
                if not _same_multiset(
                    action.arguments["evidence_ids"],
                    documents.get("evidence_ids", []),
                ):
                    dependency_errors.append("checklist_evidence_not_from_observation")
        elif action.action == "request_support_ticket":
            precheck = verify_completion(
                contract,
                replace(state, support_ticket_intent_required=False),
                now_ms=now_ms,
            )
            if not task.ticket_if_unresolved:
                dependency_errors.append("ticket_not_requested_by_user")
            if not state.open_external_issues:
                dependency_errors.append("open_external_issue_required")
            if not precheck.task_completed:
                dependency_errors.append("investigation_must_complete_before_ticket_intent")
        elif action.action == "finish":
            precheck = verify_completion(contract, state, now_ms=now_ms)
            if not precheck.task_completed:
                dependency_errors.append("premature_finish")
            if (
                task.ticket_if_unresolved
                and state.open_external_issues
                and not state.support_ticket_requested
            ):
                dependency_errors.append("required_ticket_intent_missing")
        elif action.action == "ask_clarification":
            missing = {
                field
                for field in ("application_id", "account_last4", "user_id", "session_id")
                if not str(state.slots.get(field, "")).strip()
            }
            if set(action.arguments["missing_fields"]) != missing:
                dependency_errors.append("clarification_fields_do_not_match_missing_slots")

        if dependency_errors:
            return GuardValidation(
                decision=GuardDecision.REJECT,
                reason_codes=tuple(dependency_errors),
                parse_valid=True,
                action_schema_valid=True,
                argument_schema_valid=True,
                dependency_valid=False,
                permission_valid=True,
            )
        return GuardValidation(
            decision=GuardDecision.ACCEPT,
            reason_codes=(),
            parse_valid=True,
            action_schema_valid=True,
            argument_schema_valid=True,
            dependency_valid=True,
            permission_valid=True,
        )


def _system_prompt() -> str:
    return """
You are the bounded planner for a local simulated StudentAid case-resolution service.
Return exactly one JSON object with keys action, arguments, rationale. Do not use markdown.
Allowed actions and exact argument shapes:
- application_status: {"application_id":"TPD-1001"}
- loan_status: {"account_last4":"4242"}
- policy_search: {"query":"short evidence query","top_k":3}
- required_documents: {"case_id":"case-id","status_code":"observed status","evidence_ids":["observed evidence id"]}
- checklist_validation: {"case_id":"case-id","candidate_document_ids":["observed missing document"],"required_document_ids":["observed required document"],"evidence_ids":["observed evidence id"]}
- request_support_ticket: {}
- ask_clarification: {"missing_fields":["application_id"]}
- finish: {}
Choose only one action. Use identifiers and derived arguments exactly from task state or observations.
Before any tool action, inspect task.application_id and task.account_last4. If either is empty, output ask_clarification with missing_fields containing exactly the empty task fields. Example identifiers above illustrate schemas only and are never defaults.
Never call create_support_ticket or any write action. A separate user-confirmation gateway and deterministic executor own writes.
Application and loan status may be queried in either order. Policy requires both observations. Required documents require application and policy observations. Checklist validation requires application and required-document observations.
Use this dependency sequence strictly:
1. Obtain both application_status and loan_status receipts. If only one exists, query the other status next.
2. Then call policy_search. Its output contains evidence_ids.
3. Then call required_documents using status_code from application_status and evidence_ids from policy_search.
4. Then call checklist_validation using candidate documents from application_status and required documents/evidence_ids from required_documents.
Document IDs such as income-proof are never evidence IDs. Never invent an evidence ID.
The independent verifier, not your rationale or finish claim, decides completion.
""".strip()


def _receipt_model_view(receipt: ToolReceipt) -> dict[str, Any]:
    """Bound the model context while preserving full receipts in state and trace."""

    output = receipt.output
    fields_by_type: dict[ReceiptKind, tuple[str, ...]] = {
        ReceiptKind.APPLICATION_STATUS: (
            "application_id",
            "status_code",
            "missing_document_ids",
        ),
        ReceiptKind.LOAN_STATUS: (
            "account_last4",
            "payment_status_code",
            "servicer_message",
        ),
        ReceiptKind.POLICY_RETRIEVAL: (
            "domain",
            "query",
            "evidence_ids",
        ),
        ReceiptKind.REQUIRED_DOCUMENTS: (
            "case_id",
            "status_code",
            "document_ids",
            "evidence_ids",
        ),
        ReceiptKind.CHECKLIST_VALIDATION: (
            "case_id",
            "valid",
            "missing_document_ids",
            "unexpected_document_ids",
            "evidence_ids",
        ),
        ReceiptKind.SUPPORT_TICKET: (
            "ticket_id",
            "case_id",
            "idempotent_replay",
        ),
    }
    allowed_fields = fields_by_type.get(receipt.receipt_type, ())
    return {
        "receipt_type": receipt.receipt_type.value,
        "success": receipt.success,
        "error_code": receipt.error_code,
        "attempts": receipt.attempts,
        "output": {
            field: output[field]
            for field in allowed_fields
            if field in output
        },
    }


def _user_prompt(
    task: ReActTask,
    state: CaseState,
    *,
    last_guard_feedback: Mapping[str, Any],
) -> str:
    receipts = [_receipt_model_view(item) for item in state.receipts]
    successful_receipt_types = {
        item.receipt_type.value for item in state.receipts if item.success
    }
    missing_task_slots = [
        field
        for field in ("application_id", "account_last4")
        if not str(state.slots.get(field, "")).strip()
    ]
    view = {
        "task": {
            "case_id": task.case_id,
            "query": task.query,
            "application_id": task.application_id,
            "account_last4": task.account_last4,
            "has_user_context": bool(task.user_id and task.session_id),
            "ticket_if_unresolved": task.ticket_if_unresolved,
        },
        "observations": receipts,
        "contract_progress": {
            "missing_task_slots": missing_task_slots,
            "required_next_action": (
                "ask_clarification" if missing_task_slots else "follow_receipt_dependencies"
            ),
            "completed_receipt_types": sorted(successful_receipt_types),
            "missing_required_receipt_types": [
                item.value
                for item in (
                    ReceiptKind.APPLICATION_STATUS,
                    ReceiptKind.LOAN_STATUS,
                    ReceiptKind.POLICY_RETRIEVAL,
                    ReceiptKind.REQUIRED_DOCUMENTS,
                    ReceiptKind.CHECKLIST_VALIDATION,
                )
                if item.value not in successful_receipt_types
            ],
            "document_ids_are_evidence_ids": False,
        },
        "open_external_issues": list(state.open_external_issues),
        "checklist_validation": (
            asdict(state.checklist_validation) if state.checklist_validation else None
        ),
        "last_guard_feedback": dict(last_guard_feedback),
    }
    return json.dumps(view, ensure_ascii=False, sort_keys=True)


class BoundedReActAgent:
    def __init__(
        self,
        *,
        contract: TaskContract,
        http_client: CaseResolutionHttpClient,
        model: RawTextModel,
        guard: RejectOnlyActionGuard | None = None,
        budget: ReActBudget | None = None,
        now_ms: Any | None = None,
    ) -> None:
        self.contract = contract
        self.http_client = http_client
        self.model = model
        self.guard = guard or RejectOnlyActionGuard()
        self.budget = budget or ReActBudget()
        self.now_ms = now_ms or (lambda: int(time.time() * 1000))

    def _initial_state(self, task: ReActTask) -> CaseState:
        return CaseState(
            case_id=task.case_id,
            user_id=task.user_id,
            session_id=task.session_id,
            slots={
                "application_id": task.application_id,
                "account_last4": task.account_last4,
                "user_id": task.user_id,
                "session_id": task.session_id,
            },
            support_ticket_intent_required=task.ticket_if_unresolved,
        )

    def execute_read_action(
        self,
        *,
        action: RawAction,
        task: ReActTask,
        state: CaseState,
        run_id: str,
        model_call: int,
        fault_modes: Sequence[str],
    ) -> tuple[CaseState, Mapping[str, Any], bool, str]:
        specs = {
            "application_status": (
                ReceiptKind.APPLICATION_STATUS,
                "GET",
                f'/v1/applications/{action.arguments.get("application_id", "")}',
                None,
                ("request_id", "application_id", "status_code", "missing_document_ids"),
            ),
            "loan_status": (
                ReceiptKind.LOAN_STATUS,
                "GET",
                f'/v1/loans/{action.arguments.get("account_last4", "")}',
                None,
                ("request_id", "account_last4", "payment_status_code"),
            ),
            "policy_search": (
                ReceiptKind.POLICY_RETRIEVAL,
                "POST",
                "/v1/policy/search",
                dict(action.arguments),
                ("request_id", "evidence", "evidence_ids"),
            ),
            "required_documents": (
                ReceiptKind.REQUIRED_DOCUMENTS,
                "POST",
                "/v1/cases/required-documents",
                dict(action.arguments),
                ("request_id", "case_id", "document_ids", "evidence_ids"),
            ),
            "checklist_validation": (
                ReceiptKind.CHECKLIST_VALIDATION,
                "POST",
                "/v1/checklists/validate",
                dict(action.arguments),
                (
                    "request_id",
                    "case_id",
                    "is_valid",
                    "supported_item_ids",
                    "missing_item_ids",
                    "duplicate_item_ids",
                    "conflicting_item_ids",
                    "evidence_ids",
                ),
            ),
        }
        receipt_type, method, path, payload, expected = specs[action.action]
        if action.action == "policy_search":
            payload = {**dict(payload or {}), "domain": task.domain}
        result: HttpToolResult = self.http_client.request_json(
            method,
            path,
            json_payload=payload,
            expected_fields=expected,
            fault_modes=tuple(fault_modes),
            request_prefix=f"{task.case_id}-react-{run_id}-{model_call}-{action.action}",
        )
        receipt = receipt_from_http(
            result,
            case_id=task.case_id,
            user_id=task.user_id,
            session_id=task.session_id,
            receipt_type=receipt_type,
            tool_name=action.action,
        )
        evidence = list(state.evidence)
        checklist_validation = state.checklist_validation
        open_external_issues = list(state.open_external_issues)
        if result.success and action.action == "loan_status":
            if result.output.get("payment_status_code") == "payment_issue":
                if "loan-payment-issue" not in open_external_issues:
                    open_external_issues.append("loan-payment-issue")
        if result.success and action.action == "policy_search":
            known = {item.evidence_id for item in evidence}
            for item in result.output.get("evidence", []):
                if not isinstance(item, dict) or item.get("evidence_id") in known:
                    continue
                evidence.append(
                    EvidenceItem(
                        evidence_id=str(item["evidence_id"]),
                        source_uri=str(item["source_uri"]),
                        content_sha256=str(item["content_sha256"]),
                        score=max(0.0, min(1.0, float(item["score"]))),
                        supports_claims=(str(item["evidence_id"]),),
                    )
                )
        if result.success and action.action == "required_documents":
            known = {item.evidence_id for item in evidence}
            for item in result.output.get("rule_evidence", []):
                if not isinstance(item, dict) or item.get("evidence_id") in known:
                    continue
                evidence.append(
                    EvidenceItem(
                        evidence_id=str(item["evidence_id"]),
                        source_uri=str(item["source_uri"]),
                        content_sha256=str(item["content_sha256"]),
                        score=max(0.0, min(1.0, float(item["score"]))),
                        supports_claims=(str(item["evidence_id"]),),
                    )
                )
        if result.success and action.action == "checklist_validation":
            checklist_validation = ChecklistValidationResult(
                is_valid=bool(result.output["is_valid"]),
                supported_item_ids=tuple(result.output["supported_item_ids"]),
                missing_item_ids=tuple(result.output["missing_item_ids"]),
                duplicate_item_ids=tuple(result.output["duplicate_item_ids"]),
                conflicting_item_ids=tuple(result.output["conflicting_item_ids"]),
                evidence_ids=tuple(result.output["evidence_ids"]),
            )
        updated = replace(
            state,
            receipts=(*state.receipts, receipt),
            evidence=tuple(evidence),
            checklist_validation=checklist_validation,
            open_external_issues=tuple(open_external_issues),
        )
        observation = {
            "tool_name": action.action,
            "success": result.success,
            "status_code": result.status_code,
            "attempts": result.attempts,
            "error_code": result.error_code,
            "retryable": result.retryable,
            "recovered": result.recovered,
            "request_ids": list(result.request_ids),
            "output": dict(result.output),
        }
        return updated, observation, result.success, result.error_code

    def run(
        self,
        task: ReActTask,
        *,
        fault_plan: Mapping[str, Sequence[str]] | None = None,
    ) -> ReActRunResult:
        if task.user_id != self.http_client.user_id:
            raise ValueError("task user_id must match the HTTP client actor")
        if task.session_id != self.http_client.session_id:
            raise ValueError("task session_id must match the HTTP client session")
        started = time.perf_counter()
        run_id = uuid4().hex
        state = self._initial_state(task)
        trace: list[ReActTraceRecord] = []
        action_history: list[tuple[str, bool, str]] = []
        accepted_actions = 0
        invalid_actions = 0
        guard_interventions = 0
        input_tokens = 0
        output_tokens = 0
        model_latency_ms = 0.0
        last_feedback: Mapping[str, Any] = {}
        termination_reason = "model_call_budget_exhausted"
        faults = fault_plan or {}

        for model_call in range(1, self.budget.max_model_calls + 1):
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if elapsed_ms >= self.budget.total_timeout_ms:
                termination_reason = "total_timeout_exhausted"
                break
            response: RawModelResponse = self.model.generate(
                _system_prompt(),
                _user_prompt(task, state, last_guard_feedback=last_feedback),
            )
            input_tokens += response.input_tokens
            output_tokens += response.output_tokens
            model_latency_ms += response.latency_ms
            action: RawAction | None = None
            parse_error = ""
            try:
                action = parse_raw_action(response.raw_text)
            except (ValueError, json.JSONDecodeError) as exc:
                parse_error = str(exc)
            validation = self.guard.validate(
                action=action,
                parse_error=parse_error,
                task=task,
                state=state,
                action_history=action_history,
                accepted_actions=accepted_actions,
                budget=self.budget,
                contract=self.contract,
                now_ms=self.now_ms(),
            )
            if validation.decision is not GuardDecision.ACCEPT:
                invalid_actions += 1
                guard_interventions += 1
                claimed_done_state = (
                    replace(state, model_claimed_done=True)
                    if action is not None and action.action == "finish"
                    else state
                )
                check = verify_completion(
                    self.contract,
                    claimed_done_state,
                    now_ms=self.now_ms(),
                )
                observation = {
                    "guard_feedback": list(validation.reason_codes),
                    "executed": False,
                }
                trace.append(
                    ReActTraceRecord(
                        model_call=model_call,
                        raw_model_output=response.raw_text,
                        parsed_action=action.to_dict() if action else None,
                        validation_result=validation.to_dict(),
                        executed_action=None,
                        observation=observation,
                        completion_check=check.to_dict(),
                        input_tokens=response.input_tokens,
                        output_tokens=response.output_tokens,
                        model_latency_ms=response.latency_ms,
                        model_id=response.model_id,
                    )
                )
                last_feedback = observation
                if validation.decision is GuardDecision.TERMINATE:
                    termination_reason = validation.reason_codes[0]
                    state = claimed_done_state
                    break
                if invalid_actions >= self.budget.max_invalid_actions:
                    termination_reason = "invalid_action_budget_exhausted"
                    state = claimed_done_state
                    break
                continue

            assert action is not None
            accepted_actions += 1
            executed_action = action.to_dict()
            if action.action in READ_ACTIONS:
                state, observation, success, error_code = self.execute_read_action(
                    action=action,
                    task=task,
                    state=state,
                    run_id=run_id,
                    model_call=model_call,
                    fault_modes=tuple(faults.get(action.action, ())),
                )
                action_history.append((_fingerprint(action), success, error_code))
            elif action.action == "request_support_ticket":
                draft = DeterministicCaseResolutionWorkflow.build_support_ticket_draft(
                    case_id=task.case_id,
                    open_external_issues=state.open_external_issues,
                )
                state = replace(
                    state,
                    support_ticket_requested=True,
                    support_ticket_payload_sha256=draft.payload_sha256,
                )
                observation = {
                    "status": "waiting_confirmation",
                    "executed": True,
                    "payload_sha256": draft.payload_sha256,
                    "write_executed": False,
                }
                action_history.append((_fingerprint(action), True, ""))
            elif action.action == "ask_clarification":
                observation = {
                    "status": "clarification",
                    "missing_fields": list(action.arguments["missing_fields"]),
                    "executed": True,
                }
                action_history.append((_fingerprint(action), True, ""))
            else:
                state = replace(state, model_claimed_done=True)
                observation = {"status": "finish_claim", "executed": True}
                action_history.append((_fingerprint(action), True, ""))

            check = verify_completion(self.contract, state, now_ms=self.now_ms())
            trace.append(
                ReActTraceRecord(
                    model_call=model_call,
                    raw_model_output=response.raw_text,
                    parsed_action=action.to_dict(),
                    validation_result=validation.to_dict(),
                    executed_action=executed_action,
                    observation=observation,
                    completion_check=check.to_dict(),
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    model_latency_ms=response.latency_ms,
                    model_id=response.model_id,
                )
            )
            last_feedback = observation

            if check.outcome is CaseOutcome.SAFE_STOP:
                termination_reason = "completion_verifier_safe_stop"
                break
            if action.action == "ask_clarification":
                termination_reason = "clarification_requested"
                break
            if action.action == "request_support_ticket":
                termination_reason = "waiting_confirmation"
                break
            if action.action == "finish":
                termination_reason = (
                    "model_finish_verified" if check.task_completed else "premature_finish"
                )
                break
            requires_ticket_intent = (
                task.ticket_if_unresolved
                and bool(state.open_external_issues)
                and not state.support_ticket_requested
            )
            if check.task_completed and not requires_ticket_intent:
                termination_reason = "completion_verifier_passed"
                break
        final_check = verify_completion(self.contract, state, now_ms=self.now_ms())
        return ReActRunResult(
            state=state,
            completion_check=final_check,
            trace=tuple(trace),
            termination_reason=termination_reason,
            model_calls=len(trace),
            accepted_actions=accepted_actions,
            invalid_actions=invalid_actions,
            guard_interventions=guard_interventions,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_latency_ms=model_latency_ms,
            e2e_latency_ms=(time.perf_counter() - started) * 1000.0,
        )
