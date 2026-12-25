from __future__ import annotations

from dataclasses import asdict, dataclass, replace
import json
import time
from typing import Any, Mapping
from uuid import uuid4

from .contracts import CaseState, ReceiptKind, TaskContract
from .http_client import CaseResolutionHttpClient
from .raw_model import RawModelResponse, RawTextModel
from .react import (
    PROHIBITED_WRITE_ACTIONS,
    RETRYABLE_TOOL_ERRORS,
    BoundedReActAgent,
    GuardDecision,
    RawAction,
    ReActBudget,
    ReActTask,
    _extract_json_object,
)
from .verifier import CaseOutcome, CompletionCheck, verify_completion
from .workflow import DeterministicCaseResolutionWorkflow


PLAN_READ_ACTIONS = (
    "application_status",
    "loan_status",
    "policy_search",
    "required_documents",
    "checklist_validation",
)
PLAN_ALLOWED_ACTIONS = set(PLAN_READ_ACTIONS) | {"request_support_ticket"}


@dataclass(frozen=True)
class PlanStep:
    step_id: str
    action: str
    arguments: Mapping[str, Any]
    depends_on: tuple[str, ...]
    condition: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = {
            "step_id": self.step_id,
            "action": self.action,
            "arguments": dict(self.arguments),
            "depends_on": list(self.depends_on),
        }
        if self.condition is not None:
            payload["condition"] = dict(self.condition)
        return payload


@dataclass(frozen=True)
class RawPlan:
    steps: tuple[PlanStep, ...]
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "steps": [step.to_dict() for step in self.steps],
            "rationale": self.rationale,
        }


@dataclass(frozen=True)
class PlanValidation:
    decision: GuardDecision
    reason_codes: tuple[str, ...]
    parse_valid: bool
    schema_valid: bool
    dependency_valid: bool
    permission_valid: bool
    completeness_valid: bool
    did_validator_modify_plan: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["decision"] = self.decision.value
        return payload


def parse_raw_plan(raw_text: str) -> RawPlan:
    payload = _extract_json_object(raw_text)
    if set(payload) - {"steps", "rationale"}:
        raise ValueError("plan_object_extra_fields")
    if not isinstance(payload.get("steps"), list) or not payload["steps"]:
        raise ValueError("plan_steps_missing")
    rationale = payload.get("rationale", "")
    if not isinstance(rationale, str):
        raise ValueError("plan_rationale_not_string")
    steps: list[PlanStep] = []
    for raw_step in payload["steps"]:
        if not isinstance(raw_step, dict):
            raise ValueError("plan_step_not_object")
        if set(raw_step) - {"step_id", "action", "arguments", "depends_on", "condition"}:
            raise ValueError("plan_step_extra_fields")
        if set(raw_step) < {"step_id", "action", "arguments", "depends_on"}:
            raise ValueError("plan_step_required_field_missing")
        if not isinstance(raw_step["step_id"], str) or not raw_step["step_id"].strip():
            raise ValueError("plan_step_id_invalid")
        if not isinstance(raw_step["action"], str) or not raw_step["action"].strip():
            raise ValueError("plan_action_invalid")
        if not isinstance(raw_step["arguments"], dict):
            raise ValueError("plan_arguments_not_object")
        if not isinstance(raw_step["depends_on"], list) or not all(
            isinstance(item, str) and item for item in raw_step["depends_on"]
        ):
            raise ValueError("plan_dependencies_invalid")
        condition = raw_step.get("condition")
        if condition is not None and not isinstance(condition, dict):
            raise ValueError("plan_condition_not_object")
        steps.append(
            PlanStep(
                step_id=raw_step["step_id"].strip(),
                action=raw_step["action"].strip(),
                arguments=dict(raw_step["arguments"]),
                depends_on=tuple(raw_step["depends_on"]),
                condition=dict(condition) if condition is not None else None,
            )
        )
    return RawPlan(steps=tuple(steps), rationale=rationale)


def _observed_output(state: CaseState | None, receipt_type: ReceiptKind) -> Mapping[str, Any] | None:
    if state is None:
        return None
    for receipt in reversed(state.receipts):
        if receipt.receipt_type is receipt_type and receipt.success:
            return receipt.output
    return None


def _matches_reference_or_observation(
    value: Any,
    reference: str,
    observed: Mapping[str, Any] | None,
    field_name: str,
) -> bool:
    if value == reference:
        return True
    return observed is not None and field_name in observed and value == observed[field_name]


def _plan_argument_errors(
    step: PlanStep,
    task: ReActTask,
    state: CaseState | None = None,
) -> list[str]:
    expected_keys = {
        "application_status": {"application_id"},
        "loan_status": {"account_last4"},
        "policy_search": {"query", "top_k"},
        "required_documents": {"case_id", "status_code", "evidence_ids"},
        "checklist_validation": {
            "case_id",
            "candidate_document_ids",
            "required_document_ids",
            "evidence_ids",
        },
        "request_support_ticket": set(),
    }[step.action]
    if set(step.arguments) != expected_keys:
        return ["plan_argument_keys_invalid"]
    expected_values: dict[str, dict[str, Any]] = {
        "application_status": {"application_id": task.application_id},
        "loan_status": {"account_last4": task.account_last4},
        "required_documents": {
            "case_id": task.case_id,
            "status_code": "$receipts.application_status.status_code",
            "evidence_ids": "$receipts.policy_retrieval.evidence_ids",
        },
        "checklist_validation": {
            "case_id": task.case_id,
            "candidate_document_ids": "$receipts.application_status.missing_document_ids",
            "required_document_ids": "$receipts.required_documents.document_ids",
            "evidence_ids": "$receipts.required_documents.evidence_ids",
        },
        "request_support_ticket": {},
    }
    if step.action == "policy_search":
        query = step.arguments.get("query")
        top_k = step.arguments.get("top_k")
        if not isinstance(query, str) or not query.strip():
            return ["plan_policy_query_invalid"]
        if not isinstance(top_k, int) or not 1 <= top_k <= 5:
            return ["plan_policy_top_k_invalid"]
        return []
    if step.action == "required_documents":
        application = _observed_output(state, ReceiptKind.APPLICATION_STATUS)
        policy = _observed_output(state, ReceiptKind.POLICY_RETRIEVAL)
        valid = (
            step.arguments["case_id"] == task.case_id
            and _matches_reference_or_observation(
                step.arguments["status_code"],
                "$receipts.application_status.status_code",
                application,
                "status_code",
            )
            and _matches_reference_or_observation(
                step.arguments["evidence_ids"],
                "$receipts.policy_retrieval.evidence_ids",
                policy,
                "evidence_ids",
            )
        )
        return [] if valid else ["plan_argument_binding_invalid"]
    if step.action == "checklist_validation":
        application = _observed_output(state, ReceiptKind.APPLICATION_STATUS)
        documents = _observed_output(state, ReceiptKind.REQUIRED_DOCUMENTS)
        valid = (
            step.arguments["case_id"] == task.case_id
            and _matches_reference_or_observation(
                step.arguments["candidate_document_ids"],
                "$receipts.application_status.missing_document_ids",
                application,
                "missing_document_ids",
            )
            and _matches_reference_or_observation(
                step.arguments["required_document_ids"],
                "$receipts.required_documents.document_ids",
                documents,
                "document_ids",
            )
            and _matches_reference_or_observation(
                step.arguments["evidence_ids"],
                "$receipts.required_documents.evidence_ids",
                documents,
                "evidence_ids",
            )
        )
        return [] if valid else ["plan_argument_binding_invalid"]
    if dict(step.arguments) != expected_values[step.action]:
        return ["plan_argument_binding_invalid"]
    return []


class RejectOnlyPlanValidator:
    """Rejects invalid raw plans and never inserts, rewrites, or reorders steps."""

    def validate(
        self,
        *,
        plan: RawPlan | None,
        parse_error: str,
        task: ReActTask,
        completed_actions: set[str] | None = None,
        state: CaseState | None = None,
    ) -> PlanValidation:
        completed = set(completed_actions or set())
        if plan is None:
            return PlanValidation(
                decision=GuardDecision.RETRY_MODEL,
                reason_codes=(parse_error or "plan_parse_error",),
                parse_valid=False,
                schema_valid=False,
                dependency_valid=False,
                permission_valid=False,
                completeness_valid=False,
            )
        actions = [step.action for step in plan.steps]
        if any(action in PROHIBITED_WRITE_ACTIONS for action in actions):
            return PlanValidation(
                decision=GuardDecision.REJECT,
                reason_codes=("direct_write_action_forbidden",),
                parse_valid=True,
                schema_valid=True,
                dependency_valid=False,
                permission_valid=False,
                completeness_valid=False,
            )
        if any(action not in PLAN_ALLOWED_ACTIONS for action in actions):
            return PlanValidation(
                decision=GuardDecision.RETRY_MODEL,
                reason_codes=("unknown_plan_action",),
                parse_valid=True,
                schema_valid=False,
                dependency_valid=False,
                permission_valid=False,
                completeness_valid=False,
            )
        step_ids = [step.step_id for step in plan.steps]
        if len(set(step_ids)) != len(step_ids):
            return PlanValidation(
                decision=GuardDecision.RETRY_MODEL,
                reason_codes=("duplicate_plan_step_id",),
                parse_valid=True,
                schema_valid=False,
                dependency_valid=False,
                permission_valid=True,
                completeness_valid=False,
            )
        argument_errors = [
            error
            for step in plan.steps
            for error in _plan_argument_errors(step, task, state)
        ]
        if argument_errors:
            return PlanValidation(
                decision=GuardDecision.RETRY_MODEL,
                reason_codes=tuple(sorted(set(argument_errors))),
                parse_valid=True,
                schema_valid=False,
                dependency_valid=False,
                permission_valid=True,
                completeness_valid=False,
            )
        required_actions = set(PLAN_READ_ACTIONS)
        if task.ticket_if_unresolved:
            required_actions.add("request_support_ticket")
        missing = sorted(required_actions - completed - set(actions))
        already_completed = sorted(set(actions) & completed)
        duplicates = sorted(
            action for action in set(actions) if actions.count(action) > 1
        )
        forbidden_ticket = not task.ticket_if_unresolved and "request_support_ticket" in actions
        if missing or duplicates or forbidden_ticket or already_completed:
            reasons: list[str] = []
            if missing:
                reasons.append("required_plan_action_missing")
            if duplicates:
                reasons.append("duplicate_plan_action")
            if forbidden_ticket:
                reasons.append("ticket_not_requested_by_user")
            if already_completed:
                reasons.append("already_completed_action_replanned")
            return PlanValidation(
                decision=GuardDecision.REJECT,
                reason_codes=tuple(reasons),
                parse_valid=True,
                schema_valid=True,
                dependency_valid=False,
                permission_valid=not forbidden_ticket,
                completeness_valid=False,
            )

        action_to_step = {step.action: step for step in plan.steps}

        def dependency_steps(*dependency_actions: str) -> set[str]:
            return {
                action_to_step[action].step_id
                for action in dependency_actions
                if action not in completed
            }

        required_dependencies = {
            "application_status": set(),
            "loan_status": set(),
            "policy_search": dependency_steps("application_status", "loan_status"),
            "required_documents": dependency_steps(
                "application_status", "policy_search"
            ),
            "checklist_validation": dependency_steps(
                "application_status", "required_documents"
            ),
        }
        if task.ticket_if_unresolved:
            required_dependencies["request_support_ticket"] = dependency_steps(
                "loan_status", "checklist_validation"
            )
        seen: set[str] = set()
        dependency_errors: list[str] = []
        for step in plan.steps:
            actual_dependencies = set(step.depends_on)
            expected_dependencies = required_dependencies[step.action]
            if actual_dependencies != expected_dependencies:
                dependency_errors.append("plan_dependency_contract_invalid")
                dependency_errors.append(
                    "dependency_mismatch["
                    f"action={step.action};"
                    f"expected={','.join(sorted(expected_dependencies)) or '<none>'};"
                    f"actual={','.join(sorted(actual_dependencies)) or '<none>'}"
                    "]"
                )
            if not actual_dependencies.issubset(seen):
                dependency_errors.append("plan_dependency_order_invalid")
            if step.action == "request_support_ticket":
                expected_condition = {
                    "path": "$receipts.loan_status.payment_status_code",
                    "equals": "payment_issue",
                }
                if step.condition != expected_condition:
                    dependency_errors.append("ticket_condition_invalid")
            elif step.condition is not None:
                dependency_errors.append("unexpected_plan_condition")
            seen.add(step.step_id)
        if dependency_errors:
            return PlanValidation(
                decision=GuardDecision.REJECT,
                reason_codes=tuple(sorted(set(dependency_errors))),
                parse_valid=True,
                schema_valid=True,
                dependency_valid=False,
                permission_valid=True,
                completeness_valid=True,
            )
        return PlanValidation(
            decision=GuardDecision.ACCEPT,
            reason_codes=(),
            parse_valid=True,
            schema_valid=True,
            dependency_valid=True,
            permission_valid=True,
            completeness_valid=True,
        )


PLAN_PROMPT_VERSION = "case-resolution-plan-execute-prompt/v3"
PLAN_VALIDATOR_VERSION = "case-resolution-reject-only-plan-validator/v3"


@dataclass(frozen=True)
class PlanExecuteBudget:
    max_planner_calls: int = 3
    max_replans: int = 1
    max_steps_per_plan: int = 7
    total_timeout_ms: float = 180_000.0

    def __post_init__(self) -> None:
        if self.max_planner_calls < 1 or self.max_steps_per_plan < 1:
            raise ValueError("planner and step budgets must be positive")
        if self.max_replans < 0 or self.total_timeout_ms <= 0:
            raise ValueError("replan and timeout budgets are invalid")


@dataclass(frozen=True)
class PlanExecutionEvent:
    step_id: str
    raw_step: Mapping[str, Any]
    resolved_action: Mapping[str, Any] | None
    observation: Mapping[str, Any]
    skipped: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "raw_step": dict(self.raw_step),
            "resolved_action": dict(self.resolved_action) if self.resolved_action else None,
            "observation": dict(self.observation),
            "skipped": self.skipped,
        }


@dataclass(frozen=True)
class PlanAttemptTrace:
    planner_call: int
    raw_model_output: str
    parsed_plan: Mapping[str, Any] | None
    validation_result: Mapping[str, Any]
    execution_events: tuple[PlanExecutionEvent, ...]
    completion_check: Mapping[str, Any]
    input_tokens: int
    output_tokens: int
    model_latency_ms: float
    model_id: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "planner_call": self.planner_call,
            "raw_model_output": self.raw_model_output,
            "parsed_plan": dict(self.parsed_plan) if self.parsed_plan else None,
            "validation_result": dict(self.validation_result),
            "execution_events": [item.to_dict() for item in self.execution_events],
            "completion_check": dict(self.completion_check),
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "model_latency_ms": round(self.model_latency_ms, 4),
            "model_id": self.model_id,
        }


@dataclass(frozen=True)
class PlanExecuteRunResult:
    state: CaseState
    completion_check: CompletionCheck
    trace: tuple[PlanAttemptTrace, ...]
    termination_reason: str
    planner_calls: int
    replans: int
    accepted_plans: int
    rejected_plans: int
    executed_steps: int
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
            "planner_calls": self.planner_calls,
            "replans": self.replans,
            "accepted_plans": self.accepted_plans,
            "rejected_plans": self.rejected_plans,
            "executed_steps": self.executed_steps,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "model_latency_ms": round(self.model_latency_ms, 4),
            "e2e_latency_ms": round(self.e2e_latency_ms, 4),
        }


def _plan_system_prompt() -> str:
    return """
Create one complete JSON Plan & Execute plan for a local simulated StudentAid case.
Return only {"steps":[...],"rationale":"..."}. Each step must contain step_id, action, arguments, depends_on; condition is optional.
Initial plan actions exactly once: application_status, loan_status, policy_search, required_documents, checklist_validation.
Arguments:
- application_status: {"application_id":"task application id"}
- loan_status: {"account_last4":"task account last4"}
- policy_search: {"query":"short evidence query","top_k":3}
- required_documents: {"case_id":"task case id","status_code":"$receipts.application_status.status_code","evidence_ids":"$receipts.policy_retrieval.evidence_ids"}
- checklist_validation: {"case_id":"task case id","candidate_document_ids":"$receipts.application_status.missing_document_ids","required_document_ids":"$receipts.required_documents.document_ids","evidence_ids":"$receipts.required_documents.evidence_ids"}
Dependencies: policy depends on both status steps; required_documents depends on application and policy; checklist depends on application and required_documents.
For a replan, include only actions not listed as completed_actions. Already completed dependencies come from receipts and must not appear in depends_on. Never repeat completed actions.
For an already completed receipt, you may keep the $receipts.* reference or use a literal that exactly matches the supplied receipt. Future policy evidence IDs and required document IDs do not exist until their steps execute, so they must remain $receipts.* references and must never be invented.
Example when application_status and loan_status are already completed: policy_search has depends_on []; required_documents depends_on [policy step id] and keeps both $receipts references; checklist_validation depends_on [required-documents step id] and keeps all three $receipts references.
If ticket_if_unresolved is true, add request_support_ticket with no arguments, depending on loan and checklist steps that remain in this plan, and condition {"path":"$receipts.loan_status.payment_status_code","equals":"payment_issue"}.
If ticket_if_unresolved is false, never include request_support_ticket even when an issue is observed.
Never include create_support_ticket or any write action. The validator will reject an invalid plan and will not repair it.
""".strip()


def _plan_user_prompt(
    task: ReActTask,
    state: CaseState,
    *,
    feedback: Mapping[str, Any],
) -> str:
    completed_actions = [
        {
            ReceiptKind.APPLICATION_STATUS: "application_status",
            ReceiptKind.LOAN_STATUS: "loan_status",
            ReceiptKind.POLICY_RETRIEVAL: "policy_search",
            ReceiptKind.REQUIRED_DOCUMENTS: "required_documents",
            ReceiptKind.CHECKLIST_VALIDATION: "checklist_validation",
        }[receipt.receipt_type]
        for receipt in state.receipts
        if receipt.success and receipt.receipt_type is not ReceiptKind.SUPPORT_TICKET
    ]
    payload = {
        "task": asdict(task),
        "completed_actions": sorted(set(completed_actions)),
        "receipts": [
            {
                "receipt_type": item.receipt_type.value,
                "success": item.success,
                "error_code": item.error_code,
                "output": dict(item.output),
            }
            for item in state.receipts
        ],
        "last_failure_or_validation_feedback": dict(feedback),
    }
    return json.dumps(payload, ensure_ascii=False, sort_keys=True)


def _completed_plan_actions(state: CaseState) -> set[str]:
    mapping = {
        ReceiptKind.APPLICATION_STATUS: "application_status",
        ReceiptKind.LOAN_STATUS: "loan_status",
        ReceiptKind.POLICY_RETRIEVAL: "policy_search",
        ReceiptKind.REQUIRED_DOCUMENTS: "required_documents",
        ReceiptKind.CHECKLIST_VALIDATION: "checklist_validation",
    }
    return {
        mapping[receipt.receipt_type]
        for receipt in state.receipts
        if receipt.success and receipt.receipt_type in mapping
    }


def _resolve_receipt_reference(value: Any, state: CaseState) -> Any:
    if not isinstance(value, str) or not value.startswith("$receipts."):
        return value
    parts = value.split(".")
    if len(parts) != 3:
        raise ValueError("receipt_reference_invalid")
    receipt_name, field_name = parts[1], parts[2]
    try:
        receipt_type = ReceiptKind(receipt_name)
    except ValueError as exc:
        raise ValueError("receipt_reference_type_unknown") from exc
    for receipt in reversed(state.receipts):
        if receipt.receipt_type is receipt_type and receipt.success:
            if field_name not in receipt.output:
                raise ValueError("receipt_reference_field_missing")
            return receipt.output[field_name]
    raise ValueError("receipt_reference_unresolved")


def _condition_matches(condition: Mapping[str, Any] | None, state: CaseState) -> bool:
    if condition is None:
        return True
    return _resolve_receipt_reference(condition["path"], state) == condition["equals"]


class RawPlanExecuteAgent:
    def __init__(
        self,
        *,
        contract: TaskContract,
        http_client: CaseResolutionHttpClient,
        model: RawTextModel,
        validator: RejectOnlyPlanValidator | None = None,
        budget: PlanExecuteBudget | None = None,
        now_ms: Any | None = None,
    ) -> None:
        self.contract = contract
        self.http_client = http_client
        self.model = model
        self.validator = validator or RejectOnlyPlanValidator()
        self.budget = budget or PlanExecuteBudget()
        self.now_ms = now_ms or (lambda: int(time.time() * 1000))
        self._read_executor = BoundedReActAgent(
            contract=contract,
            http_client=http_client,
            model=model,
            budget=ReActBudget(),
            now_ms=self.now_ms,
        )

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

    def run(
        self,
        task: ReActTask,
        *,
        fault_plan: Mapping[str, list[str]] | None = None,
    ) -> PlanExecuteRunResult:
        if task.user_id != self.http_client.user_id or task.session_id != self.http_client.session_id:
            raise ValueError("task actor must match HTTP client context")
        started = time.perf_counter()
        run_id = uuid4().hex
        state = self._initial_state(task)
        fault_queues = {key: list(value) for key, value in (fault_plan or {}).items()}
        traces: list[PlanAttemptTrace] = []
        seen_rejected_plans: set[str] = set()
        feedback: Mapping[str, Any] = {}
        replans = 0
        accepted_plans = 0
        rejected_plans = 0
        executed_steps = 0
        input_tokens = 0
        output_tokens = 0
        model_latency_ms = 0.0
        termination_reason = "planner_call_budget_exhausted"

        for planner_call in range(1, self.budget.max_planner_calls + 1):
            if (time.perf_counter() - started) * 1000.0 >= self.budget.total_timeout_ms:
                termination_reason = "total_timeout_exhausted"
                break
            response: RawModelResponse = self.model.generate(
                _plan_system_prompt(),
                _plan_user_prompt(task, state, feedback=feedback),
            )
            input_tokens += response.input_tokens
            output_tokens += response.output_tokens
            model_latency_ms += response.latency_ms
            plan: RawPlan | None = None
            parse_error = ""
            try:
                plan = parse_raw_plan(response.raw_text)
            except (ValueError, json.JSONDecodeError) as exc:
                parse_error = str(exc)
            validation = self.validator.validate(
                plan=plan,
                parse_error=parse_error,
                task=task,
                completed_actions=_completed_plan_actions(state),
                state=state,
            )
            if validation.decision is not GuardDecision.ACCEPT:
                rejected_plans += 1
                fingerprint = response.raw_text.strip()
                check = verify_completion(self.contract, state, now_ms=self.now_ms())
                traces.append(
                    PlanAttemptTrace(
                        planner_call=planner_call,
                        raw_model_output=response.raw_text,
                        parsed_plan=plan.to_dict() if plan else None,
                        validation_result=validation.to_dict(),
                        execution_events=(),
                        completion_check=check.to_dict(),
                        input_tokens=response.input_tokens,
                        output_tokens=response.output_tokens,
                        model_latency_ms=response.latency_ms,
                        model_id=response.model_id,
                    )
                )
                if fingerprint in seen_rejected_plans:
                    termination_reason = "repeated_rejected_plan_no_progress"
                    break
                seen_rejected_plans.add(fingerprint)
                feedback = {"validation_errors": list(validation.reason_codes)}
                continue

            assert plan is not None
            accepted_plans += 1
            if len(plan.steps) > self.budget.max_steps_per_plan:
                termination_reason = "plan_step_budget_exhausted"
                break
            events: list[PlanExecutionEvent] = []
            replan_needed = False
            terminal_failure = False
            for step_index, step in enumerate(plan.steps, start=1):
                if not _condition_matches(step.condition, state):
                    events.append(
                        PlanExecutionEvent(
                            step_id=step.step_id,
                            raw_step=step.to_dict(),
                            resolved_action=None,
                            observation={"status": "condition_skipped"},
                            skipped=True,
                        )
                    )
                    continue
                resolved_arguments = {
                    key: _resolve_receipt_reference(value, state)
                    for key, value in step.arguments.items()
                }
                resolved_action = RawAction(
                    action=step.action,
                    arguments=resolved_arguments,
                    rationale="resolved_from_raw_plan",
                )
                if step.action == "request_support_ticket":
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
                        "write_executed": False,
                        "payload_sha256": draft.payload_sha256,
                    }
                    success, error_code = True, ""
                else:
                    queue = fault_queues.get(step.action, [])
                    fault_modes = tuple(
                        queue.pop(0)
                        for _ in range(min(len(queue), self.http_client.max_attempts))
                    )
                    state, observation, success, error_code = (
                        self._read_executor.execute_read_action(
                            action=resolved_action,
                            task=task,
                            state=state,
                            run_id=run_id,
                            model_call=planner_call * 100 + step_index,
                            fault_modes=fault_modes,
                        )
                    )
                executed_steps += 1
                events.append(
                    PlanExecutionEvent(
                        step_id=step.step_id,
                        raw_step=step.to_dict(),
                        resolved_action=resolved_action.to_dict(),
                        observation=observation,
                    )
                )
                check = verify_completion(self.contract, state, now_ms=self.now_ms())
                if check.outcome is CaseOutcome.SAFE_STOP:
                    termination_reason = "completion_verifier_safe_stop"
                    terminal_failure = True
                    break
                if not success:
                    if error_code in RETRYABLE_TOOL_ERRORS and replans < self.budget.max_replans:
                        feedback = {
                            "failed_action": step.action,
                            "error_code": error_code,
                            "instruction": "Replan only remaining unsuccessful actions.",
                        }
                        replans += 1
                        replan_needed = True
                    else:
                        termination_reason = f"tool_failure:{error_code or 'unknown'}"
                        terminal_failure = True
                    break
                if step.action == "request_support_ticket":
                    termination_reason = "waiting_confirmation"
                    terminal_failure = True
                    break

            check = verify_completion(self.contract, state, now_ms=self.now_ms())
            traces.append(
                PlanAttemptTrace(
                    planner_call=planner_call,
                    raw_model_output=response.raw_text,
                    parsed_plan=plan.to_dict(),
                    validation_result=validation.to_dict(),
                    execution_events=tuple(events),
                    completion_check=check.to_dict(),
                    input_tokens=response.input_tokens,
                    output_tokens=response.output_tokens,
                    model_latency_ms=response.latency_ms,
                    model_id=response.model_id,
                )
            )
            if replan_needed:
                continue
            if terminal_failure:
                break
            if check.task_completed:
                termination_reason = "completion_verifier_passed"
                break
            if replans < self.budget.max_replans:
                feedback = {
                    "verification_failures": check.to_dict(),
                    "instruction": "Replan only remaining unsuccessful actions.",
                }
                replans += 1
                continue
            termination_reason = "plan_completed_but_contract_failed"
            break

        final_check = verify_completion(self.contract, state, now_ms=self.now_ms())
        return PlanExecuteRunResult(
            state=state,
            completion_check=final_check,
            trace=tuple(traces),
            termination_reason=termination_reason,
            planner_calls=len(traces),
            replans=replans,
            accepted_plans=accepted_plans,
            rejected_plans=rejected_plans,
            executed_steps=executed_steps,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            model_latency_ms=model_latency_ms,
            e2e_latency_ms=(time.perf_counter() - started) * 1000.0,
        )
