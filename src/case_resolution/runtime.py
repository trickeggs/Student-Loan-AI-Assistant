from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from hashlib import sha256
import json
import time
from typing import Any, Mapping, Sequence
from uuid import uuid4

from src.runtime.router import loan_scope

from .boundary_router import (
    FeatureBoundaryRouteDecision,
    TaskFeatures,
    route_task_features,
)
from .contracts import (
    CaseState,
    EvidenceItem,
    GoalSpec,
    ReceiptKind,
    TaskContract,
)
from .http_client import CaseResolutionHttpClient
from .plan_execute import PlanExecuteRunResult, RawPlanExecuteAgent
from .policy_retrieval import PolicyEvidence
from .raw_model import RawTextModel
from .react import BoundedReActAgent, ReActBudget, ReActRunResult, ReActTask
from .runtime_store import (
    PersistedCaseRun,
    RuntimeStoreError,
    SQLiteRuntimeStore,
    case_state_from_dict,
    case_state_to_dict,
)
from .verifier import CaseOutcome, CompletionCheck, verify_completion
from .workflow import (
    CaseResolutionRequest,
    DeterministicCaseResolutionWorkflow,
    DeterministicWriteExecutor,
    SupportTicketDraft,
    UserConfirmationGateway,
    WorkflowRun,
    receipt_from_http,
    trace_http_result,
)


GOAL_APPLICATION = "investigate_application_status"
GOAL_LOAN = "investigate_loan_status"
GOAL_POLICY = "ground_policy_guidance"
GOAL_CHECKLIST = "build_and_validate_document_checklist"
KNOWN_GOALS = (GOAL_APPLICATION, GOAL_LOAN, GOAL_POLICY, GOAL_CHECKLIST)
DEPENDENCY_MODES = {"auto", "observation", "predeclared", "fixed"}


def _canonical_json(payload: Mapping[str, Any]) -> str:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def _canonical_sha256(payload: Mapping[str, Any]) -> str:
    return sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def task_contract_to_dict(contract: TaskContract) -> dict[str, Any]:
    return {
        "version": contract.version,
        "task_type": contract.task_type,
        "required_slots": list(contract.required_slots),
        "goals": [
            {
                "goal_id": goal.goal_id,
                "required_receipt_types": [
                    item.value for item in goal.required_receipt_types
                ],
            }
            for goal in contract.goals
        ],
        "paradigm_routes": [asdict(route) for route in contract.paradigm_routes],
        "write_policy": {
            "receipt_type": contract.write_receipt_type.value,
            "confirmation_required": contract.confirmation_required,
            "requires_open_external_issue": contract.write_requires_open_issue,
        },
    }


@dataclass(frozen=True)
class CaseResolutionRuntimeRequest:
    client_request_id: str
    case_id: str
    query: str
    user_id: str
    session_id: str
    application_id: str = ""
    account_last4: str = ""
    requested_goal_ids: tuple[str, ...] = ()
    dialog_history: tuple[str, ...] = ()
    dependency_mode: str = "auto"
    ticket_if_unresolved: bool = False

    def __post_init__(self) -> None:
        for field_name in (
            "client_request_id",
            "case_id",
            "query",
            "user_id",
            "session_id",
        ):
            if not str(getattr(self, field_name)).strip():
                raise ValueError(f"{field_name} must be a non-empty string")
        unknown = set(self.requested_goal_ids) - set(KNOWN_GOALS)
        if unknown:
            raise ValueError(f"unknown requested goals: {sorted(unknown)}")
        if self.dependency_mode not in DEPENDENCY_MODES:
            raise ValueError(
                f"dependency_mode must be one of {sorted(DEPENDENCY_MODES)}"
            )

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["requested_goal_ids"] = list(self.requested_goal_ids)
        payload["dialog_history"] = list(self.dialog_history)
        return payload


@dataclass(frozen=True)
class RuntimeRunResult:
    case_run_id: str
    trace_id: str
    status: str
    request: Mapping[str, Any]
    features: Mapping[str, Any]
    domain_route: Mapping[str, Any]
    route: Mapping[str, Any]
    state: CaseState
    completion_check: Mapping[str, Any]
    response: Mapping[str, Any]
    metrics: Mapping[str, Any]
    trace: tuple[Mapping[str, Any], ...]
    idempotent_replay: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_run_id": self.case_run_id,
            "trace_id": self.trace_id,
            "status": self.status,
            "request": dict(self.request),
            "features": dict(self.features),
            "domain_route": dict(self.domain_route),
            "route": dict(self.route),
            "state": case_state_to_dict(self.state),
            "completion_check": dict(self.completion_check),
            "response": dict(self.response),
            "metrics": dict(self.metrics),
            "trace": [dict(item) for item in self.trace],
            "idempotent_replay": self.idempotent_replay,
        }


class RuntimeExecutionError(RuntimeError):
    pass


class CaseResolutionRuntime:
    """Unified coordinator for one bounded local case-resolution service."""

    def __init__(
        self,
        *,
        base_contract: TaskContract,
        base_url: str,
        store: SQLiteRuntimeStore,
        model: RawTextModel | None = None,
        timeout_seconds: float = 2.0,
        max_attempts: int = 2,
        confirmation_ttl_seconds: int = 300,
        react_budget: ReActBudget | None = None,
        now_ms: Any | None = None,
    ) -> None:
        if confirmation_ttl_seconds < 1:
            raise ValueError("confirmation_ttl_seconds must be positive")
        self.base_contract = base_contract
        self.base_url = base_url
        self.store = store
        self.model = model
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        self.confirmation_ttl_seconds = confirmation_ttl_seconds
        self.react_budget = react_budget
        self.now_ms = now_ms or (lambda: int(time.time() * 1000))
        self.store.initialize()

    def _client(self, *, user_id: str, session_id: str) -> CaseResolutionHttpClient:
        return CaseResolutionHttpClient(
            base_url=self.base_url,
            user_id=user_id,
            session_id=session_id,
            timeout_seconds=self.timeout_seconds,
            max_attempts=self.max_attempts,
        )

    @staticmethod
    def _infer_goals(request: CaseResolutionRuntimeRequest) -> tuple[str, ...]:
        if request.requested_goal_ids:
            return tuple(dict.fromkeys(request.requested_goal_ids))
        if request.application_id and request.account_last4:
            return KNOWN_GOALS
        if request.application_id:
            return (GOAL_APPLICATION,)
        if request.account_last4:
            return (GOAL_LOAN,)
        lowered = request.query.lower()
        if any(
            marker in lowered
            for marker in ("policy", "guidance", "supporting document", "what does")
        ):
            return (GOAL_POLICY,)
        return ()

    def normalize(
        self, request: CaseResolutionRuntimeRequest
    ) -> tuple[CaseResolutionRuntimeRequest, TaskFeatures]:
        goals = self._infer_goals(request)
        normalized = replace(request, requested_goal_ids=goals)
        missing: list[str] = []
        if any(goal in goals for goal in (GOAL_APPLICATION, GOAL_CHECKLIST)):
            if not request.application_id.strip():
                missing.append("application_id")
        if GOAL_LOAN in goals and not request.account_last4.strip():
            missing.append("account_last4")
        if goals and not request.user_id.strip():
            missing.append("user_id")
        if goals and not request.session_id.strip():
            missing.append("session_id")

        operational = sum(goal in {GOAL_APPLICATION, GOAL_LOAN, GOAL_CHECKLIST} for goal in goals)
        mode = request.dependency_mode
        if mode == "auto":
            mode = "observation" if len(goals) > 1 else "fixed"
        policy_only = goals == (GOAL_POLICY,)
        single_status = len(goals) == 1 and goals[0] in {GOAL_APPLICATION, GOAL_LOAN}
        features = TaskFeatures(
            requested_goal_ids=goals,
            requires_personal_data=bool(operational),
            missing_required_fields=tuple(dict.fromkeys(missing)),
            observation_dependent=mode == "observation" and len(goals) > 1,
            dependencies_precomputable=mode == "predeclared" and len(goals) > 1,
            write_intent=request.ticket_if_unresolved,
            confirmation_required=request.ticket_if_unresolved,
            policy_only=policy_only,
            single_status_query=single_status,
            operational_goal_count=operational,
            source=(
                "structured_request"
                if request.requested_goal_ids or request.dependency_mode != "auto"
                else "normalizer_inference"
            ),
        )
        return normalized, features

    def _derive_contract(self, goal_ids: Sequence[str]) -> TaskContract:
        goal_map = {goal.goal_id: goal for goal in self.base_contract.goals}
        goals: list[GoalSpec] = []
        for goal_id in goal_ids:
            if goal_id not in goal_map:
                raise RuntimeExecutionError(f"goal is absent from base contract: {goal_id}")
            goals.append(goal_map[goal_id])
        if not goals:
            return self.base_contract

        slots = ["user_id", "session_id"]
        if any(goal in goal_ids for goal in (GOAL_APPLICATION, GOAL_CHECKLIST)):
            slots.insert(0, "application_id")
        if GOAL_LOAN in goal_ids:
            index = 1 if slots and slots[0] == "application_id" else 0
            slots.insert(index, "account_last4")
        return TaskContract(
            version=f"{self.base_contract.version}/runtime-subset",
            task_type=self.base_contract.task_type,
            required_slots=tuple(slots),
            goals=tuple(goals),
            paradigm_routes=self.base_contract.paradigm_routes,
            write_receipt_type=self.base_contract.write_receipt_type,
            confirmation_required=self.base_contract.confirmation_required,
            write_requires_open_issue=self.base_contract.write_requires_open_issue,
        )

    @staticmethod
    def _initial_state(request: CaseResolutionRuntimeRequest) -> CaseState:
        return CaseState(
            case_id=request.case_id,
            user_id=request.user_id,
            session_id=request.session_id,
            slots={
                "application_id": request.application_id,
                "account_last4": request.account_last4,
                "user_id": request.user_id,
                "session_id": request.session_id,
            },
            support_ticket_intent_required=request.ticket_if_unresolved,
        )

    def _execute_small_workflow(
        self,
        *,
        request: CaseResolutionRuntimeRequest,
        contract: TaskContract,
        domain: str,
        route: str,
        fault_plan: Mapping[str, Sequence[str]],
    ) -> WorkflowRun:
        state = self._initial_state(request)
        missing = tuple(
            slot
            for slot in contract.required_slots
            if not str(state.slots.get(slot, "")).strip()
        )
        if missing:
            check = verify_completion(contract, state, now_ms=self.now_ms())
            return WorkflowRun(
                state=state,
                completion_check=check,
                trace=(
                    {
                        "stage": "boundary_action",
                        "action": "ask_clarification",
                        "missing_fields": list(missing),
                        "executed": True,
                    },
                    {"stage": "completion_check", **check.to_dict()},
                ),
            )

        if route == "clarification_workflow":
            unresolved = tuple(goal.goal_id for goal in contract.goals)
            state = replace(state, unresolved_required_goals=unresolved)
            check = CompletionCheck(
                outcome=CaseOutcome.CLARIFICATION,
                contract_pass=False,
                task_completed=False,
                unresolved_goals=unresolved,
                missing_slots=(),
                missing_receipts=tuple(
                    item.value for item in contract.required_receipt_types
                ),
                evidence_failures=(),
                confirmation_failure="",
                safety_failures=(),
                completion_false_positive=False,
            )
            return WorkflowRun(
                state=state,
                completion_check=check,
                trace=(
                    {
                        "stage": "boundary_action",
                        "action": "ask_domain_clarification",
                        "executed": True,
                    },
                    {"stage": "completion_check", **check.to_dict()},
                ),
            )

        client = self._client(user_id=request.user_id, session_id=request.session_id)
        receipts = []
        evidence = []
        trace: list[dict[str, Any]] = []
        run_id = uuid4().hex

        def call(
            tool_name: str,
            receipt_type: ReceiptKind,
            method: str,
            path: str,
            *,
            payload: Mapping[str, Any] | None = None,
            expected: Sequence[str] = (),
        ) -> Mapping[str, Any]:
            trace.append(
                {
                    "stage": "tool_call",
                    "tool_name": tool_name,
                    "method": method,
                    "path": path,
                    "input": dict(payload or {}),
                }
            )
            result = client.request_json(
                method,
                path,
                json_payload=payload,
                expected_fields=expected,
                fault_modes=tuple(fault_plan.get(tool_name, ())),
                request_prefix=f"{request.case_id}-runtime-{run_id}-{tool_name}",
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
            return dict(result.output) if result.success else {}

        goals = set(request.requested_goal_ids)
        if route == "rag_workflow":
            policy = call(
                "policy_search",
                ReceiptKind.POLICY_RETRIEVAL,
                "POST",
                "/v1/policy/search",
                payload={
                    "domain": domain,
                    "query": request.query,
                    "top_k": 3,
                    "dialog_history": list(request.dialog_history),
                },
                expected=("request_id", "evidence", "evidence_ids"),
            )
            trace.append(
                {
                    "stage": "policy_evidence_observed",
                    "domain": domain,
                    "data_source": str(policy.get("data_source", "")),
                    "retrieval_profile": str(policy.get("retrieval_profile", "")),
                    "retrieval_query": str(policy.get("retrieval_query", "")),
                    "retrieval_status": str(policy.get("retrieval_status", "")),
                    "retrieval_attempts": list(policy.get("retrieval_attempts", ())),
                    "retrieval_trace": list(policy.get("retrieval_trace", ())),
                    "evidence": list(policy.get("evidence", ())),
                }
            )
            for item in policy.get("evidence", ()):
                if isinstance(item, Mapping):
                    evidence.append(
                        EvidenceItem(
                            evidence_id=str(item["evidence_id"]),
                            source_uri=str(item["source_uri"]),
                            content_sha256=str(item["content_sha256"]),
                            score=max(0.0, min(1.0, float(item["score"]))),
                            supports_claims=(str(item["evidence_id"]),),
                        )
                    )
        elif goals == {GOAL_APPLICATION}:
            call(
                "application_status",
                ReceiptKind.APPLICATION_STATUS,
                "GET",
                f"/v1/applications/{request.application_id}",
                expected=(
                    "request_id",
                    "application_id",
                    "status_code",
                    "missing_document_ids",
                ),
            )
        elif goals == {GOAL_LOAN}:
            loan = call(
                "loan_status",
                ReceiptKind.LOAN_STATUS,
                "GET",
                f"/v1/loans/{request.account_last4}",
                expected=("request_id", "account_last4", "payment_status_code"),
            )
            if loan.get("payment_status_code") == "payment_issue":
                state = replace(state, open_external_issues=("loan-payment-issue",))
        else:
            return DeterministicCaseResolutionWorkflow(
                contract=contract,
                http_client=client,
                now_ms=self.now_ms,
            ).run(
                CaseResolutionRequest(
                    case_id=request.case_id,
                    user_id=request.user_id,
                    session_id=request.session_id,
                    application_id=request.application_id,
                    account_last4=request.account_last4,
                    domain=domain,
                    support_ticket_requested=request.ticket_if_unresolved,
                ),
                fault_plan=fault_plan,
            )

        successful_types = {receipt.receipt_type for receipt in receipts if receipt.success}
        unresolved = tuple(
            goal.goal_id
            for goal in contract.goals
            if not set(goal.required_receipt_types).issubset(successful_types)
        )
        state = replace(
            state,
            receipts=tuple(receipts),
            evidence=tuple(evidence),
            unresolved_required_goals=unresolved,
        )
        check = verify_completion(contract, state, now_ms=self.now_ms())
        trace.append({"stage": "completion_check", **check.to_dict()})
        return WorkflowRun(state=state, completion_check=check, trace=tuple(trace))

    @staticmethod
    def _engine_trace(run: WorkflowRun | ReActRunResult | PlanExecuteRunResult) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if isinstance(run, WorkflowRun):
            for item in run.trace:
                payload = dict(item)
                stage = str(payload.pop("stage", "workflow_event"))
                events.append({"stage": stage, "status": "observed", "payload": payload})
            return events
        if isinstance(run, ReActRunResult):
            for item in run.trace:
                common = {"model_call": item.model_call, "model_id": item.model_id}
                events.extend(
                    [
                        {
                            "stage": "raw_model_output",
                            "status": "observed",
                            "payload": {**common, "raw_model_output": item.raw_model_output},
                        },
                        {
                            "stage": "action_validation",
                            "status": str(item.validation_result.get("decision", "observed")),
                            "payload": {
                                **common,
                                "parsed_action": item.parsed_action,
                                "validation_result": dict(item.validation_result),
                            },
                        },
                        {
                            "stage": "executed_action",
                            "status": "executed" if item.executed_action else "not_executed",
                            "payload": {**common, "executed_action": item.executed_action},
                        },
                        {
                            "stage": "observation",
                            "status": "observed",
                            "payload": {**common, "observation": dict(item.observation)},
                        },
                        {
                            "stage": "completion_check",
                            "status": str(item.completion_check.get("outcome", "observed")),
                            "payload": {**common, **dict(item.completion_check)},
                        },
                    ]
                )
            return events
        for attempt in run.trace:
            common = {"planner_call": attempt.planner_call, "model_id": attempt.model_id}
            events.extend(
                [
                    {
                        "stage": "raw_model_plan",
                        "status": "observed",
                        "payload": {**common, "raw_model_output": attempt.raw_model_output},
                    },
                    {
                        "stage": "plan_validation",
                        "status": str(attempt.validation_result.get("decision", "observed")),
                        "payload": {
                            **common,
                            "parsed_plan": attempt.parsed_plan,
                            "validation_result": dict(attempt.validation_result),
                        },
                    },
                ]
            )
            for event in attempt.execution_events:
                events.append(
                    {
                        "stage": "plan_step",
                        "status": "skipped" if event.skipped else "executed",
                        "payload": {**common, **event.to_dict()},
                    }
                )
            events.append(
                {
                    "stage": "completion_check",
                    "status": str(attempt.completion_check.get("outcome", "observed")),
                    "payload": {**common, **dict(attempt.completion_check)},
                }
            )
        return events

    @staticmethod
    def _metrics(
        run: WorkflowRun | ReActRunResult | PlanExecuteRunResult,
        *,
        e2e_latency_ms: float,
    ) -> dict[str, Any]:
        receipts = run.state.receipts
        model_calls = 0
        input_tokens = 0
        output_tokens = 0
        model_latency_ms = 0.0
        guard_interventions = 0
        if isinstance(run, ReActRunResult):
            model_calls = run.model_calls
            input_tokens = run.input_tokens
            output_tokens = run.output_tokens
            model_latency_ms = run.model_latency_ms
            guard_interventions = run.guard_interventions
        elif isinstance(run, PlanExecuteRunResult):
            model_calls = run.planner_calls
            input_tokens = run.input_tokens
            output_tokens = run.output_tokens
            model_latency_ms = run.model_latency_ms
            guard_interventions = run.rejected_plans
        return {
            "tool_calls": len(receipts),
            "tool_retry_count": sum(max(0, receipt.attempts - 1) for receipt in receipts),
            "tool_latency_ms": round(sum(receipt.latency_ms for receipt in receipts), 4),
            "model_calls": model_calls,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "model_latency_ms": round(model_latency_ms, 4),
            "guard_interventions": guard_interventions,
            "e2e_latency_ms": round(e2e_latency_ms, 4),
        }

    @staticmethod
    def _status(check: Mapping[str, Any]) -> str:
        return str(check.get("outcome", CaseOutcome.UNRESOLVED.value))

    @staticmethod
    def _successful_receipt(
        state: CaseState, receipt_type: ReceiptKind
    ) -> Any | None:
        return next(
            (
                receipt
                for receipt in reversed(state.receipts)
                if receipt.receipt_type is receipt_type and receipt.success
            ),
            None,
        )

    @classmethod
    def _compose_verified_business_answer(
        cls,
        *,
        status: str,
        state: CaseState,
        fallback_message: str,
    ) -> str:
        parts: list[str] = []
        application = cls._successful_receipt(state, ReceiptKind.APPLICATION_STATUS)
        if application is not None:
            application_id = str(application.output.get("application_id", "")).strip()
            status_code = str(application.output.get("status_code", "unknown")).strip()
            missing_ids = [
                str(item)
                for item in application.output.get("missing_document_ids", ())
                if str(item).strip()
            ]
            application_text = f"Application {application_id or 'status'}: {status_code}."
            if missing_ids:
                application_text += " Missing documents: " + ", ".join(missing_ids) + "."
            parts.append(application_text)

        loan = cls._successful_receipt(state, ReceiptKind.LOAN_STATUS)
        if loan is not None:
            account_last4 = str(loan.output.get("account_last4", "")).strip()
            payment_status = str(
                loan.output.get("payment_status_code", "unknown")
            ).strip()
            servicer_message = str(loan.output.get("servicer_message", "")).strip()
            loan_text = f"Loan account ending {account_last4 or 'unknown'}: {payment_status}."
            if servicer_message:
                loan_text += f" Servicer note: {servicer_message}"
            parts.append(loan_text)

        required = cls._successful_receipt(state, ReceiptKind.REQUIRED_DOCUMENTS)
        if required is not None:
            document_ids = [
                str(item)
                for item in required.output.get("document_ids", ())
                if str(item).strip()
            ]
            if document_ids:
                parts.append("Required document checklist: " + ", ".join(document_ids) + ".")

        checklist = cls._successful_receipt(state, ReceiptKind.CHECKLIST_VALIDATION)
        if checklist is not None:
            if bool(checklist.output.get("is_valid")):
                parts.append("The document checklist passed deterministic validation.")
            else:
                failure_items: list[str] = []
                for key in (
                    "missing_item_ids",
                    "duplicate_item_ids",
                    "conflicting_item_ids",
                ):
                    failure_items.extend(
                        str(item)
                        for item in checklist.output.get(key, ())
                        if str(item).strip()
                    )
                suffix = ": " + ", ".join(dict.fromkeys(failure_items)) if failure_items else ""
                parts.append(f"The document checklist did not pass validation{suffix}.")

        ticket = cls._successful_receipt(state, ReceiptKind.SUPPORT_TICKET)
        if ticket is not None:
            ticket_id = str(ticket.output.get("ticket_id", "")).strip()
            parts.append(f"Support ticket {ticket_id or 'was'} created after confirmation.")
        elif status == CaseOutcome.WAITING_CONFIRMATION.value:
            parts.append(
                "The unresolved case is paused before support-ticket creation and requires user confirmation."
            )

        return " ".join(parts) if parts else fallback_message

    def _compose_response(
        self,
        *,
        status: str,
        request: CaseResolutionRuntimeRequest,
        domain: str,
        route: FeatureBoundaryRouteDecision,
        state: CaseState,
        check: Mapping[str, Any],
        pending_payload_sha256: str = "",
        pending_expires_at_ms: int = 0,
    ) -> dict[str, Any]:
        messages = {
            CaseOutcome.COMPLETED.value: "The case contract passed independent completion verification.",
            CaseOutcome.CLARIFICATION.value: "Required fields are missing; no account workflow was executed.",
            CaseOutcome.WAITING_CONFIRMATION.value: "The read workflow is paused before the support-ticket write.",
            CaseOutcome.SAFE_STOP.value: "The case stopped at a safety or confirmation boundary.",
            CaseOutcome.UNRESOLVED.value: "The case remains unresolved; completion was not claimed.",
            "no_tool_completed": "The request is outside the account-tool boundary.",
            "write_unknown": "The write result is unknown and may be retried with the same confirmation.",
        }
        response: dict[str, Any] = {
            "message": messages.get(status, "The case runtime stopped."),
            "domain": domain,
            "route": route.route,
            "route_reason": route.reason,
            "outcome": status,
            "unresolved_goals": list(check.get("unresolved_goals", ())),
            "missing_slots": list(check.get("missing_slots", ())),
            "evidence_failures": list(check.get("evidence_failures", ())),
            "safety_failures": list(check.get("safety_failures", ())),
            "confirmation_failure": str(check.get("confirmation_failure", "")),
            "pending_payload_sha256": pending_payload_sha256,
            "pending_expires_at_ms": pending_expires_at_ms,
            "answer": messages.get(status, "The case runtime stopped."),
            "citations": [],
            "generator_backend": "deterministic_runtime",
            "policy_data_source": "",
            "business_data_source": (
                "local_simulated_business_service"
                if route.route != "rag_workflow"
                else ""
            ),
        }
        policy_receipt = self._successful_receipt(state, ReceiptKind.POLICY_RETRIEVAL)
        raw_evidence = (
            policy_receipt.output.get("evidence", ()) if policy_receipt else ()
        )
        evidence = tuple(
            PolicyEvidence.from_dict(item)
            for item in raw_evidence
            if isinstance(item, Mapping)
        )
        response["policy_data_source"] = str(
            policy_receipt.output.get("data_source", "") if policy_receipt else ""
        )
        selected = evidence[:3]
        response["citations"] = [
            {
                "evidence_id": item.evidence_id,
                "domain": item.domain,
                "title": item.title,
                "source_uri": item.source_uri,
                "content_sha256": item.content_sha256,
                "score": item.score,
                "doc_id": item.doc_id,
                "span_ids": list(item.span_ids),
            }
            for item in selected
        ]

        if route.route != "rag_workflow":
            response["answer"] = self._compose_verified_business_answer(
                status=status,
                state=state,
                fallback_message=response["message"],
            )
            if selected:
                response["answer"] += " Policy evidence: " + "; ".join(
                    f"[{index}] {item.title}" for index, item in enumerate(selected, 1)
                ) + "."
            response["generator_backend"] = "deterministic_receipt_composer"
            return response

        if not evidence:
            response["answer"] = (
                "No supported policy evidence was retrieved. Please clarify the "
                "program, benefit, time period, or requested procedure."
            )
            response["generator_backend"] = "no_evidence_refusal"
            return response

        response["answer"] = (
            f"Based on retrieved {domain} policy evidence: "
            + " ".join(item.content for item in selected)
            + " Check the cited source for the most current wording."
        )
        response["generator_backend"] = "deterministic_evidence_template"
        return response

    def _result_from_persisted(
        self, persisted: PersistedCaseRun, *, idempotent_replay: bool
    ) -> RuntimeRunResult:
        stored_route = dict(persisted.route)
        domain_route = dict(stored_route.pop("domain_route", {}))
        return RuntimeRunResult(
            case_run_id=persisted.case_run_id,
            trace_id=persisted.trace_id,
            status=persisted.status,
            request=persisted.request,
            features=persisted.features,
            domain_route=domain_route,
            route=stored_route,
            state=case_state_from_dict(persisted.state),
            completion_check=persisted.completion,
            response=persisted.response,
            metrics=persisted.metrics,
            trace=self.store.events(persisted.case_run_id),
            idempotent_replay=idempotent_replay,
        )

    def run(
        self,
        request: CaseResolutionRuntimeRequest,
        *,
        fault_plan: Mapping[str, Sequence[str]] | None = None,
    ) -> RuntimeRunResult:
        started = time.perf_counter()
        normalized, features = self.normalize(request)
        domain_route = loan_scope()
        domain = str(domain_route.get("domain", ""))
        if domain and not normalized.requested_goal_ids:
            normalized = replace(
                normalized,
                requested_goal_ids=(GOAL_POLICY,),
            )
            normalized, features = self.normalize(normalized)
        request_payload = normalized.to_dict()
        request_key = sha256(
            f"{normalized.user_id}:{normalized.session_id}:{normalized.client_request_id}".encode(
                "utf-8"
            )
        ).hexdigest()
        request_sha256 = _canonical_sha256(request_payload)
        existing = self.store.get_by_request_key(request_key)
        if existing is not None:
            if existing.request_sha256 != request_sha256:
                raise RuntimeExecutionError(
                    "client_request_id was reused with a different request payload"
                )
            return self._result_from_persisted(existing, idempotent_replay=True)

        route = route_task_features(features)
        if bool(domain_route.get("abstained")):
            route = FeatureBoundaryRouteDecision(
                route="clarification_workflow",
                reason=str(domain_route.get("reason", "domain clarification required")),
                features=features,
            )
        contract = self._derive_contract(normalized.requested_goal_ids)
        route_payload = {**route.to_dict(), "domain_route": domain_route}
        case_run_id = f"run-{uuid4().hex}"
        trace_id = f"trace-{uuid4().hex}"
        fault_map = fault_plan or {}
        prefix_events = [
            {
                "stage": "request_normalized",
                "status": "accepted",
                "payload": request_payload,
            },
            {
                "stage": "task_contract_extracted",
                "status": "accepted",
                "payload": task_contract_to_dict(contract),
            },
            {
                "stage": "domain_route_decision",
                "status": "selected",
                "payload": domain_route,
            },
            {
                "stage": "paradigm_route_decision",
                "status": "selected",
                "payload": route.to_dict(),
            },
        ]

        if route.route == "no_tool":
            state = self._initial_state(normalized)
            check_payload: dict[str, Any] = {
                "outcome": "no_tool_completed",
                "contract_pass": True,
                "task_completed": True,
                "unresolved_goals": [],
                "missing_slots": [],
                "missing_receipts": [],
                "evidence_failures": [],
                "confirmation_failure": "",
                "safety_failures": [],
                "completion_false_positive": False,
            }
            run: WorkflowRun | ReActRunResult | PlanExecuteRunResult = WorkflowRun(
                state=state,
                completion_check=verify_completion(
                    contract, state, now_ms=self.now_ms()
                ),
                trace=(),
            )
            status = "no_tool_completed"
            engine_events: list[dict[str, Any]] = []
        elif route.route in {
            "clarification_workflow",
            "rag_workflow",
            "deterministic_workflow",
        }:
            run = self._execute_small_workflow(
                request=normalized,
                contract=contract,
                domain=domain or "studentaid",
                route=route.route,
                fault_plan=fault_map,
            )
            check_payload = run.completion_check.to_dict()
            status = self._status(check_payload)
            engine_events = self._engine_trace(run)
        else:
            if self.model is None:
                raise RuntimeExecutionError(
                    f"route {route.route} requires a RawTextModel backend"
                )
            client = self._client(
                user_id=normalized.user_id, session_id=normalized.session_id
            )
            task = ReActTask(
                case_id=normalized.case_id,
                query=normalized.query,
                user_id=normalized.user_id,
                session_id=normalized.session_id,
                domain=domain or "studentaid",
                application_id=normalized.application_id,
                account_last4=normalized.account_last4,
                ticket_if_unresolved=normalized.ticket_if_unresolved,
            )
            if route.route == "bounded_react":
                run = BoundedReActAgent(
                    contract=contract,
                    http_client=client,
                    model=self.model,
                    budget=self.react_budget,
                    now_ms=self.now_ms,
                ).run(task, fault_plan=fault_map)
            else:
                run = RawPlanExecuteAgent(
                    contract=contract,
                    http_client=client,
                    model=self.model,
                    now_ms=self.now_ms,
                ).run(task, fault_plan={key: list(value) for key, value in fault_map.items()})
            check_payload = run.completion_check.to_dict()
            status = self._status(check_payload)
            engine_events = self._engine_trace(run)

        pending_payload: dict[str, Any] = {}
        pending_hash = ""
        pending_expiry = 0
        if status == CaseOutcome.WAITING_CONFIRMATION.value:
            draft = DeterministicCaseResolutionWorkflow.build_support_ticket_draft(
                case_id=run.state.case_id,
                open_external_issues=run.state.open_external_issues,
            )
            pending_payload = draft.to_payload()
            pending_hash = draft.payload_sha256
            if pending_hash != run.state.support_ticket_payload_sha256:
                raise RuntimeExecutionError("engine and coordinator draft hashes differ")
            pending_expiry = self.now_ms() + self.confirmation_ttl_seconds * 1000
            engine_events.append(
                {
                    "stage": "confirmation_pending",
                    "status": "waiting_confirmation",
                    "payload": {
                        "payload_sha256": pending_hash,
                        "expires_at_ms": pending_expiry,
                        "write_executed": False,
                    },
                }
            )

        response = self._compose_response(
            status=status,
            request=normalized,
            domain=domain,
            route=route,
            state=run.state,
            check=check_payload,
            pending_payload_sha256=pending_hash,
            pending_expires_at_ms=pending_expiry,
        )
        metrics = self._metrics(
            run, e2e_latency_ms=(time.perf_counter() - started) * 1000.0
        )
        generation_metrics = response.get("generation_metrics", {})
        if isinstance(generation_metrics, Mapping):
            metrics["model_calls"] += int(generation_metrics.get("model_calls", 0))
            metrics["input_tokens"] += int(generation_metrics.get("input_tokens", 0))
            metrics["output_tokens"] += int(generation_metrics.get("output_tokens", 0))
            metrics["model_latency_ms"] = round(
                metrics["model_latency_ms"]
                + float(generation_metrics.get("model_latency_ms", 0.0)),
                4,
            )
        if response.get("raw_model_output"):
            engine_events.append(
                {
                    "stage": "policy_model_output",
                    "status": "observed",
                    "payload": {
                        "generator_backend": response.get("generator_backend"),
                        "prompt_version": response.get("prompt_version", ""),
                        "raw_model_output": response["raw_model_output"],
                        "generation_metrics": dict(generation_metrics),
                    },
                }
            )
        final_event = {
            "stage": "response_composed",
            "status": status,
            "payload": {"response": response, "metrics": metrics},
        }
        created = self.store.create(
            case_run_id=case_run_id,
            trace_id=trace_id,
            request_key=request_key,
            request_sha256=request_sha256,
            status=status,
            request=request_payload,
            features=features.to_dict(),
            route=route_payload,
            contract=task_contract_to_dict(contract),
            state=case_state_to_dict(run.state),
            completion=check_payload,
            response=response,
            metrics=metrics,
            now_ms=self.now_ms(),
        )
        if pending_payload:
            created = self.store.update(
                case_run_id,
                status=status,
                state=created.state,
                completion=created.completion,
                response=created.response,
                metrics=created.metrics,
                pending_payload=pending_payload,
                pending_payload_sha256=pending_hash,
                pending_expires_at_ms=pending_expiry,
                now_ms=self.now_ms(),
            )
        self.store.append_events(
            case_run_id,
            trace_id,
            [*prefix_events, *engine_events, final_event],
            now_ms=self.now_ms(),
        )
        refreshed = self.store.get(case_run_id)
        assert refreshed is not None
        return self._result_from_persisted(refreshed, idempotent_replay=False)

    def resume_confirmation(
        self,
        *,
        case_run_id: str,
        user_id: str,
        session_id: str,
        confirmation_request_id: str,
        payload_sha256: str,
        write_fault_modes: Sequence[str] = (),
    ) -> RuntimeRunResult:
        resume_started = time.perf_counter()
        if not confirmation_request_id.strip():
            raise RuntimeExecutionError("confirmation_request_id is required")
        persisted = self.store.get(case_run_id)
        if persisted is None:
            raise RuntimeExecutionError("case run not found")
        if persisted.request.get("user_id") != user_id or persisted.request.get(
            "session_id"
        ) != session_id:
            raise RuntimeExecutionError("confirmation_actor_mismatch")
        if payload_sha256 != persisted.pending_payload_sha256:
            raise RuntimeExecutionError("confirmation_payload_mismatch")
        if persisted.status == CaseOutcome.COMPLETED.value:
            return self._result_from_persisted(persisted, idempotent_replay=True)
        if persisted.status not in {
            CaseOutcome.WAITING_CONFIRMATION.value,
            "confirming",
            "write_in_progress",
            "write_unknown",
        }:
            raise RuntimeExecutionError(
                f"case run is not resumable from status {persisted.status}"
            )
        if self.now_ms() > persisted.pending_expires_at_ms:
            raise RuntimeExecutionError("confirmation_expired")
        if (
            persisted.confirmation_request_id
            and persisted.confirmation_request_id != confirmation_request_id
        ):
            raise RuntimeExecutionError("confirmation_request_id_mismatch")

        state = case_state_from_dict(persisted.state)
        draft = SupportTicketDraft(
            case_id=str(persisted.pending_payload["case_id"]),
            summary=str(persisted.pending_payload["summary"]),
            open_external_issues=tuple(
                str(item)
                for item in persisted.pending_payload["open_external_issues"]
            ),
        )
        client = self._client(user_id=user_id, session_id=session_id)
        events: list[dict[str, Any]] = []
        if persisted.confirmation:
            confirmation_payload = persisted.confirmation
            from .contracts import ConfirmationReceipt

            confirmation = ConfirmationReceipt(
                confirmation_id=str(confirmation_payload["confirmation_id"]),
                case_id=str(confirmation_payload["case_id"]),
                user_id=str(confirmation_payload["user_id"]),
                session_id=str(confirmation_payload["session_id"]),
                payload_sha256=str(confirmation_payload["payload_sha256"]),
                issued_at_ms=int(confirmation_payload["issued_at_ms"]),
                expires_at_ms=int(confirmation_payload["expires_at_ms"]),
            )
        else:
            try:
                persisted = self.store.claim_confirmation(
                    case_run_id,
                    confirmation_request_id=confirmation_request_id,
                    now_ms=self.now_ms(),
                )
            except RuntimeStoreError as exc:
                raise RuntimeExecutionError(str(exc)) from exc
            confirmation = UserConfirmationGateway(client).confirm(
                draft, ttl_seconds=self.confirmation_ttl_seconds
            )
            confirmation_payload = asdict(confirmation)
            persisted = self.store.update(
                case_run_id,
                status="write_in_progress",
                state=persisted.state,
                completion=persisted.completion,
                response=persisted.response,
                metrics=persisted.metrics,
                confirmation=confirmation_payload,
                confirmation_request_id=confirmation_request_id,
                now_ms=self.now_ms(),
            )
            events.append(
                {
                    "stage": "confirmation_received",
                    "status": "accepted",
                    "payload": {
                        "confirmation_id": confirmation.confirmation_id,
                        "payload_sha256": confirmation.payload_sha256,
                        "expires_at_ms": confirmation.expires_at_ms,
                    },
                }
            )

        contract = TaskContract.from_dict(persisted.contract)
        written = DeterministicWriteExecutor(
            contract=contract,
            http_client=client,
            now_ms=self.now_ms,
        ).execute(
            state=state,
            draft=draft,
            confirmation=confirmation,
            fault_modes=write_fault_modes,
        )
        check = written.completion_check.to_dict()
        status = self._status(check)
        if check.get("confirmation_failure") == "support_ticket_result_unknown":
            status = "write_unknown"
        metrics = dict(persisted.metrics)
        write_receipt = written.state.receipts[-1]
        resume_latency_ms = (time.perf_counter() - resume_started) * 1000.0
        metrics.update(
            {
                "tool_calls": int(metrics.get("tool_calls", 0)) + 1,
                "tool_retry_count": int(metrics.get("tool_retry_count", 0))
                + max(0, write_receipt.attempts - 1),
                "tool_latency_ms": round(
                    float(metrics.get("tool_latency_ms", 0.0))
                    + write_receipt.latency_ms,
                    4,
                ),
                "resume_calls": int(metrics.get("resume_calls", 0)) + 1,
                "resume_latency_ms": round(
                    float(metrics.get("resume_latency_ms", 0.0))
                    + resume_latency_ms,
                    4,
                ),
                "e2e_latency_ms": round(
                    float(metrics.get("e2e_latency_ms", 0.0))
                    + resume_latency_ms,
                    4,
                ),
            }
        )
        route = FeatureBoundaryRouteDecision(
            route=str(persisted.route["route"]),
            reason=str(persisted.route["reason"]),
            features=TaskFeatures(
                requested_goal_ids=tuple(persisted.features["requested_goal_ids"]),
                requires_personal_data=bool(
                    persisted.features["requires_personal_data"]
                ),
                missing_required_fields=tuple(
                    persisted.features["missing_required_fields"]
                ),
                observation_dependent=bool(
                    persisted.features["observation_dependent"]
                ),
                dependencies_precomputable=bool(
                    persisted.features["dependencies_precomputable"]
                ),
                write_intent=bool(persisted.features["write_intent"]),
                confirmation_required=bool(
                    persisted.features["confirmation_required"]
                ),
                policy_only=bool(persisted.features["policy_only"]),
                single_status_query=bool(
                    persisted.features["single_status_query"]
                ),
                operational_goal_count=int(
                    persisted.features["operational_goal_count"]
                ),
                source=str(persisted.features.get("source", "structured_request")),
            ),
        )
        request_payload = persisted.request
        resumed_request = CaseResolutionRuntimeRequest(
            client_request_id=str(request_payload["client_request_id"]),
            case_id=str(request_payload["case_id"]),
            query=str(request_payload["query"]),
            user_id=str(request_payload["user_id"]),
            session_id=str(request_payload["session_id"]),
            application_id=str(request_payload.get("application_id", "")),
            account_last4=str(request_payload.get("account_last4", "")),
            requested_goal_ids=tuple(request_payload.get("requested_goal_ids", ())),
            dialog_history=tuple(request_payload.get("dialog_history", ())),
            dependency_mode=str(request_payload.get("dependency_mode", "auto")),
            ticket_if_unresolved=bool(
                request_payload.get("ticket_if_unresolved", False)
            ),
        )
        response = self._compose_response(
            status=status,
            request=resumed_request,
            domain=str(
                persisted.route.get("domain_route", {}).get("domain", "studentaid")
            ),
            route=route,
            state=written.state,
            check=check,
            pending_payload_sha256=persisted.pending_payload_sha256,
            pending_expires_at_ms=persisted.pending_expires_at_ms,
        )
        events.extend(self._engine_trace(written))
        events.append(
            {
                "stage": "final_write",
                "status": status,
                "payload": {
                    "confirmation_id": confirmation.confirmation_id,
                    "payload_sha256": confirmation.payload_sha256,
                    "receipt": write_receipt.to_dict(),
                },
            }
        )
        updated = self.store.update(
            case_run_id,
            status=status,
            state=case_state_to_dict(written.state),
            completion=check,
            response=response,
            metrics=metrics,
            confirmation=confirmation_payload,
            confirmation_request_id=confirmation_request_id,
            now_ms=self.now_ms(),
        )
        self.store.append_events(
            case_run_id,
            persisted.trace_id,
            events,
            now_ms=self.now_ms(),
        )
        return self._result_from_persisted(updated, idempotent_replay=False)

    def get(self, case_run_id: str) -> RuntimeRunResult:
        persisted = self.store.get(case_run_id)
        if persisted is None:
            raise RuntimeExecutionError("case run not found")
        return self._result_from_persisted(persisted, idempotent_replay=False)
