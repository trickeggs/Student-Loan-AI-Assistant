"""Record tool calls, validate evidence references and enforce confirmation boundaries."""
from __future__ import annotations

from dataclasses import asdict, replace
import json
from uuid import uuid4

from src.case_resolution.http_client import CaseResolutionHttpClient
from src.case_resolution.react import BoundedReActAgent, RawAction, ReActTask, ReActBudget
from src.case_resolution.runtime import (
    CaseResolutionRuntime, GOAL_APPLICATION, GOAL_LOAN, GOAL_POLICY, GOAL_CHECKLIST,
)
from src.case_resolution.verifier import verify_completion
from src.case_resolution.workflow import DeterministicCaseResolutionWorkflow, WorkflowRun
from src.runtime.demo_contracts import ACTOR

TOOL_NAMES = {
    "/v1/applications": "application_status", "/v1/loans": "loan_status",
    "/v1/policy/search": "policy_search", "/v1/cases/required-documents": "required_documents",
    "/v1/checklists/validate": "checklist_validation", "/v1/confirmations": "user_confirmation",
    "/v1/support-tickets": "support_ticket",
}


class ScopedPlanner:
    """Expose short receipt references to the model, then validate canonical IDs."""
    def __init__(self, model):
        self.model = model
        self.model_id = model.model_id
        self.reference_log = []
        # One ScopedPlanner per case. Count proposals when made, including rejected
        # calls. A retry of an HTTP request does not create another proposal.
        self.rounds = {"model_call": 0, "planner_call": 0}
        self.current_call = {}

    def _propose(self, key, system, user):
        self.rounds[key] += 1
        self.current_call = {key: self.rounds[key]}
        try:
            return self.model.generate(system, user)
        finally:
            self.current_call = {}

    @staticmethod
    def compact(view):
        """Avoid sending entire search payloads twice. Only successful observations
        can supply reference handles. Never shorten a user-supplied identifier.
        """
        feedback = view.get("last_guard_feedback", {})
        if feedback.get("success"):
            feedback.pop("output", None)
            feedback.pop("request_ids", None)
        handles = {}
        for observation in view["observations"]:
            if not observation.get("success"):
                continue
            output = observation["output"]
            if "evidence_ids" in output:
                output["evidence_ids"] = [handles.setdefault(eid, f"E{len(handles) + 1}")
                                          for eid in output["evidence_ids"]]
        return {alias: full for full, alias in handles.items()}

    def generate(self, system_prompt, user_prompt):
        view = json.loads(user_prompt)
        if "short evidence query" in system_prompt:
            task = view["task"]
            hint = "FAFSA verification supporting documents"
            if task["account_last4"]:
                hint += " and federal student loan payment issues"
            system_prompt = system_prompt.replace("short evidence query", hint)
            system_prompt += ("\nUse a concrete English policy search about the requested task. "
                              "No account identifiers in public search. Keep rationale under six words.")
        if "observations" not in view:
            return self._propose("planner_call", system_prompt, user_prompt)
        handles = self.compact(view)
        if handles:
            system_prompt += ("\nUse evidence_ids exactly as shown. Copy the entire list from the "
                              "corresponding observation. Do not mix references from different tools.")
        reply = self._propose("model_call", system_prompt, json.dumps(view, ensure_ascii=False, sort_keys=True))
        record = {"model_call": self.rounds["model_call"], "reference_map":handles, "model_evidence_ids":None}
        self.reference_log.append(record)
        if not handles:
            return reply
        try:
            action = json.loads(reply.raw_text)
        except ValueError:
            return reply
        if not isinstance(action, dict) or action.get("action") not in ("required_documents", "checklist_validation"):
            return reply
        arguments = action.get("arguments")
        ids = arguments.get("evidence_ids") if isinstance(arguments,dict) else None
        if not isinstance(ids, list) or not ids or not all(isinstance(i,str) for i in ids):
            return reply
        record["model_evidence_ids"] = ids
        if not all(i in handles for i in ids):
            return reply
        # Preserve order, duplicates and omissions. The original dependency guard
        # still compares the entire multiset to the correct tool receipt.
        arguments["evidence_ids"] = [handles[i] for i in ids]
        return replace(reply, raw_text=json.dumps(action,ensure_ascii=False))


class ObservedClient(CaseResolutionHttpClient):
    def __init__(self, url, rag, observe, actor, faults=None):
        super().__init__(base_url=url, **actor, timeout_seconds=5, max_attempts=2)
        self.rag, self.observe = rag, observe
        self.faults = faults or {}
        self.observed = {}

    def request_json(self, method, path, **params):
        name = next((n for p, n in TOOL_NAMES.items() if path == p or path.startswith(p + "/")), "")
        if not name:
            raise ValueError("unknown tool")
        body = dict(params.get("json_payload") or {})
        source_args = dict(body)
        if name == "policy_search":
            if not self.rag.enabled:
                raise RuntimeError("policy_search was disabled by the user")
            body["top_k"] = self.rag.context_top_k
            headers = {"X-Demo-Retrieval": self.rag.model_dump_json()}
            if self.observed.get("application_status") == "waiting_materials":
                headers["X-Demo-Topic"] = "verification"
            params.update(json_payload=body, extra_headers=headers)
        if name in self.faults:
            params["fault_modes"] = self.faults[name]
        self.timeout_seconds = 150 if name == "policy_search" else 5
        result = super().request_json(method, path, **params)
        output = dict(result.output)
        if result.success and name == "application_status":
            self.observed[name] = output.get("status_code")
        traces = output.pop("retrieval_trace", [])
        if name == "policy_search" and result.success and not traces:
            raise RuntimeError("Missing staged retrieval trace. Check the simulator version.")
        if name in ("application_status", "loan_status"):
            body["application_id" if name == "application_status" else "account_last4"] = path.split("/")[-1]
        event = dict(name=name, method=method, path=path, arguments=body, **asdict(result))
        event["output"] = output
        if name == "policy_search":
            event["proposed_arguments"] = source_args
        # A lost response can be an explicit gateway timeout, not only a client
        # exception. Keep the HTTP code verbatim for observers. The existing
        # write executor uses transport_error for an unconfirmed receipt.
        if name == "support_ticket" and not result.success and (
            result.status_code >= 500 or result.status_code in (408, 0)
            or 200 <= result.status_code < 300
        ):
            event["write_outcome"] = "unknown"
            if result.error_code not in {"timeout", "transport_error"}:
                result = replace(result, error_code="transport_error")
            event["executor_error_code"] = result.error_code
        self.observe(event, traces)
        # Avoid copying all unselected candidates into every planner step and SQLite receipt.
        return replace(result, output=output)


class DemoRuntime(CaseResolutionRuntime):
    """Use the original coordinator, guards, persistence and confirmation executor.

    The original full planner requires both status reads. For a narrower task
    build only the requested read sequence, using the original receipt executor.
    """
    def __init__(self, core, store, rag, observe, faults=None):
        super().__init__(base_contract=core.base_contract, base_url=core.base_url,
            store=store, model=ScopedPlanner(core.model),
            react_budget=ReActBudget(total_timeout_ms=600_000),
            confirmation_ttl_seconds=core.confirmation_ttl_seconds)
        self.rag, self.observe, self.faults = rag, observe, faults

    def _client(self, *, user_id, session_id):
        actor = {"user_id": user_id, "session_id": session_id}
        if actor != ACTOR:
            raise ValueError("Demo actor mismatch")
        return ObservedClient(self.base_url, self.rag, self.observe, actor, self.faults)

    def _execute_small_workflow(self, *, request, contract, domain, route, fault_plan):
        if route != "deterministic_workflow":
            return super()._execute_small_workflow(request=request, contract=contract, domain=domain,
                                                  route=route, fault_plan=fault_plan)
        goals = set(request.requested_goal_ids)
        task = ReActTask(case_id=request.case_id, query=request.query, user_id=request.user_id,
                         session_id=request.session_id, domain=domain, application_id=request.application_id,
                         account_last4=request.account_last4, ticket_if_unresolved=request.ticket_if_unresolved)
        executor = BoundedReActAgent(contract=contract, model=self.model,
                                     http_client=self._client(**ACTOR), now_ms=self.now_ms)
        state = self._initial_state(request)
        log = []
        run_id = uuid4().hex

        def read(name, **arguments):
            nonlocal state
            state, observation, ok, error = executor.execute_read_action(action=RawAction(name, arguments),
                state=state, task=task, run_id=run_id, model_call=len(log) + 1, fault_modes=())
            log.append(dict(stage="workflow_step", tool=name, success=ok, error=error,
                            request_ids=observation.get("request_ids", [])))
            return state.receipts[-1].output if ok else None

        app = loan = {}
        if GOAL_APPLICATION in goals:
            app = read("application_status", application_id=request.application_id)
        if GOAL_LOAN in goals and app is not None:
            loan = read("loan_status", account_last4=request.account_last4)
        if GOAL_POLICY in goals and app is not None and loan is not None:
            if GOAL_CHECKLIST in goals:
                query = "Federal student aid FAFSA verification supporting documents for student aid applications"
                if loan.get("payment_status_code") == "payment_issue":
                    query += " and student loan payment issues"
            else:
                query = request.query[:500]
            policy = read("policy_search", query=query, top_k=self.rag.context_top_k)
            if GOAL_CHECKLIST in goals and policy and policy.get("evidence_ids") and app:
                docs = read("required_documents", case_id=request.case_id,
                            status_code=app["status_code"], evidence_ids=policy["evidence_ids"])
                if docs:
                    read("checklist_validation", case_id=request.case_id,
                         candidate_document_ids=app["missing_document_ids"],
                         required_document_ids=docs["document_ids"], evidence_ids=docs["evidence_ids"])
        successful = {receipt.receipt_type for receipt in state.receipts if receipt.success}
        missing = tuple(goal.goal_id for goal in contract.goals
                        if not set(goal.required_receipt_types).issubset(successful))
        state = replace(state, unresolved_required_goals=missing)
        readiness = verify_completion(contract, replace(state, support_ticket_intent_required=False),
                                      now_ms=self.now_ms())
        if request.ticket_if_unresolved and state.open_external_issues and readiness.task_completed:
            draft = DeterministicCaseResolutionWorkflow.build_support_ticket_draft(
                case_id=state.case_id, open_external_issues=state.open_external_issues)
            state = replace(state, support_ticket_requested=True, support_ticket_payload_sha256=draft.payload_sha256)
            log.append(dict(stage="draft_ticket", write_executed=False))
        check = verify_completion(contract, state, now_ms=self.now_ms())
        log.append(dict(stage="completion_check", **check.to_dict()))
        return WorkflowRun(state=state, completion_check=check, trace=tuple(log))
