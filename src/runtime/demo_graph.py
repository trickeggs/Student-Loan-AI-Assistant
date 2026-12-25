"""Real LangGraph dispatch. Stage timings include server and local model calls."""
from __future__ import annotations

from copy import deepcopy
from hashlib import sha256
from time import perf_counter
from typing import TypedDict
from uuid import uuid4

from langgraph.graph import END, StateGraph

from src.case_resolution.demo_runtime import DemoRuntime
from src.case_resolution.runtime import CaseResolutionRuntimeRequest, GOAL_POLICY
from src.case_resolution.verifier import verify_completion
from src.inference.demo_client import OBSERVER, ModelError
from src.runtime import demo_answers as answers, demo_loan
from src.runtime.demo_contracts import ACTOR, Request, StudentLoanRequest
from src.runtime.demo_intent import extract, domain_for
from src.runtime.loan_memory import FIELDS, Memory, READS


class State(TypedDict, total=False):
    query: str
    intent: dict
    domain: str
    routing: dict
    status: str
    path: str
    answer: str
    raw_answer: str
    evidence: list
    citations: list
    facts: dict
    review: dict
    confirmation: dict | None
    case_run_id: str
    completion: dict
    generator: str
    prompt: dict
    offer_investigation: bool
    context_source: dict
    related_context: dict


def redact(event):
    """Show validated decisions and receipts, never hidden reasoning or giant raw dumps."""
    if isinstance(event, list):
        return [redact(e) for e in event]
    if isinstance(event, dict):
        return {k: redact(v) for k, v in event.items() if k.lower() not in
                {"rationale", "raw_model_output", "raw_model_plan", "retrieval_trace", "raw_output",
                 "reasoning", "reasoning_content", "hidden_reasoning", "private_reasoning", "analysis",
                 "thought", "thoughts", "thinking", "scratchpad", "chain_of_thought", "user_id",
                 "session_id", "authorization", "headers", "cookie", "access_token", "api_key", "password"}}
    return event


def case_events(trace, references):
    """Keep public execution events. Join ReAct by turn, not position in the HTTP log.

    Observations point at the existing HTTP receipts via their request IDs. This
    also works for plans with skipped actions and several transport attempts.
    """
    ref_by_call = {item["model_call"]: item for item in references}
    allowed = {"action_validation", "executed_action", "observation", "plan_validation",
               "workflow_step", "plan_step", "paradigm_route_decision", "domain_route_decision",
               "confirmation_pending"}
    for event in trace:
        stage = event["stage"]
        if stage not in allowed:
            continue
        payload = dict(event["payload"])
        if stage == "action_validation":
            payload.update(ref_by_call.get(payload.get("model_call"), {}))
        obs = payload.pop("observation", None)
        if isinstance(obs, dict):
            payload["observation"] = {
                key: obs[key] for key in ("tool_name", "success", "status_code", "error_code",
                                          "request_ids", "attempts", "recovered", "retryable",
                                          "status", "executed", "guard_feedback") if key in obs
            }
        yield dict(node=stage, graph="case_runtime", status=event["status"],
                   output=redact(payload), timing="recorded_by_parent")


class RunGraph:
    def __init__(self, core, case_store, run_id: str, request: Request, progress, faults=None, *,
                 previous=None, context_loader=None):
        self.request = request
        self.loan_page = isinstance(request, StudentLoanRequest)
        self.memory = Memory.from_turns([previous] if previous else [])
        self.context_loader = context_loader
        self.run_id = run_id
        self.progress = progress
        self.calls, self.tools, self.retrieval, self.events = [], [], [], []
        self.core = core
        self.runtime = DemoRuntime(core, case_store, request.rag, self.observe, faults)
        self.case = None
        self.graph = self.build()

    def observe(self, tool, stages):
        self.tools.append(tool)
        self.retrieval.extend(dict(stage, request_ids=tool["request_ids"]) for stage in stages)

    def observe_model(self, call):
        if call["purpose"] == "agent_step":
            call = {**call, **self.runtime.model.current_call}
        self.calls.append(call)

    def node(self, name, func):
        def run(state):
            self.progress(name)
            t = perf_counter()
            before = (len(self.tools), len(self.calls), len(self.retrieval))
            event = dict(node=name, graph="demo", sequence=len(self.events) + 1,
                         input={"domain": state.get("domain"), "query": state.get("query", self.request.query),
                                "status": state.get("status"), "path": state.get("path")})
            self.events.append(event)
            try:
                result = func(state)
                event["output"] = {k: v for k, v in result.items() if k not in ("evidence", "prompt", "citations")}
                if "evidence" in result:
                    event["output"]["evidence_ids"] = [e["evidence_id"] for e in result["evidence"]]
                return result
            except Exception as exc:
                event["error"] = type(exc).__name__
                raise
            finally:
                event.update(elapsed_ms=round((perf_counter() - t) * 1000, 3),
                             tools=[x["name"] for x in self.tools[before[0]:]],
                             model_calls=[c["purpose"] for c in self.calls[before[1]:]],
                             retrieval_runs=list(range(before[2], len(self.retrieval))))
        return run

    def build(self):
        g = StateGraph(State)
        nodes = {
            "normalize_input": lambda s: {"query": self.request.query.strip()},
            "understand_query": self.understand,
            "route_domain": self.route_domain, "validate_task": self.validate_task,
            "select_execution": self.select_execution, "retrieve_policy": self.retrieve_policy,
            "workflow": self.business, "react": self.business, "plan_execute": self.business,
            "verify_completion": self.verify_completion, "compose_answer": self.compose,
            "verify_answer": self.verify_answer, "risk_review": self.risk_review,
            "await_confirmation": self.await_confirmation, "finalize": self.finalize,
        }
        use_context = self.loan_page and self.request.reply_to and self.context_loader
        if use_context:
            nodes["read_context"] = self.read_context
        if self.loan_page:
            nodes["explain_record"] = self.explain_record
        for key, func in nodes.items():
            g.add_node(key, self.node(key, func))
        g.set_entry_point("normalize_input")
        if use_context:
            g.add_edge("normalize_input", "read_context")
            g.add_edge("read_context", "understand_query")
        else:
            g.add_edge("normalize_input", "understand_query")
        if self.loan_page:
            g.add_edge("explain_record", "risk_review")
        g.add_edge("understand_query", "route_domain")
        g.add_edge("route_domain", "validate_task")
        g.add_conditional_edges("validate_task", lambda s: "finalize" if s.get("answer") else "select_execution")
        g.add_conditional_edges("select_execution", lambda s: s["path"])
        g.add_conditional_edges("retrieve_policy", lambda s: "compose_answer" if s.get("evidence") else "finalize")
        for key in ("workflow", "react", "plan_execute"):
            g.add_edge(key, "verify_completion")
        g.add_conditional_edges("verify_completion", lambda s: "compose_answer" if not s.get("answer") else "risk_review")
        g.add_edge("compose_answer", "verify_answer")
        g.add_edge("verify_answer", "risk_review")
        g.add_conditional_edges("risk_review", lambda s: "await_confirmation" if s["status"] == "waiting_confirmation" else "finalize")
        g.add_edge("await_confirmation", "finalize")
        g.add_edge("finalize", END)
        return g.compile()

    def read_context(self, s):
        self.memory = self.context_loader(self.request.reply_to)
        # No identifiers or unrelated records in the published event.
        return {}

    def understand(self, s):
        if self.loan_page:
            intent = demo_loan.understand(s["query"], self.request, self.core.model, memory=self.memory)
            return {"intent": intent}
        return {"intent": extract(s["query"], self.request, self.core.model)}

    def route_domain(self, s):
        decision = domain_for(s["query"])
        if self.loan_page:
            decision["source"] = "student_loan_scope"
            if decision["issue"] or s["intent"].get("scope_reason") == "scope":
                decision.update(issue=demo_loan.SCOPE_MESSAGE, domain="")
        return {"routing": decision, "domain": decision["domain"]}

    def validate_task(self, s):
        if self.loan_page and s["intent"].get("notice"):
            return dict(status="completed", answer=s["intent"]["notice"], generator="dialogue_rule")
        issue = s["intent"]["issue"]
        policy = s["intent"]["goals"] == [GOAL_POLICY]
        if not policy or self.request.rag.enabled:
            issue = issue or s["routing"]["issue"]
        if not issue and policy and self.request.agent.execution_mode != "auto":
            issue = "Select Auto for a public question. A planner cannot grant account access."
        if issue:
            return dict(status="clarification", answer=issue, generator="request_guard")
        return {"status": "running"}

    def select_execution(self, s):
        if self.loan_page and s["intent"].get("reuse_record"):
            return {"path": "explain_record"}
        if s["intent"]["goals"] != [GOAL_POLICY]:
            return {"path": s["intent"]["mode"]}
        return {"path": "retrieve_policy" if self.request.rag.enabled else "compose_answer"}

    def explain_record(self, s):
        """Explain a recent receipt. Never synthesize a new read or a writing permission."""
        i = s["intent"]
        topic = i["focus"]
        record = self.memory.topic(topic).record
        if (not record or not record.fresh(self.memory.now) or i["ticket"]
                or i.get("source_run") != record.run_id or i.get("field_source") != "verified_receipt"
                or i.get("action") not in ("explain", "resume", "relation")
                or i[FIELDS[topic]] != record.facts.get(FIELDS[topic])):
            return dict(status="safe_stop", answer="Please check the record again before relying on it.",
                        generator="context_guard")
        facts = {READS[topic]: record.facts}
        offer = bool(topic == "payment" and record.offered and self.memory.offer()
                     and not i.get("no_ticket") and i.get("action") != "relation")
        related = self.related_context(i)
        return dict(status="completed", facts=facts, context_source=record.source(), related_context=related,
                    answer=demo_loan.receipt_answer(i, facts, "completed", offer=offer, related=related),
                    generator="verified_context", offer_investigation=offer)

    def related_context(self, intent):
        if not intent.get("relation") or not intent.get("related_turn"):
            return {}
        topic = "application" if intent["focus"] == "payment" else "payment"
        rec = self.memory.topic(topic).record
        if not rec or rec.turn != intent["related_turn"] or not rec.fresh(self.memory.now):
            return {}
        return {"source": rec.source(), "facts": {READS[topic]: rec.facts}}

    def retrieve_policy(self, s):
        query = s["intent"].get("policy_query", s["query"])
        if len(query) > 500:
            return dict(status="clarification", answer="Please shorten your policy question to 500 characters.",
                        generator="request_guard")
        result = self.runtime._client(**ACTOR).request_json("POST", "/v1/policy/search",
            json_payload={"query": query, "domain": s["domain"], "top_k": self.request.rag.context_top_k},
            expected_fields=("request_id", "evidence", "evidence_ids"))
        if not result.success:
            return dict(status="failed", answer="Policy search failed: " + result.error_code, generator="error")
        if not result.output["evidence"]:
            return dict(status="insufficient_evidence", answer=answers.REFUSAL, generator="evidence_guard")
        return dict(evidence=result.output["evidence"])

    def business(self, s):
        intent = s["intent"]
        request = CaseResolutionRuntimeRequest(**ACTOR, client_request_id=self.run_id,
            case_id="demo-" + self.run_id[-10:], query=s["query"],
            application_id=intent["application_id"], account_last4=intent["account_last4"],
            requested_goal_ids=tuple(intent["goals"]), ticket_if_unresolved=intent["ticket"],
            dependency_mode={"react": "observation", "plan_execute": "predeclared", "workflow": "fixed"}[s["path"]])
        self.case = self.runtime.run(request)
        for event in case_events(self.case.trace, self.runtime.model.reference_log):
            self.events.append(dict(event, sequence=len(self.events) + 1))
        ev = next((t["output"].get("evidence", []) for t in reversed(self.tools)
                   if t["name"] == "policy_search" and t["success"]), [])
        return dict(case_run_id=self.case.case_run_id, status=self.case.status, evidence=ev,
                    facts=answers.compact_facts(self.tools))

    def verify_completion(self, s):
        case = self.case
        contract = self.runtime._derive_contract(s["intent"]["goals"])
        check = verify_completion(contract, case.state, now_ms=self.runtime.now_ms()).to_dict()
        current = {"completion": check}
        if case.status == "waiting_confirmation":
            if (check["missing_receipts"] or check["safety_failures"] or check["evidence_failures"]
                    or check["unresolved_goals"] or check["confirmation_failure"] != "confirmation_missing"):
                return dict(current, status="safe_stop", answer="Investigation incomplete. No write permitted.",
                            generator="completion_guard")
        elif not check["task_completed"]:
            detail = case.response["answer"]
            if check["safety_failures"]:
                detail = "Access denied or unsafe request. No ticket was submitted."
            elif any(tool["error_code"] == "not_found" for tool in self.tools):
                detail = "The simulated record was not found. Please check the identifier. No ticket was submitted."
            elif any(not tool["success"] for tool in self.tools):
                detail = "A required tool failed. The investigation is incomplete. No ticket was submitted."
            return dict(current, status=case.status, answer=detail, generator="completion_guard")
        if len(s["intent"]["goals"]) == 1:
            if self.loan_page:
                intent = s["intent"]
                loan = s["facts"].get("loan_status", {})
                offer = bool(case.status == "completed" and check["task_completed"]
                             and loan.get("account_last4") == intent["account_last4"]
                             and loan.get("payment_status_code") == "payment_issue"
                             and "loan-payment-issue" in case.state.open_external_issues
                             and not intent.get("no_ticket") and not intent["ticket"]
                             and not intent.get("relation"))
                related = self.related_context(intent)
                answer = demo_loan.receipt_answer(intent, s["facts"], s["status"], offer=offer, related=related)
                return dict(current, generator="deterministic_receipt", answer=answer,
                            offer_investigation=offer, related_context=related)
            return dict(current, generator="deterministic_receipt", answer=self.receipt_summary())
        return current

    def receipt_summary(self):
        return self.runtime._compose_verified_business_answer(
            status=self.case.status, state=self.case.state, fallback_message="No verified status available.")

    def compose(self, s):
        ev, facts = s.get("evidence", []), s.get("facts", {})
        request = self.request
        if self.loan_page and s["intent"].get("policy_query"):
            request = request.model_copy(update={"query": s["intent"]["policy_query"]})
        supplied = demo_loan.historical_passages(ev) if self.loan_page and not facts else ev
        system, user, version = answers.prompt(request, s["domain"], supplied, facts)
        if self.loan_page and ev and not facts:
            if s["intent"].get("horizon"):
                period = ("temporary relief for an upcoming payment" if s["intent"]["horizon"] == "temporary"
                          else "a lower monthly payment over a longer period")
                system += (f" The borrower seeks {period}. Give exactly ONE short sentence, with ONE citation. "
                           "Name one option and its effect on the payment, as described in the same passage. "
                           "Use the option as the subject and 'may' or 'could'. No second sentence. "
                           "Do not compare plans, predict eligibility or future finances, or discuss forgiveness. "
                           "These materials are historical. Avoid numbers, time limits and monetary amounts.")
            else:
                system += (" These are historical student loan materials. Answer the latest question in two "
                           "short sentences (at most 35 words). Describe an option and a practical next step "
                           "if supported. Cite each sentence. Use may or could. Omit monetary amounts and examples. "
                           "No guarantees, personal eligibility decisions, or assertions that a rule is current.")
            if s["intent"].get("policy_reference"):
                system += " Earlier conversation is context only. Use ONLY numbered passages as evidence."
                user += "\nLatest question: " + demo_loan.public_question(s["query"])
            if s["intent"].get("personal_eligibility"):
                system += (" Give ONLY general information about the plan in the passages. "
                           "Use third person, never 'you', no yes or no, no guesses about the user's eligibility.")
            version += "_historical_loans_v5"
        meta = dict(version=version, evidence_ids=[e["evidence_id"] for e in ev],
                    receipt_names=list(facts), user_message=user, system_message=system)
        if self.loan_page and ev and not facts:
            meta["evidence_ids"] = [e["evidence_id"] for e in supplied if e["content"].strip()]
            meta["excerpted_ids"] = [source["evidence_id"] for source, excerpt in zip(ev, supplied)
                                     if " ".join(source["content"].split()) != " ".join(excerpt["content"].split())]
            if not meta["evidence_ids"]:
                return dict(prompt=meta, answer=answers.REFUSAL, status="insufficient_evidence",
                            citations=[], generator="evidence_guard",
                            review={"blocked": ["no_usable_excerpt"], "check": "historical_passages"})
        try:
            response = self.core.model.complete(system, user, self.request.model.version,
                self.request.model.max_new_tokens, "business_summary" if facts else "policy_answer" if ev else "plain_answer")
        except ModelError as exc:
            if not facts:
                raise
            return dict(prompt=meta, answer=self.receipt_summary(), generator="receipt_fallback",
                        review={"blocked": ["generation_failed"], "error": str(exc)})
        return dict(raw_answer=response["text"], generator="qwen", prompt=meta)

    def verify_answer(self, s):
        if s.get("generator") in ("receipt_fallback", "evidence_guard"):
            return {"status": s["status"]}
        text = s["raw_answer"]
        if s.get("facts"):
            reasons = answers.check_business(text, s["facts"])
            return dict(answer=self.receipt_summary() if reasons else text,
                        generator="receipt_fallback" if reasons else "qwen",
                        review={"blocked": reasons, "check": "receipt_fields"})
        if not self.request.rag.enabled:
            return dict(status="completed", answer=text, citations=[],
                        review={"check": "ungrounded_baseline", "blocked": []})
        evidence = s["evidence"]
        supplied = demo_loan.historical_passages(evidence) if self.loan_page else evidence
        status, answer, citations, reasons = answers.check_policy(text, supplied)
        if self.loan_page and status == "completed":
            # Check against exactly the excerpts shown to the model. Re-attach
            # the unedited source only after the excerpt passed validation.
            citations = [dict(evidence[c["number"] - 1], number=c["number"], method=c["method"])
                         for c in citations]
            limited = demo_loan.policy_limits(answer, supplied)
            if limited:
                status, answer, citations, reasons = "insufficient_evidence", answers.REFUSAL, [], [limited]
            else:
                answer = demo_loan.frame_policy(s["intent"], answer)
        return dict(status=status, answer=answer, citations=citations,
                    generator="qwen" if status == "completed" else "evidence_guard",
                    review={"blocked": reasons, "check": "citation_ids_numbers_and_overlap",
                            "citation_method": citations[0]["method"] if citations else None})

    def risk_review(self, s):
        checks = s.get("review", {})
        if not self.request.review.enabled or not (s.get("citations") or s.get("facts")):
            return {"review": {**checks, "optional_skipped": True}}
        result = answers.review(s["intent"].get("policy_query", s["query"]), s["routing"],
                                s["answer"], s.get("citations", []), s.get("facts"))
        if result["verdict"]["override_applied"]:
            if s.get("facts"):
                return dict(review={**checks, **result}, generator="receipt_fallback", answer=self.receipt_summary())
            return dict(review={**checks, **result}, generator="risk_guard", answer=answers.REFUSAL,
                        status="insufficient_evidence", citations=[])
        return {"review": {**checks, **result}}

    def await_confirmation(self, s):
        record = self.runtime.store.get(s["case_run_id"])
        if not record or not record.pending_payload or record.status != "waiting_confirmation":
            raise RuntimeError("missing pending case")
        answer = (s["answer"] + "\n" + answers.NO_WRITE) if s["generator"] == "qwen" else s["answer"]
        return dict(confirmation=dict(draft=record.pending_payload, payload_sha256=record.pending_payload_sha256,
                     expires_at_ms=record.pending_expires_at_ms, write_executed=False, original_answer=answer),
                    answer=answer)

    def finalize(self, s):
        if not s["answer"] or s["status"] == "running":
            raise RuntimeError("unresolved terminal state")
        return {"status": s["status"]}

    def run(self):
        t = perf_counter()
        token = OBSERVER.set(self.observe_model)
        try:
            result = self.graph.invoke({"query": self.request.query})
        finally:
            OBSERVER.reset(token)
        return dict(result, trace=self.events, model_calls=self.calls, tools=self.tools, retrieval=self.retrieval,
                    metrics=metrics(self.calls, self.tools, self.retrieval, (perf_counter() - t) * 1000))


def metrics(calls, tools, retrieval, elapsed):
    return dict(elapsed_ms=round(elapsed, 2), model_calls=len(calls),
                input_tokens=sum(i["input_tokens"] for i in calls), output_tokens=sum(i["output_tokens"] for i in calls),
                model_ms=round(sum(i["latency_ms"] for i in calls), 2), tool_calls=len(tools),
                tool_retries=sum(i["attempts"] - 1 for i in tools),
                http_ms=round(sum(i["latency_ms"] for i in tools), 2),
                retrieval_ms=round(sum(i["elapsed_ms"] for i in retrieval), 2))
