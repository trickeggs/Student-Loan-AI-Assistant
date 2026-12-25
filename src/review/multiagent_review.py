from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

from src.runtime.types import AgentRequest, AgentResponse, Citation, RouterDecision


EVIDENCE_EXEMPT_TOOLS = {
    "ask_clarification",
    "handoff_human_support",
    "query_application_status",
    "query_loan_servicer_status",
    "no_tool",
}


@dataclass(frozen=True)
class ReviewFinding:
    agent: str
    model_tier: str
    decision: str
    severity: str
    message: str
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "model_tier": self.model_tier,
            "decision": self.decision,
            "severity": self.severity,
            "message": self.message,
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class ReviewVerdict:
    status: str
    unsupported_claim_detected: bool
    needs_clarification: bool
    override_applied: bool
    draft_answer_supported: bool
    final_answer_supported: bool
    model_tiers: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "unsupported_claim_detected": self.unsupported_claim_detected,
            "needs_clarification": self.needs_clarification,
            "override_applied": self.override_applied,
            "draft_answer_supported": self.draft_answer_supported,
            "final_answer_supported": self.final_answer_supported,
            "model_tiers": dict(self.model_tiers),
        }


@dataclass(frozen=True)
class MultiAgentReviewResult:
    router_decision: RouterDecision
    draft_response: AgentResponse
    final_response: AgentResponse
    review_trace: tuple[ReviewFinding, ...]
    review_verdict: ReviewVerdict

    def to_dict(self) -> dict[str, Any]:
        return {
            "router_decision": self.router_decision.to_dict(),
            "draft_response": self.draft_response.to_dict(),
            "final_response": self.final_response.to_dict(),
            "review_trace": [item.to_dict() for item in self.review_trace],
            "review_verdict": self.review_verdict.to_dict(),
        }


def _citation_text(citations: tuple[Citation, ...]) -> str:
    return " ".join(
        f"{item.title} {item.source} {item.snippet}" for item in citations
    ).lower()


def _contains_any(text: str, markers: tuple[str, ...]) -> bool:
    lowered = text.lower()
    return any(marker.lower() in lowered for marker in markers)


def _has_policy_claim(answer: str) -> bool:
    return _contains_any(
        answer,
        (
            "eligible",
            "penalty",
            "benefit",
            "tax",
            "loan",
            "medicare",
            "ssi",
            "social security",
            "irs",
            "fafsa",
            "part b",
            "student aid",
            "可以",
            "不能",
            "需要",
            "必须",
            "资格",
            "罚金",
            "税",
            "欠税",
            "贷款",
            "社保",
            "退休",
            "学生资助",
            "福利",
            "医保",
            "申请",
        ),
    )


def _has_overconfident_or_conflicting_claim(answer: str, citations: tuple[Citation, ...]) -> bool:
    evidence = _citation_text(citations)
    if _contains_any(
        answer,
        (
            "一定",
            "保证",
            "肯定",
            "绝对",
            "所有人都",
            "不需要查看",
            "always",
            "guarantee",
            "certainly",
        ),
    ):
        return True

    denies_penalty = _contains_any(
        answer,
        (
            "不会有罚金",
            "没有罚金",
            "免罚",
            "no penalty",
            "never penal",
            "will not have a penalty",
        ),
    )
    evidence_mentions_penalty = _contains_any(
        evidence,
        ("penalty", "late enrollment", "罚金", "晚注册"),
    )
    return denies_penalty and evidence_mentions_penalty


def _evidence_exempt(response: AgentResponse) -> bool:
    return (
        response.needs_clarification
        or response.domain == "fallback"
        or response.used_tool in EVIDENCE_EXEMPT_TOOLS
    )


def _safe_override_answer(request: AgentRequest, findings: tuple[ReviewFinding, ...]) -> str:
    triggered = "; ".join(
        item.message for item in findings if item.severity in {"medium", "high"}
    )
    prefix = "审核回路发现草稿回答的证据边界不够稳定"
    if triggered:
        prefix = f"{prefix}：{triggered}"
    return (
        f"{prefix}。我不能直接确认这个结论。"
        "请补充更具体的政策页面、身份条件、日期或申请编号，"
        f"也可以重新检索后再回答这个问题：{request.query}"
    )


class MultiAgentReviewLoop:
    """A deterministic reviewer ensemble around the routed-agent draft."""

    def __init__(self, router_confidence_threshold: float = 0.35) -> None:
        self.router_confidence_threshold = router_confidence_threshold

    def review(
        self,
        request: AgentRequest,
        router_decision: RouterDecision,
        draft_response: AgentResponse,
    ) -> MultiAgentReviewResult:
        findings = (
            self._evidence_researcher(draft_response),
            self._citation_verifier(draft_response),
            self._risk_reviewer(router_decision, draft_response),
        )
        final_response, verdict = self._coordinate(request, draft_response, findings)
        return MultiAgentReviewResult(
            router_decision=router_decision,
            draft_response=draft_response,
            final_response=final_response,
            review_trace=findings,
            review_verdict=verdict,
        )

    def _evidence_researcher(self, response: AgentResponse) -> ReviewFinding:
        if response.citations:
            return ReviewFinding(
                agent="evidence_researcher",
                model_tier="small_deterministic_reviewer",
                decision="evidence_present",
                severity="low",
                message=f"Found {len(response.citations)} retrieval citation(s).",
                evidence=tuple(item.chunk_id for item in response.citations[:3]),
            )
        if _evidence_exempt(response):
            return ReviewFinding(
                agent="evidence_researcher",
                model_tier="small_deterministic_reviewer",
                decision="evidence_exempt",
                severity="low",
                message=f"No citation required for tool={response.used_tool}.",
                evidence=(response.used_tool,),
            )
        return ReviewFinding(
            agent="evidence_researcher",
            model_tier="small_deterministic_reviewer",
            decision="missing_evidence",
            severity="high",
            message="Policy answer has no retrieval citation or tool boundary.",
        )

    def _citation_verifier(self, response: AgentResponse) -> ReviewFinding:
        unsupported = False
        evidence: tuple[str, ...] = ()
        if _has_overconfident_or_conflicting_claim(response.answer, response.citations):
            unsupported = True
            evidence = ("overconfident_or_conflicting_policy_claim",)
        elif not response.citations and not _evidence_exempt(response) and _has_policy_claim(response.answer):
            unsupported = True
            evidence = ("policy_claim_without_citation",)

        if unsupported:
            return ReviewFinding(
                agent="citation_verifier",
                model_tier="small_deterministic_reviewer",
                decision="unsupported_claim_detected",
                severity="high",
                message="Draft contains a policy claim that is not safely supported by citations.",
                evidence=evidence,
            )
        return ReviewFinding(
            agent="citation_verifier",
            model_tier="small_deterministic_reviewer",
            decision="claims_supported_or_nonclaim",
            severity="low",
            message="No unsupported policy claim detected in the draft.",
        )

    def _risk_reviewer(
        self,
        router_decision: RouterDecision,
        response: AgentResponse,
    ) -> ReviewFinding:
        if response.needs_clarification or response.domain == "fallback":
            return ReviewFinding(
                agent="risk_reviewer",
                model_tier="small_deterministic_reviewer",
                decision="clarification_needed",
                severity="medium",
                message="The draft already asks for clarification or fell back.",
                evidence=(response.used_tool,),
            )
        if not router_decision.domain or router_decision.confidence < self.router_confidence_threshold:
            return ReviewFinding(
                agent="risk_reviewer",
                model_tier="small_deterministic_reviewer",
                decision="low_router_confidence",
                severity="medium",
                message="Router confidence is too low for a direct policy answer.",
                evidence=(f"{router_decision.confidence:.4f}",),
            )
        return ReviewFinding(
            agent="risk_reviewer",
            model_tier="small_deterministic_reviewer",
            decision="risk_acceptable",
            severity="low",
            message="No extra clarification risk detected.",
        )

    def _coordinate(
        self,
        request: AgentRequest,
        draft_response: AgentResponse,
        findings: tuple[ReviewFinding, ...],
    ) -> tuple[AgentResponse, ReviewVerdict]:
        unsupported = any(item.decision == "unsupported_claim_detected" for item in findings)
        missing_evidence = any(item.decision == "missing_evidence" for item in findings)
        clarification = any(
            item.decision in {"clarification_needed", "low_router_confidence"} for item in findings
        )
        override_applied = unsupported or (missing_evidence and not clarification)
        draft_supported = not unsupported and not missing_evidence

        if override_applied:
            final_response = replace(
                draft_response,
                answer=_safe_override_answer(request, findings),
                needs_clarification=True,
                used_tool="review_override",
                final_task_success=False,
            )
            status = "revised_by_review"
            needs_clarification = True
            final_supported = True
        elif clarification:
            final_response = draft_response
            status = "clarify_or_fallback"
            needs_clarification = True
            final_supported = True
        else:
            final_response = draft_response
            status = "approved"
            needs_clarification = False
            final_supported = draft_supported

        verdict = ReviewVerdict(
            status=status,
            unsupported_claim_detected=unsupported,
            needs_clarification=needs_clarification,
            override_applied=override_applied,
            draft_answer_supported=draft_supported,
            final_answer_supported=final_supported,
            model_tiers={
                "domain_router": "student_loan_scope",
                "domain_agent": "qwen_base_or_verified_receipt",
                "evidence_researcher": "small_deterministic_reviewer",
                "citation_verifier": "small_deterministic_reviewer",
                "risk_reviewer": "small_deterministic_reviewer",
                "coordinator": "deterministic_coordinator",
            },
        )
        return final_response, verdict
