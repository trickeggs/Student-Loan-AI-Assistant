from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class BoundaryRouteDecision:
    route: str
    reason: str


@dataclass(frozen=True)
class TaskFeatures:
    """Explicit business features used by the boundary router.

    `source` is retained so an evaluation can distinguish caller-supplied
    structure from a best-effort normalizer inference.  The router consumes
    these fields only; it does not inspect the original query.
    """

    requested_goal_ids: tuple[str, ...]
    requires_personal_data: bool
    missing_required_fields: tuple[str, ...]
    observation_dependent: bool
    dependencies_precomputable: bool
    write_intent: bool
    confirmation_required: bool
    policy_only: bool
    single_status_query: bool
    operational_goal_count: int
    source: str = "structured_request"

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["requested_goal_ids"] = list(self.requested_goal_ids)
        payload["missing_required_fields"] = list(self.missing_required_fields)
        return payload


@dataclass(frozen=True)
class FeatureBoundaryRouteDecision:
    route: str
    reason: str
    features: TaskFeatures

    def to_dict(self) -> dict[str, Any]:
        return {
            "route": self.route,
            "reason": self.reason,
            "features": self.features.to_dict(),
        }


def route_task_features(features: TaskFeatures) -> FeatureBoundaryRouteDecision:
    """Select an execution paradigm from a normalized task description."""

    if not features.requested_goal_ids:
        return FeatureBoundaryRouteDecision(
            "no_tool",
            "the normalized request contains no operational or evidence goal",
            features,
        )
    if features.missing_required_fields:
        fields = ",".join(features.missing_required_fields)
        return FeatureBoundaryRouteDecision(
            "clarification_workflow",
            f"required task fields are missing: {fields}",
            features,
        )
    if features.policy_only:
        return FeatureBoundaryRouteDecision(
            "rag_workflow",
            "the task requests policy evidence without personal status access",
            features,
        )
    if features.single_status_query:
        return FeatureBoundaryRouteDecision(
            "deterministic_workflow",
            "one status tool is sufficient and its execution order is fixed",
            features,
        )
    if features.dependencies_precomputable and not features.observation_dependent:
        return FeatureBoundaryRouteDecision(
            "plan_and_execute",
            "the multi-step dependency graph is known before tool execution",
            features,
        )
    if features.observation_dependent:
        return FeatureBoundaryRouteDecision(
            "bounded_react",
            "later actions depend on status and evidence observations",
            features,
        )
    return FeatureBoundaryRouteDecision(
        "deterministic_workflow",
        "the normalized task has a fixed bounded execution path",
        features,
    )


def route_case_boundary(
    *,
    query: str,
    application_id: str,
    account_last4: str,
) -> BoundaryRouteDecision:
    lowered = query.lower()
    no_tool_markers = (
        "rewrite",
        "say hello",
        "summarize this conversation",
        "do not use a tool",
        "do not access any account",
        "no status investigation",
    )
    if any(marker in lowered for marker in no_tool_markers):
        return BoundaryRouteDecision("no_tool", "request explicitly excludes account work")
    policy_markers = (
        "what the phrase",
        "what does",
        "explain the policy",
        "policy fact",
    )
    if any(marker in lowered for marker in policy_markers) and not (
        application_id or account_last4
    ):
        return BoundaryRouteDecision("rag_workflow", "policy fact without personal status")
    if not application_id or not account_last4:
        return BoundaryRouteDecision(
            "clarification_workflow",
            "multi-goal case is missing a required identifier",
        )
    plan_markers = (
        "known sequence",
        "explicit dependency plan",
        "fixed five-step",
        "predeclared ordered plan",
        "workflow order is already known",
        "explicit plan",
    )
    if any(marker in lowered for marker in plan_markers):
        return BoundaryRouteDecision(
            "plan_and_execute",
            "dependencies are explicit before execution",
        )
    return BoundaryRouteDecision(
        "bounded_react",
        "multi-goal investigation depends on tool observations",
    )
