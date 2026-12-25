from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class QueryExpansionRule:
    domain: str
    label: str
    marker_groups: tuple[tuple[str, ...], ...]
    expansion: str

QUERY_EXPANSION_RULES: tuple[QueryExpansionRule, ...] = (
    QueryExpansionRule(
        domain="studentaid",
        label="studentaid_tpd_discharge",
        marker_groups=(
            ("永久残疾", "永久残障", "残障", "残疾", "disability"),
            ("学生贷款", "联邦学生贷款", "助学贷款", "贷款", "tpd", "免", "减免", "discharge"),
        ),
        expansion=(
            "Federal Student Aid TPD discharge total and permanent disability "
            "federal student loan discharge TEACH Grant 永久残障 学生贷款 减免"
        ),
    ),
    QueryExpansionRule(
        domain="studentaid",
        label="studentaid_fafsa_citizenship",
        marker_groups=(
            ("fafsa",),
            ("公民身份", "citizenship", "eligible noncitizen", "资助资格"),
        ),
        expansion=(
            "FAFSA citizenship status eligible noncitizen Federal Student Aid eligibility "
            "公民身份 资助资格"
        ),
    ),
    QueryExpansionRule(
        domain="studentaid",
        label="studentaid_tpd_status",
        marker_groups=(
            ("tpd",),
            ("申请状态", "进度", "状态", "追踪", "查"),
        ),
        expansion="StudentAid.gov TPD application status track application 申请状态 追踪",
    ),
)


def _matches_rule(text: str, rule: QueryExpansionRule) -> bool:
    lowered = text.lower()
    return all(
        any(marker.lower() in lowered for marker in marker_group)
        for marker_group in rule.marker_groups
    )


def matched_query_expansions(
    text: str,
    *,
    domain: str | None = None,
) -> tuple[QueryExpansionRule, ...]:
    return tuple(
        rule
        for rule in QUERY_EXPANSION_RULES
        if (domain is None or rule.domain == domain) and _matches_rule(text, rule)
    )


def expand_query_for_domain(
    query: str,
    domain: str,
    dialog_history: tuple[str, ...] = (),
) -> tuple[str, tuple[QueryExpansionRule, ...]]:
    context_text = "\n".join([query, *dialog_history]).strip()
    rules = matched_query_expansions(context_text, domain=domain)
    if not rules:
        return query, ()
    return " ".join([query, *(rule.expansion for rule in rules)]), rules
