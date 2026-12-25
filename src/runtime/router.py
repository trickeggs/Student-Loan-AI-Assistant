"""Recognize out-of-scope requests without loading other knowledge bases."""
import re

_SUPPORTED_DOMAIN_MARKERS: dict[str, tuple[str, ...]] = {
    "dmv": (
        "dmv",
        "driver license",
        "driving license",
        "vehicle registration",
        "registration renewal",
        "license plate",
        "vehicle title",
        "title transfer",
        "learner permit",
        "road test",
    ),
    "ssa": (
        "social security",
        "ssa",
        "supplemental security income",
        "ssi",
        "ssdi",
        "survivor benefit",
        "retirement benefit",
        "social security card",
    ),
    "studentaid": (
        "federal student aid",
        "studentaid",
        "fafsa",
        "federal loan",
        "federal loans",
        "student loan",
        "pell grant",
        "financial aid",
        "loan discharge",
        "repayment plan",
    ),
    "va": (
        "veterans affairs",
        "va",
        "veteran benefit",
        "veteran education",
        "va benefit",
        "va compensation",
        "va disability",
        "va pension",
        "va claim",
        "gi bill",
        "service-connected",
        "disability compensation",
        "veteran pension",
    ),
}


def _contains_bounded_marker(lowered_text: str, marker: str) -> bool:
    cleaned = marker.lower().strip()
    if not cleaned:
        return False
    return re.search(
        rf"(?<![a-z0-9]){re.escape(cleaned)}(?![a-z0-9])",
        lowered_text,
    ) is not None


def _supported_domain_mentions(query_text: str) -> tuple[str, ...]:
    lowered = query_text.lower()
    return tuple(
        domain_id
        for domain_id, markers in _SUPPORTED_DOMAIN_MARKERS.items()
        if any(_contains_bounded_marker(lowered, marker) for marker in markers)
    )


def supported_domain_mentions(query_text: str) -> tuple[str, ...]:
    """Return high-precision explicit domain mentions from the current query."""

    return _supported_domain_mentions(query_text)


def loan_scope() -> dict:
    """Fixed product scope. The score is a routing constant, not model confidence."""
    return {"domain": "studentaid", "confidence": 1.0, "reason": "Student loan service",
            "top2_domains": ["studentaid"], "raw_scores": {"studentaid": 1.0},
            "source": "student_loan_scope", "abstained": False, "structured_conflict": False}
