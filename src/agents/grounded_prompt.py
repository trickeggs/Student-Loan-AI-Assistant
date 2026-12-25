from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any


DEFAULT_GROUNDED_PROMPT_VERSION = "aligned_grounded_qa_en_v1"

_SYSTEM_PROMPTS = {
    DEFAULT_GROUNDED_PROMPT_VERSION: (
        "You are a public-service policy QA assistant. Answer using only the provided "
        "evidence. If the evidence does not support a final answer, state that the "
        "information is insufficient. If one missing user detail is required, ask a "
        "concise clarification question. Do not invent deadlines, offices, contact "
        "details, personal status, eligibility, payment amounts, or policy details. "
        "Do not include hidden reasoning."
    ),
}


def supported_prompt_versions() -> tuple[str, ...]:
    return tuple(sorted(_SYSTEM_PROMPTS))


def grounded_system_prompt(
    prompt_version: str = DEFAULT_GROUNDED_PROMPT_VERSION,
) -> str:
    try:
        return _SYSTEM_PROMPTS[prompt_version]
    except KeyError as exc:
        supported = ", ".join(supported_prompt_versions())
        raise ValueError(
            f"Unsupported grounded prompt version: {prompt_version}. Supported: {supported}"
        ) from exc


def _history_text(dialog_history: Sequence[str]) -> str:
    cleaned = [str(item).strip() for item in dialog_history if str(item).strip()]
    return "\n".join(cleaned) if cleaned else "not_provided"


def _evidence_text(item: Any) -> str:
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, Mapping):
        for key in ("content", "text", "snippet"):
            value = item.get(key)
            if value is not None and str(value).strip():
                return str(value).strip()
        return ""
    for attribute in ("content", "text", "snippet"):
        value = getattr(item, attribute, None)
        if value is not None and str(value).strip():
            return str(value).strip()
    return ""


def build_grounded_qa_user_prompt(
    *,
    domain: str,
    query: str,
    dialog_history: Sequence[str] = (),
    evidence: Iterable[Any] = (),
) -> str:
    evidence_lines = [
        f"[Evidence {index}] {text}"
        for index, item in enumerate(evidence, start=1)
        if (text := _evidence_text(item))
    ]
    evidence_block = "\n".join(evidence_lines) if evidence_lines else "not_provided"
    return (
        "Answer using only the provided evidence.\n\n"
        f"Domain: {domain}\n"
        f"Evidence:\n{evidence_block}\n\n"
        f"History:\n{_history_text(dialog_history)}\n\n"
        f"User question:\n{query.strip()}"
    )


def build_grounded_qa_messages(
    *,
    domain: str,
    query: str,
    dialog_history: Sequence[str] = (),
    evidence: Iterable[Any] = (),
    prompt_version: str = DEFAULT_GROUNDED_PROMPT_VERSION,
) -> list[dict[str, str]]:
    return [
        {
            "role": "system",
            "content": grounded_system_prompt(prompt_version),
        },
        {
            "role": "user",
            "content": build_grounded_qa_user_prompt(
                domain=domain,
                query=query,
                dialog_history=dialog_history,
                evidence=evidence,
            ),
        },
    ]
