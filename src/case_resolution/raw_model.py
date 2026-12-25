from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class RawModelResponse:
    raw_text: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_ms: float = 0.0
    model_id: str = ""


class RawTextModel(Protocol):
    model_id: str

    def generate(self, system_prompt: str, user_prompt: str) -> RawModelResponse:
        ...
