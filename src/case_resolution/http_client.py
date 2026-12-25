from __future__ import annotations

from dataclasses import dataclass, field
import json
import time
from typing import Any, Mapping, Sequence
from uuid import uuid4

import httpx


@dataclass(frozen=True)
class HttpToolResult:
    success: bool
    status_code: int
    output: Mapping[str, Any] = field(default_factory=dict)
    attempts: int = 1
    latency_ms: float = 0.0
    error_code: str = ""
    retryable: bool = False
    recovered: bool = False
    request_ids: tuple[str, ...] = ()


class CaseResolutionHttpClient:
    """Bounded HTTP client for the local simulated case-resolution service."""

    def __init__(
        self,
        *,
        base_url: str,
        user_id: str,
        session_id: str,
        timeout_seconds: float = 2.0,
        max_attempts: int = 2,
        backoff_seconds: float = 0.0,
    ) -> None:
        if max_attempts < 1:
            raise ValueError("max_attempts must be at least 1")
        self.base_url = base_url.rstrip("/")
        self.user_id = user_id
        self.session_id = session_id
        self.timeout_seconds = timeout_seconds
        self.max_attempts = max_attempts
        self.backoff_seconds = backoff_seconds

    @staticmethod
    def _error_code(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except json.JSONDecodeError:
            return "invalid_json"
        detail = payload.get("detail", {}) if isinstance(payload, dict) else {}
        if isinstance(detail, Mapping):
            return str(detail.get("code", f"http_{response.status_code}"))
        return f"http_{response.status_code}"

    def request_json(
        self,
        method: str,
        path: str,
        *,
        json_payload: Mapping[str, Any] | None = None,
        expected_fields: Sequence[str] = (),
        extra_headers: Mapping[str, str] | None = None,
        fault_modes: Sequence[str] = (),
        request_prefix: str | None = None,
    ) -> HttpToolResult:
        started = time.perf_counter()
        request_ids: list[str] = []
        last_status = 0
        last_error = ""
        last_retryable = False
        prefix = request_prefix or uuid4().hex

        with httpx.Client(base_url=self.base_url, timeout=self.timeout_seconds, trust_env=False) as client:
            for attempt in range(1, self.max_attempts + 1):
                request_id = f"{prefix}-a{attempt}"
                request_ids.append(request_id)
                headers = {
                    "X-Request-ID": request_id,
                    "X-User-ID": self.user_id,
                    "X-Session-ID": self.session_id,
                    **dict(extra_headers or {}),
                }
                if attempt <= len(fault_modes) and fault_modes[attempt - 1]:
                    headers["X-Fault-Mode"] = fault_modes[attempt - 1]
                try:
                    response = client.request(
                        method,
                        path,
                        json=dict(json_payload) if json_payload is not None else None,
                        headers=headers,
                    )
                except httpx.TimeoutException:
                    last_status = 0
                    last_error = "timeout"
                    last_retryable = True
                    if attempt < self.max_attempts:
                        if self.backoff_seconds:
                            time.sleep(self.backoff_seconds)
                        continue
                    break
                except httpx.TransportError:
                    last_status = 0
                    last_error = "transport_error"
                    last_retryable = True
                    if attempt < self.max_attempts:
                        if self.backoff_seconds:
                            time.sleep(self.backoff_seconds)
                        continue
                    break

                last_status = response.status_code
                if response.status_code in {408, 429, 500, 502, 503, 504}:
                    last_error = self._error_code(response)
                    last_retryable = True
                    if attempt < self.max_attempts:
                        if self.backoff_seconds:
                            time.sleep(self.backoff_seconds)
                        continue
                    break
                if response.status_code >= 400:
                    last_error = self._error_code(response)
                    last_retryable = False
                    break

                try:
                    payload = response.json()
                except json.JSONDecodeError:
                    last_error = "invalid_json"
                    last_retryable = True
                    if attempt < self.max_attempts:
                        continue
                    break
                if not isinstance(payload, dict):
                    last_error = "schema_mismatch"
                    last_retryable = False
                    break
                missing_fields = [field for field in expected_fields if field not in payload]
                if missing_fields:
                    last_error = "schema_mismatch"
                    last_retryable = False
                    break
                return HttpToolResult(
                    success=True,
                    status_code=response.status_code,
                    output=payload,
                    attempts=attempt,
                    latency_ms=(time.perf_counter() - started) * 1000.0,
                    recovered=attempt > 1,
                    request_ids=tuple(request_ids),
                )

        return HttpToolResult(
            success=False,
            status_code=last_status,
            attempts=len(request_ids),
            latency_ms=(time.perf_counter() - started) * 1000.0,
            error_code=last_error,
            retryable=last_retryable,
            recovered=False,
            request_ids=tuple(request_ids),
        )
