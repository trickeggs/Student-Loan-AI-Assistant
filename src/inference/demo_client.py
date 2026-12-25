"""Single local Qwen process, serialized requests and per-call metrics."""
from __future__ import annotations

import atexit
from contextvars import ContextVar
import json
import os
from pathlib import Path
from queue import Empty, Queue
import subprocess
import sys
import threading
from time import perf_counter
from typing import Callable

from src.case_resolution.raw_model import RawModelResponse
from src.inference.demo_worker import BASE, ROOT, model_files_present

VERSIONS = ("base",)
OBSERVER: ContextVar[Callable | None] = ContextVar("model_observer", default=None)


class ModelError(RuntimeError):
    pass


class ModelProcess:
    model_id = BASE.name

    def __init__(self, runtime: Path, *, timeout: int = 900):
        if timeout <= 0:
            raise ValueError("Timeout must be positive")
        self.timeout = timeout
        self.python = Path(sys.executable)
        self.runtime = runtime
        self._lock = threading.RLock()
        self._process = None
        self._validated = {}
        self.last_error = ""
        atexit.register(self.close)

    def available(self):
        running = self._process is not None and self._process.poll() is None
        items = [{"version": "base", "files_present": self.python.is_file() and model_files_present(),
                  "verified": bool(running and "base" in self._validated),
                  "last_generation": self._validated.get("base") if running else None}]
        return {"models": items, "worker_running": running, "last_error": self.last_error,
                "worker_pid": self._process.pid if running else None, "base_model": self.model_id}

    def _start(self):
        self.runtime.mkdir(parents=True, exist_ok=True)
        with (self.runtime / "inference.log").open("ab") as log:
            proc = subprocess.Popen(
                [str(self.python), "-I", "-u", str(Path(__file__).with_name("demo_worker.py"))],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, cwd=ROOT,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env={**os.environ, "HF_HUB_OFFLINE": "1", "TOKENIZERS_PARALLELISM": "false"})
        self._process = proc
        self._validated = {}
        self._responses = queue = Queue()

        def drain():
            try:
                for data in proc.stdout:
                    queue.put(data)
            finally:
                queue.put(None)

        threading.Thread(target=drain, daemon=True, name="demo-model-reader").start()

    def close(self):
        with self._lock:
            proc = self._process
            if proc is not None and proc.poll() is None:
                proc.stdin.close()
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    proc.wait(timeout=5)
            self._process = None

    def classify_labels(self, system, user, topics, actions):
        """Closed output vocabulary only. No decision values arrive from the browser."""
        return self.complete(system, user, "base", 16, "task_extraction",
                             label_groups=[sorted(topics), sorted(actions)])

    def complete(self, system, user, version="base", limit=384, purpose="answer", *, label_groups=None):
        if version not in VERSIONS:
            raise ValueError("invalid version")
        payload = dict(system=system, user=user, version=version, limit=limit)
        if label_groups:
            payload["label_groups"] = label_groups
        t = perf_counter()
        with self._lock:
            try:
                if self._process is None or self._process.poll() is not None:
                    self._start()
                self._process.stdin.write((json.dumps(payload) + "\n").encode())
                self._process.stdin.flush()
                line = self._responses.get(timeout=self.timeout)
                if not line:
                    raise ModelError("Worker stopped. See inference.log.")
                response = json.loads(line)
                if "error" in response:
                    raise ModelError(response["error"])
                if (response["active_adapter"] or "base") != version:
                    raise ModelError("model response version mismatch")
            except (OSError, Empty, ValueError, ModelError) as exc:
                self.last_error = str(exc) or "model timeout"
                self.close()
                raise ModelError(self.last_error) from exc
            self.last_error = ""
            self._validated[version] = response["generation"]
            response.update(purpose=purpose, wall_ms=round((perf_counter() - t) * 1000, 2))
        observe = OBSERVER.get()
        if observe:
            observe({k: v for k, v in response.items() if k != "text"})
        return response

    def generate(self, system_prompt, user_prompt):
        result = self.complete(system_prompt, user_prompt, limit=512, purpose="agent_step")
        return RawModelResponse(result["text"], result["input_tokens"], result["output_tokens"],
                                result["latency_ms"], self.model_id)
