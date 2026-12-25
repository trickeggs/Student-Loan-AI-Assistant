"""Start the student loan UI and its private local simulator in one process."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import socket
import sqlite3
from threading import Thread
import time

from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
import uvicorn

from src.case_resolution.contracts import TaskContract, load_task_contract
from src.case_resolution.raw_model import RawTextModel
from src.runtime.demo_contracts import ROOT

HOST = "127.0.0.1"
STATIC = ROOT / "web/static"
CONTRACT = ROOT / "configs/task_contract.json"


@dataclass(frozen=True)
class LoanRuntime:
    base_url: str
    model: RawTextModel
    base_contract: TaskContract
    confirmation_ttl_seconds: int = 300


def preflight() -> None:
    """Check files only. Model verification requires an actual generation."""
    from src.inference.demo_worker import model_files_present
    from src.rag.demo_index import BGE, MINILM, corpus, installed

    problems = []
    if not model_files_present():
        problems.append("Qwen model missing. Run python scripts/restore_demo_models.py")
    if not all(installed(model) for model in (BGE, MINILM)):
        problems.append("BGE or MiniLM missing. Run python scripts/restore_demo_models.py --retrieval-only")
    source = corpus("studentaid", "section_small")
    expected = json.loads((ROOT / "data/manifest.json").read_bytes())["knowledge"]["views"]["section_small"]
    if not source.is_file() or hashlib.sha256(source.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected["sha256_lf"]:
        problems.append("Build the StudentAid corpus with scripts/build_knowledge.py, then run scripts/check_data.py --full")
    for path in (ROOT / "data/case_resolution/seed_v1.json", CONTRACT,
                 *(STATIC / n for n in ("loan.html", "loan.css", "loan.js", "loan-privacy.js", "loan-story.js"))):
        if not path.is_file():
            problems.append(f"Missing {path.relative_to(ROOT)}")
    if problems:
        raise SystemExit("\n".join(problems))
    load_task_contract(CONTRACT)


@contextmanager
def exclusive_state(directory: Path):
    """Keep a second process from marking another server's active jobs interrupted."""
    directory.mkdir(parents=True, exist_ok=True)
    lock = sqlite3.connect(directory / "server.sqlite3", timeout=0)
    try:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as error:
            raise RuntimeError("Cannot lock the local state. Use a separate --state directory.") from error
        yield
    finally:
        lock.close()


@contextmanager
def simulator(service):
    """Bind a fresh loopback port before any tool can address the business service."""
    with socket.socket() as sock:
        sock.bind((HOST, 0))
        port = sock.getsockname()[1]
        server = uvicorn.Server(uvicorn.Config(service, host=HOST, port=port,
            access_log=False, log_level="warning", timeout_keep_alive=2, proxy_headers=False))
        thread = Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            deadline = time.monotonic() + 25
            while not server.started:
                if not thread.is_alive() or time.monotonic() > deadline:
                    raise RuntimeError("The student loan simulator failed to start")
                time.sleep(.05)
            yield f"http://{HOST}:{port}"
        finally:
            server.should_exit = True
            thread.join(timeout=10)


def web_app(jobs):
    from src.web.demo_api import demo_router

    web = FastAPI(title="Student Loan AI Assistant", docs_url=None, redoc_url=None, openapi_url=None)
    web.add_middleware(TrustedHostMiddleware, allowed_hosts=[HOST, "localhost", "testserver"])
    web.include_router(demo_router(jobs))
    web.mount("/static", StaticFiles(directory=STATIC), name="static")

    @web.get("/")
    def home():
        return RedirectResponse("/demo")

    @web.get("/demo")
    def page():
        return FileResponse(STATIC / "loan.html", headers={"Cache-Control": "no-store"})

    return web


@contextmanager
def application(directory: Path, timeout: int):
    from src.case_resolution.demo_service import make_service
    from src.inference.demo_client import ModelProcess
    from src.web.demo_jobs import Jobs

    with exclusive_state(directory), simulator(make_service(directory / "business.sqlite3")) as url:
        model = ModelProcess(directory, timeout=timeout)
        try:
            core = LoanRuntime(url, model, load_task_contract(CONTRACT))
            jobs = Jobs(directory, core)
            try:
                yield web_app(jobs)
            finally:
                jobs.pool.shutdown(wait=True)
        finally:
            model.close()


def configure(models: Path, device: str):
    # Configure before importing the index or worker. Both resolve local files only.
    os.environ.update(LOAN_MODELS=str(models.resolve()), LOAN_DEVICE=device,
                      HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--state", type=Path, default=ROOT / "outputs/demo")
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--timeout", type=int, default=900, help="Maximum seconds per model call")
    parser.add_argument("--check", action="store_true", help="Check local files without running inference")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.timeout <= 0:
        parser.error("Expected port 1-65535 and a positive model timeout")
    configure(args.models, args.device)
    preflight()
    if args.check:
        print("Demo files present. No inference performed.")
        return
    with socket.socket() as sock:
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        try:
            sock.bind((HOST, args.port))
        except OSError as error:
            raise SystemExit(f"Cannot bind {HOST}:{args.port}. Select a free --port.") from error
        with application(args.state.resolve(), args.timeout) as app:
            print(f"Student Loan AI Assistant   http://{HOST}:{args.port}/demo", flush=True)
            config = uvicorn.Config(app, host=HOST, port=args.port, access_log=False, proxy_headers=False)
            uvicorn.Server(config).run(sockets=[sock])


if __name__ == "__main__":
    main()
