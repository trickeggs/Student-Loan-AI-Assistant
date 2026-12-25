"""Persistent polling, one inference queue and write recovery for the local demo."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
from threading import RLock
import time
import traceback
from uuid import uuid4

from src.case_resolution.demo_runtime import DemoRuntime
from src.case_resolution.runtime_store import SQLiteRuntimeStore
from src.runtime.demo_contracts import ACTOR, Request, Retrieval, StudentLoanRequest
from src.runtime.demo_graph import RunGraph, metrics
from src.runtime.demo_loan import progress_view
from src.runtime.loan_memory import MAX_TURNS, Memory
from src.inference.demo_client import ModelError


class Conflict(ValueError):
    pass


def now():
    return int(time.time() * 1000)


class Jobs:
    def __init__(self, root: Path, core, faults=None):
        self.root = root
        self.core = core
        self.faults = faults
        self.lock = RLock()
        self.cases = SQLiteRuntimeStore(root / "demo_cases.sqlite3")
        self.cases.initialize()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="demo")
        with self.db() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, client_id TEXT UNIQUE, request TEXT NOT NULL,
                status TEXT NOT NULL, stage TEXT, created INTEGER, updated INTEGER, result TEXT
            )""")
            # The first run is the conversation ID. Each later turn names its exact parent.
            conn.execute("""CREATE TABLE IF NOT EXISTS loan_turns (
                run_id TEXT PRIMARY KEY REFERENCES jobs(id), conversation_id TEXT NOT NULL,
                position INTEGER NOT NULL, user_id TEXT NOT NULL, session_id TEXT NOT NULL,
                UNIQUE(conversation_id, position)
            )""")
            # Never rerun a previous question silently. Read-only tasks can be resubmitted.
            conn.execute("""UPDATE jobs SET status='failed',stage='interrupted',
                result=? WHERE status IN ('running','queued')""",
                (json.dumps({"answer": "Run interrupted. Please submit a new request.", "error": "interrupted"}),))
        self.reconcile()

    @contextmanager
    def db(self):
        with closing(sqlite3.connect(self.root / "demo_jobs.sqlite3", timeout=9)) as conn, conn:
            conn.row_factory = sqlite3.Row
            yield conn

    def loan_history(self, limit=20):
        with self.db() as conn:
            return [dict(r) for r in conn.execute("""SELECT j.id AS run_id, j.status, j.created,
                t.position AS turn_count, t.conversation_id,
                json_extract(first.request,'$.query') AS query,
                json_extract(j.result,'$.confirmation.expires_at_ms') AS expires_at_ms
                FROM jobs j JOIN loan_turns t ON j.id=t.run_id
                JOIN jobs first ON first.id=t.conversation_id
                WHERE json_extract(j.request,'$.surface')='student_loans'
                AND t.user_id=? AND t.session_id=? AND NOT EXISTS (
                  SELECT 1 FROM loan_turns later WHERE later.conversation_id=t.conversation_id
                  AND later.position>t.position)
                ORDER BY j.created DESC, j.rowid DESC LIMIT ?""",
                (ACTOR["user_id"], ACTOR["session_id"], limit))]

    @staticmethod
    def _record(row):
        if not row:
            raise KeyError("Run not found")
        data = json.loads(row["result"] or "{}")
        return dict(data, run_id=row["id"], status=row["status"], stage=row["stage"],
                    request=json.loads(row["request"]), created=row["created"], updated=row["updated"])

    def read(self, rid):
        with self.db() as conn:
            return self._record(conn.execute("SELECT * FROM jobs WHERE id=?", (rid,)).fetchone())

    def loan_thread(self, rid):
        """A link to any turn restores the current conversation, without re-executing it."""
        with self.db() as conn:
            rows = conn.execute("""SELECT j.* FROM loan_turns anchor
                JOIN loan_turns t ON t.conversation_id=anchor.conversation_id
                JOIN jobs j ON j.id=t.run_id WHERE anchor.run_id=?
                AND t.user_id=? AND t.session_id=? ORDER BY t.position""",
                (rid, ACTOR["user_id"], ACTOR["session_id"])).fetchall()
            if rows:
                return dict(conversation_id=rows[0]["id"], turns=[self._record(row) for row in rows])
            raise KeyError("Conversation not found")

    def loan_context(self, rid):
        """Read only this actor's bounded prefix. The just-enqueued child is excluded."""
        with self.db() as conn:
            rows = conn.execute("""SELECT j.id,j.status,j.created,t.position,
                json_extract(j.result,'$.intent') AS intent,
                json_extract(j.result,'$.path') AS path,
                json_extract(j.result,'$.answer') AS answer,
                json_extract(j.result,'$.facts') AS facts,
                json_extract(j.result,'$.completion') AS completion,
                json_extract(j.result,'$.context_source') AS context_source,
                json_extract(j.result,'$.offer_investigation') AS offer,
                json_array_length(j.result,'$.citations') AS cited,
                json_type(j.result,'$.confirmation')='object' AS draft,
                CASE WHEN json_extract(j.result,'$.intent.focus') IN ('payment','application')
                    THEN json_extract(j.result,'$.tools') END AS tools
                FROM loan_turns a JOIN loan_turns t ON a.conversation_id=t.conversation_id
                JOIN jobs j ON j.id=t.run_id
                WHERE a.run_id=? AND a.user_id=? AND a.session_id=?
                  AND t.user_id=a.user_id AND t.session_id=a.session_id AND t.position<=a.position
                  AND json_extract(j.request,'$.surface')='student_loans'
                ORDER BY t.position DESC LIMIT ?""",
                (rid, ACTOR["user_id"], ACTOR["session_id"], MAX_TURNS)).fetchall()
            pending = self._pending(conn, rid)
        if not rows or rows[0]["id"] != rid:
            raise Conflict("Missing conversation parent")
        def restore(r):
            return dict(run_id=r["id"], position=r["position"], status=r["status"], created=r["created"],
                        answer=r["answer"] or "", path=r["path"], offer_investigation=bool(r["offer"]),
                        confirmation=bool(r["draft"]), citations=bool(r["cited"]),
                        tools=json.loads(r["tools"] or "[]"),
                        **{k: json.loads(r[k] or "{}") for k in ("intent","facts","completion","context_source")})
        memory = Memory.from_turns(restore(r) for r in reversed(rows))
        memory.paused_draft = bool(pending and pending["paused"])
        return memory

    @staticmethod
    def _pending(conn, anchor):
        """One outstanding draft per conversation, independent of which turn is visible."""
        return conn.execute("""SELECT j.id, j.status,
            json_extract(j.result,'$.confirmation.paused') AS paused
            FROM loan_turns a JOIN loan_turns t ON a.conversation_id=t.conversation_id
            JOIN jobs j ON j.id=t.run_id WHERE a.run_id=? AND a.user_id=? AND a.session_id=?
            AND a.user_id=t.user_id AND a.session_id=t.session_id
            AND (j.status='write_unknown' OR (j.status='waiting_confirmation'
                AND COALESCE(json_extract(j.result,'$.confirmation.expires_at_ms'),?)>=?))
            ORDER BY t.position DESC LIMIT 1""",
            (anchor, ACTOR["user_id"], ACTOR["session_id"], now()+1, now())).fetchone()

    @staticmethod
    def _append_turn(conn, rid, parent):
        """Called in the same transaction as queue admission, after retry deduplication."""
        thread, position = rid, 1
        if parent:
            row = conn.execute("""SELECT t.conversation_id, t.position, j.status,
                json_extract(j.result,'$.confirmation.expires_at_ms') AS expires
                FROM loan_turns t JOIN jobs j ON j.id=t.run_id WHERE t.run_id=?
                AND t.user_id=? AND t.session_id=? AND NOT EXISTS (
                  SELECT 1 FROM loan_turns next WHERE next.conversation_id=t.conversation_id
                  AND next.position>t.position)""",
                (parent, ACTOR["user_id"], ACTOR["session_id"])).fetchone()
            if not row or row["status"] in ("queued", "running", "write_unknown"):
                raise Conflict("Read the current conversation before replying.")
            pending = Jobs._pending(conn, parent)
            if pending and (pending["status"] == "write_unknown" or not pending["paused"]):
                raise Conflict("Pause, confirm or cancel the pending draft before replying.")
            thread, position = row["conversation_id"], row["position"] + 1
        conn.execute("INSERT INTO loan_turns VALUES(?,?,?,?,?)",
                     (rid, thread, position, ACTOR["user_id"], ACTOR["session_id"]))

    def submit(self, request: Request):
        return self.submit_group([request])[0]

    def submit_group(self, requests: list[Request]):
        """Accept all comparison arms together, or leave the queue unchanged."""
        results, new = [], []
        with self.lock, self.db() as conn:
            size = conn.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
            for request in requests:
                payload = request.model_dump_json()
                prev = conn.execute("SELECT * FROM jobs WHERE client_id=?", (request.client_request_id,)).fetchone()
                if prev:
                    if prev["request"] != payload:
                        raise Conflict("This request ID was already used for different settings.")
                    results.append(dict(run_id=prev["id"], status=prev["status"], replay=True))
                    continue
                if size + len(new) >= 16:
                    raise Conflict("The local demo queue is full.")
                rid = "demo-" + uuid4().hex
                conn.execute("INSERT INTO jobs VALUES(?,?,?,'queued','queued',?,?,NULL)",
                             (rid, request.client_request_id, payload, now(), now()))
                if isinstance(request, StudentLoanRequest):
                    self._append_turn(conn, rid, request.reply_to)
                results.append(dict(run_id=rid, status="queued", replay=False))
                new.append((rid,request))
            conn.commit()
            for rid, request in new:
                self.pool.submit(self.execute, rid, request)
        return results

    def save(self, rid, result):
        record = {k: v for k, v in result.items() if k not in ("request", "created", "updated", "stage")}
        with self.db() as conn:
            conn.execute("UPDATE jobs SET status=?,stage=?,updated=?,result=? WHERE id=?",
                         (result["status"], "finalize", now(), json.dumps(record), rid))

    def execute(self, rid, request):
        graph = None

        def progress(name):
            # A progress callback runs before a new node. Only the preceding
            # nodes have measured durations at this point.
            view = progress_view(graph.events, graph.retrieval) if graph and graph.loan_page else None
            with self.db() as conn:
                conn.execute("UPDATE jobs SET status='running',stage=?,updated=?,result=? WHERE id=?",
                             (name, now(), json.dumps({"progress": view}) if view else None, rid))
        try:
            graph = RunGraph(self.core, self.cases, rid, request, progress, self.faults,
                             context_loader=self.loan_context)
            result = graph.run()
            self.save(rid, result)
        except Exception as exc:
            traceback.print_exc()
            self.save(rid, dict(status="failed", error=type(exc).__name__, generator="error",
                           answer="The local model failed. No template was substituted." if isinstance(exc, ModelError)
                                  else "Execution failed. Inspect the local log with this run ID.",
                           trace=graph.events if graph else [], tools=graph.tools if graph else [],
                           retrieval=graph.retrieval if graph else [], model_calls=graph.calls if graph else []))
            print(f"Failed run {rid}", flush=True)

    def reconcile(self):
        """Mirror already committed decisions even after a crash between two stores."""
        with self.db() as conn:
            ids = [r[0] for r in conn.execute("SELECT id FROM jobs WHERE status IN ('waiting_confirmation','write_unknown')")]
        for rid in ids:
            record = self.read(rid)
            case = self.cases.get(record["case_run_id"])
            if case and case.status in ("completed", "cancelled", "write_unknown") and case.status != record["status"]:
                self._reflect(record, case)
            elif case and case.status in ("confirming", "write_in_progress"):
                record["status"] = "write_unknown"
                record["confirmation"]["confirmation_request_id"] = case.confirmation_request_id
                record["confirmation"]["write_executed"] = None
                record["answer"] = "Write interrupted. Check the receipt or retry the same confirmation."
                self.save(rid, record)

    def _reflect(self, record, case, *, elapsed_ms=None, request_ids=None):
        status = case.status
        record["status"] = status
        record["completion"] = case.completion
        confirm = record["confirmation"]
        confirm.update(write_executed=True if status == "completed" else None if status == "write_unknown" else False,
                       confirmation_request_id=case.confirmation_request_id)
        if status == "completed":
            receipt = next((r for r in reversed(case.state["receipts"])
                            if r["tool_name"] == "support_ticket" and r["status"] == "success"), None)
            if not receipt:
                raise Conflict("Missing confirmed ticket receipt")
            confirm["receipt"] = receipt
            record["answer"] = case.response["answer"]
        elif status == "cancelled":
            record["answer"] = "Draft cancelled. No ticket was submitted."
        else:
            record["answer"] = case.response["message"]
        record["generator"] = "confirmation_receipt"
        record["trace"].append(dict(node="confirmation_result", graph="case_runtime",
            sequence=len(record["trace"]) + 1, status=status, elapsed_ms=elapsed_ms,
            request_ids=request_ids or [],
            input={"case_run_id":case.case_run_id,"payload_sha256":confirm["payload_sha256"]},
            output={"write_executed": confirm["write_executed"]}))
        self.save(record["run_id"], record)

    def _ensure_idle(self, rid):
        with self.db() as conn:
            busy = conn.execute("""SELECT 1 FROM loan_turns a
                JOIN loan_turns t ON t.conversation_id=a.conversation_id JOIN jobs j ON j.id=t.run_id
                WHERE a.run_id=? AND j.status IN ('queued','running') LIMIT 1""", (rid,)).fetchone()
            if busy:
                raise Conflict("Please wait for the current reply.")

    def park(self, rid, paused):
        """Suspend only the decision UI. No case write, renewed consent, or time extension."""
        with self.lock:
            start = time.perf_counter()
            data = self.read(rid)
            with self.db() as conn:
                pending = self._pending(conn, rid)
            case = self.cases.get(data["case_run_id"]) if data.get("confirmation") else None
            if (not pending or pending["id"] != rid or not case or case.status != "waiting_confirmation"
                    or any(case.request.get(k) != v for k, v in ACTOR.items())
                    or data["confirmation"].get("payload_sha256") != case.pending_payload_sha256
                    or now() >= (data["confirmation"].get("expires_at_ms") or 0)):
                raise Conflict("No active loan draft")
            self._ensure_idle(rid)
            if bool(pending["paused"]) == paused:
                return dict(data, replay=True)
            data["confirmation"]["paused"] = paused
            elapsed = round((time.perf_counter() - start) * 1000, 3)
            data["trace"].append(dict(node="draft_pause" if paused else "draft_resume",
                graph="case_runtime", sequence=len(data["trace"])+1, elapsed_ms=elapsed,
                output=dict(write_executed=False)))
            data["metrics"]["elapsed_ms"] = round(data["metrics"]["elapsed_ms"]+elapsed, 2)
            self.save(rid, data)
            return data

    def decide(self, rid, command=None):
        with self.lock:
            started = time.perf_counter()
            request_ids = []
            data = self.read(rid)
            case = self.cases.get(data["case_run_id"]) if data.get("confirmation") else None
            if not case or any(case.request.get(k) != v for k, v in ACTOR.items()):
                raise Conflict("No matching ticket draft")
            if case.status == "waiting_confirmation":
                self._ensure_idle(rid)
                if command and data["confirmation"].get("paused"):
                    raise Conflict("Return to the original draft before confirming it.")
            if command is None:
                if case.status == "cancelled":
                    if data["status"] != "cancelled":
                        self._reflect(data, case)
                    return dict(self.read(rid), replay=True)
                if case.status != "waiting_confirmation":
                    raise Conflict("A started or completed write cannot be cancelled.")
                check = dict(case.completion, outcome="cancelled", confirmation_failure="cancelled")
                updated = self.cases.update(case.case_run_id, status="cancelled", state=case.state,
                            completion=check, response=dict(case.response, outcome="cancelled"),
                            metrics=case.metrics, now_ms=now())
                self.cases.append_events(case.case_run_id, case.trace_id, [{"stage":"cancelled"}], now_ms=now())
            else:
                if command.payload_sha256 != case.pending_payload_sha256:
                    raise Conflict("confirmation_payload_mismatch")
                if case.confirmation_request_id and command.confirmation_request_id != case.confirmation_request_id:
                    raise Conflict("confirmation_request_id_mismatch")
                if case.status == "completed" and data["status"] == "completed":
                    return dict(data, replay=True)
                if case.status == "cancelled":
                    raise Conflict("Draft was cancelled")
                def capture(tool, traces):
                    data["tools"].append(tool)
                    request_ids.extend(tool["request_ids"])
                runtime = DemoRuntime(self.core, self.cases, Retrieval.model_validate(data["request"]["rag"]),
                                      capture, self.faults)
                try:
                    runtime.resume_confirmation(case_run_id=case.case_run_id, **ACTOR, **command.model_dump(),
                        write_fault_modes=(self.faults or {}).get("support_ticket", ()))
                except Exception:
                    current = self.cases.get(case.case_run_id)
                    if current and current.status in ("confirming", "write_in_progress"):
                        data["status"] = "write_unknown"
                        data["answer"] = "Write status unknown. Retry only the original confirmation."
                        data["confirmation"].update(write_executed=None, confirmation_request_id=command.confirmation_request_id)
                        self.save(rid, data)
                    raise
                updated = self.cases.get(case.case_run_id)
            # Measure only server handling of this decision. The student's time
            # reading the draft and the nested HTTP timings must never be added.
            elapsed = round((time.perf_counter() - started) * 1000, 3)
            data["metrics"] = metrics(data["model_calls"], data["tools"], data["retrieval"],
                                      data["metrics"]["elapsed_ms"] + elapsed)
            self._reflect(data, updated, elapsed_ms=elapsed, request_ids=request_ids)
            return self.read(rid)
