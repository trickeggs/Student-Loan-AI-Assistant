"""Recompute the same-task comparison. Only --live starts new local Demo jobs."""
from __future__ import annotations

import argparse
from collections import Counter
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import time
from uuid import uuid4

HERE = Path(__file__).resolve().parent
MODES = ("workflow", "react", "plan_execute")
TOOLS = {"application_status", "loan_status", "policy_search", "required_documents",
         "checklist_validation"}
BASE = "Qwen3-4B-Instruct-2507"


def extract(result, mode, request):
    """Allowlist only experiment facts. Do not retain requests, IDs, prompts or answers."""
    if result["query"] != request["query"] or result.get("domain") != "studentaid":
        raise ValueError("Unexpected question or domain")
    if result["path"] != mode or result["status"] != "completed":
        raise ValueError(f"{mode}: incomplete or unexpected execution path")
    finish = result["completion"]
    facts = result["facts"]
    calls = []
    for call in result["model_calls"]:
        if (call["actual_model"] != BASE or call["requested_model"] != "base"
                or call["active_adapter"] is not None or call.get("fallback")):
            raise ValueError("The comparison requires the same base model without fallback")
        calls.append({key: call[key] for key in ("purpose", "input_tokens", "output_tokens")})
    tools = [{key: t[key] for key in ("name", "success", "attempts")} for t in result["tools"]]
    return {
        "mode": mode, "model": BASE,
        "contract_pass": finish["contract_pass"], "task_completed": finish["task_completed"],
        "application": {k: facts["application_status"][k]
                        for k in ("application_id", "status_code", "missing_document_ids")},
        "loan": {k: facts["loan_status"][k] for k in ("account_last4", "payment_status_code")},
        "required": facts["required_documents"]["document_ids"],
        "checklist_valid": facts["checklist_validation"]["is_valid"],
        "calls": calls, "tools": tools,
        "selected_ids": result["retrieval"][-1]["attempts"][-1]["selected_ids"],
    }


def summarize(runs):
    seed = json.loads((HERE.parents[1] / "data/case_resolution/seed_v1.json").read_bytes())
    application = next(x for x in seed["applications"] if x["application_id"] == "TPD-1001")
    loan = next(x for x in seed["loans"] if x["account_last4"] == "4242")
    if Counter(r["mode"] for r in runs) != Counter(MODES):
        raise ValueError("Expected exactly one run of each strategy")
    totals, evidence = [], []
    for row in runs:
        mode, calls, tools = row["mode"], row["calls"], row["tools"]
        ids = set(row["selected_ids"])
        if (row["model"] != BASE or not row["contract_pass"] or not row["task_completed"]
                or not row["checklist_valid"] or not ids or len(ids) != len(row["selected_ids"])
                or any(not x.startswith("doc2dial_studentaid_") for x in ids)
                or {t["name"] for t in tools} != TOOLS or not all(t["success"] for t in tools)):
            raise ValueError(f"{mode}: incomplete task, evidence or tools")
        if (row["application"] != {k: application[k] for k in ("application_id", "status_code", "missing_document_ids")}
                or row["loan"] != {k: loan[k] for k in ("account_last4", "payment_status_code")}
                or sorted(row["required"]) != sorted(application["missing_document_ids"])):
            raise ValueError(f"{mode}: facts differ from the simulated account")
        if any(type(n) is not int or n < 0 for c in calls for n in (c["input_tokens"], c["output_tokens"])):
            raise ValueError(f"{mode}: invalid token counts")
        if not calls or any(type(t["attempts"]) is not int or t["attempts"] < 1 for t in tools):
            raise ValueError(f"{mode}: missing calls or attempts")
        evidence.append(ids)
        totals.append((mode, len(calls), sum(c["purpose"] == "agent_step" for c in calls),
                       len(tools), sum(t["attempts"] - 1 for t in tools),
                       sum(c["input_tokens"] for c in calls), sum(c["output_tokens"] for c in calls)))
    print("mode          calls  decisions  tools  retries  input_tokens  output_tokens")
    for name, count, decisions, n, retries, tokens_in, tokens_out in totals:
        print(f"{name:<13} {count:>5}  {decisions:>9}  {n:>5}  {retries:>7}  {tokens_in:>12}  {tokens_out:>13}")
    print("Same account, application and checklist verified against seed_v1.json")
    print(f"Evidence chunks: shared={len(set.intersection(*evidence))}, union={len(set.union(*evidence))}")


def api(path, body=None, *, port=8000):
    connection = HTTPConnection("127.0.0.1", port, timeout=30)
    try:
        headers = {"X-User-ID": "user-001", "X-Session-ID": "session-001", "Content-Type": "application/json"}
        connection.request("GET" if body is None else "POST", "/api/demo/" + path,
                           None if body is None else json.dumps(body), headers)
        response = connection.getresponse()
        if response.status not in (200, 202):
            raise ValueError(f"Local comparison endpoint returned HTTP {response.status}")
        return json.loads(response.read())
    finally:
        connection.close()


def live(request, *, port=8000):
    if not 1 <= port <= 65535:
        raise ValueError("Invalid local Demo port")
    health = api("health", port=port)
    if health.get("simulated") is not True or health.get("status") != "ok" or health.get("retrieval_missing"):
        raise ValueError("Start the local simulator with all retrieval assets first")
    body = dict(request, client_request_id=uuid4().hex,
                agent={"enabled": True, "allow_ticket_draft": False, "execution_mode": "auto"})
    jobs = api("compare", {"axis": "execution", "request": body}, port=port)["runs"]
    if Counter(x["label"] for x in jobs) != Counter(MODES):
        raise ValueError("Unexpected comparison group")
    deadline = time.monotonic() + 1800
    for job in jobs:
        if not re.fullmatch("demo-[a-f0-9]{32}", job["run_id"]):
            raise ValueError("Unexpected job ID")
        while time.monotonic() < deadline:
            result = api("runs/" + job["run_id"], port=port)
            if result["status"] not in ("queued", "running"):
                yield extract(result, job["label"], request)
                break
            time.sleep(2)
        else:
            raise TimeoutError("Still waiting for local jobs. Inspect Demo history before retrying.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Submit three read-only comparisons to the local Demo")
    parser.add_argument("--port", type=int, default=8000, help="Port of the local student loan Demo")
    args = parser.parse_args()
    try:
        data = json.loads((HERE / "comparison.json").read_bytes())
        print("New local comparison" if args.live else "Offline scoring of saved calls")
        summarize(list(live(data["request"], port=args.port)) if args.live else data["runs"])
    except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
        raise SystemExit(f"Error: {exc}") from exc
