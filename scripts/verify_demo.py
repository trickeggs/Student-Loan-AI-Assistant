"""Run the loan cases with a real local model and an isolated, disposable database."""
from __future__ import annotations

import argparse
from contextlib import closing
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.web.demo_server import application, configure, preflight

HEADERS = {"X-User-ID": "user-001", "X-Session-ID": "session-001"}
API = "/api/demo/"


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def run_cases(client, directory: Path, *, timeout=900):
    db = directory / "business.sqlite3"
    calls = []

    def counts():
        with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
            return tuple(conn.execute("SELECT count(*) FROM " + table).fetchone()[0]
                         for table in ("confirmations", "support_tickets"))

    def turn(query, parent=None):
        body = {"query": query, "client_request_id": uuid4().hex}
        if parent:
            body["reply_to"] = parent["run_id"]
        task = client.post(API + "loans", json=body).raise_for_status().json()
        deadline = time.monotonic() + timeout * 2 + 320
        while True:
            result = client.get(API + "runs/" + task["run_id"]).raise_for_status().json()
            if result["status"] not in ("queued", "running"):
                break
            if time.monotonic() > deadline:
                raise TimeoutError(query)
            time.sleep(.25)
        print(query, "->", result["status"], result.get("answer", ""), flush=True)
        require(result["status"] not in ("failed", "safe_stop", "write_unknown"), "Unexpected terminal state")
        for call in result["model_calls"]:
            require(call["actual_model"] == "Qwen3-4B-Instruct-2507" and not call["fallback"]
                    and not call["active_adapter"], "Unexpected model or fallback")
            calls.append(call)
        return result

    def action(draft, verb, body=None):
        return client.post(API + "runs/" + draft["run_id"] + "/" + verb, json=body or {})

    def verify_application(record, number, size):
        app = record["facts"]["application_status"]
        require([t["name"] for t in record["tools"]] == ["application_status"]
                and app["application_id"] == number and len(app["missing_document_ids"]) == size,
                "Wrong application receipt")

    require(counts() == (0, 0), "Verification requires a fresh simulator")
    intro = turn("I'm having trouble with my student loan payments.")
    require(intro["intent"]["missing"] == ["payment_kind"] and not intro["tools"], "Clarify payment first")
    answer = turn("I can't afford the monthly amount anymore.", intro)
    require(answer["generator"] == "qwen" and answer["citations"]
            and [t["name"] for t in answer["tools"]] == ["policy_search"]
            and answer["retrieval"][0]["attempts"][0]["rerank_applied"], "Missing cited neural retrieval")
    follow = turn("Would I qualify for that?", answer)
    require(follow["intent"].get("personal_eligibility")
            and follow["intent"].get("source_run") == answer["run_id"]
            and "can't determine" in follow["answer"].lower(), "Eligibility boundary was not preserved")

    inquiry = turn("I applied for student aid weeks ago and still haven't heard back.")
    require(inquiry["intent"]["missing"] == ["application_id"] and not inquiry["tools"], "Missing ID check")
    first = turn("TPD-1001", inquiry)
    verify_application(first, "TPD-1001", 2)
    second = turn("Sorry, I meant TPD-1004.", first)
    verify_application(second, "TPD-1004", 1)
    require(second["facts"]["application_status"]["missing_document_ids"] == ["income-proof"],
            "Correction did not replace old requirements")

    payment = turn("The money left my bank days ago but the payment isn't showing on my student loan.")
    require(payment["intent"]["missing"] == ["account_last4"] and not payment["tools"], "Missing account check")
    read = turn("4242", payment)
    require(read["facts"]["loan_status"]["payment_status_code"] == "payment_issue"
            and read["offer_investigation"], "Missing payment issue")
    explanation = turn("Does that mean my payment failed?", read)
    require(not explanation["tools"] and explanation["context_source"]["run_id"] == read["run_id"]
            and explanation["offer_investigation"], "Explanation must reuse the payment receipt")
    draft = turn("Yes, please.", explanation)
    require(draft["status"] == "waiting_confirmation" and counts() == (0, 0), "Premature write")
    paused = action(draft, "pause").raise_for_status().json()
    require(paused["confirmation"]["paused"], "Draft is still active")
    command = {"confirmation_request_id": uuid4().hex, "payload_sha256": draft["confirmation"]["payload_sha256"]}
    require(action(draft, "confirm", command).status_code == 409, "Paused draft accepted a write")
    other = turn("While we're here, can you check my application TPD-1006?", paused)
    verify_application(other, "TPD-1006", 3)
    action(draft, "resume").raise_for_status()
    cancelled = action(draft, "cancel").raise_for_status().json()
    require(cancelled["status"] == "cancelled" and counts() == (0, 0), "Cancellation created a ticket")
    history = client.get(API + "loans/" + payment["run_id"]).raise_for_status().json()["turns"]
    require(len(history) == 5 and history[-2]["status"] == "cancelled"
            and history[-1]["run_id"] == other["run_id"], "Could not restore the thread")
    print("PASS   Three conversations, 11 turns, no writes before or after cancellation", flush=True)

    # A new conversation requires its own verified receipt, draft and confirmation.
    check = turn("Check my student loan payment for account ending 4242.")
    fresh = turn("Yes, please.", check)
    require(fresh["status"] == "waiting_confirmation" and counts() == (0, 0), "Invalid second draft")
    payload = {"confirmation_request_id": uuid4().hex, "payload_sha256": fresh["confirmation"]["payload_sha256"]}
    result = action(fresh, "confirm", payload).raise_for_status().json()
    again = action(fresh, "confirm", payload).raise_for_status().json()
    receipt = result["confirmation"]["receipt"]
    require(result["status"] == "completed" and receipt["output"]["ticket_id"] and again["replay"]
            and again["confirmation"]["receipt"] == receipt and counts() == (1, 1), "Non-idempotent receipt")
    require(any(c["purpose"] == "policy_answer" for c in calls)
            and any(c.get("output_schema") == "two_labels" for c in calls), "Missing real model steps")
    print("PASS   Separate confirmation replayed with one simulated ticket")
    print("Model calls", len(calls), "devices", sorted({c["device"] for c in calls}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=ROOT / "models")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    configure(args.models, args.device)
    preflight()
    with TemporaryDirectory(prefix="loan-check-") as folder:
        with application(Path(folder), args.timeout) as web:
            with TestClient(web, headers=HEADERS) as client:
                run_cases(client, Path(folder), timeout=args.timeout)


if __name__ == "__main__":
    main()
