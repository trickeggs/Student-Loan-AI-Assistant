"""Loopback fault and confirmation integration tests for the Demo graph.

Only model decisions are stubbed. Business requests use real loopback HTTP and
a disposable SQLite database. Run scripts/verify_demo.py for real model checks.
"""
from contextlib import closing
import sqlite3
import time
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from src.web.demo_server import simulator, LoanRuntime, CONTRACT, web_app
from src.case_resolution.contracts import load_task_contract
from src.case_resolution.service import create_app
from src.rag.demo_graph import DemoRetriever
from src.inference.demo_client import ModelError
from src.web.demo_jobs import Jobs

HEADERS = {"X-User-ID":"user-001", "X-Session-ID":"session-001"}
PREFIX = "/api/demo/"


class IntentDouble:
    model_id = "intent-only-test-double"

    def complete(self, system, user, version, limit, purpose):
        if purpose != "task_extraction":
            raise ModelError("generation offline in this test")
        return {"text":'{"application":true,"loan":true,"policy":false,"checklist":false}'}


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    root = tmp_path_factory.mktemp("local_demo")
    app = create_app(db_path=root/"business.sqlite3", allow_fault_injection=True,
                     timeout_delay_seconds=.02, policy_retriever=DemoRetriever())
    with simulator(app) as url:
        yield root, LoanRuntime(url, IntentDouble(), load_task_contract(CONTRACT))


@pytest.fixture
def api(site, tmp_path):
    root, core = site
    jobs = Jobs(tmp_path, core, faults={})
    app = web_app(jobs)
    try:
        with TestClient(app, headers=HEADERS) as client:
            yield client, jobs, root
    finally:
        jobs.pool.shutdown(wait=True)


def run(client, query, **settings):
    payload = {"client_request_id":uuid4().hex, "query":query, **settings}
    res = client.post(PREFIX+"loans", json=payload)
    assert res.status_code == 202, res.text
    path = PREFIX+"runs/"+res.json()["run_id"]
    deadline = time.monotonic()+35
    while time.monotonic()<deadline:
        item = client.get(path).json()
        if item["status"] not in ("queued","running"):
            return path, item
        time.sleep(.075)
    pytest.fail(path+" did not terminate")


def ticket_count(root, case_id):
    with closing(sqlite3.connect(root/"business.sqlite3")) as conn:
        return conn.execute("select count(*) from support_tickets where case_id=?",(case_id,)).fetchone()[0]


def test_loan_surface_is_text_only_and_independent(api):
    client, _, _ = api
    item = {"client_request_id": uuid4().hex, "query": "Look up my application TPD-1001."}
    for key, value in (("intent", "loan"), ("domain", "dmv"), ("history", ["TPD-1001"]),
                       ("agent", {"allow_ticket_draft": True}), ("example", 3)):
        assert client.post(PREFIX+"loans", json={**item, key: value}).status_code == 422
    for number, count in (("1001", 2), ("1004", 1), ("1006", 3)):
        _, r = run(client, f"Is my student aid application TPD-{number} still pending?")
        assert r["status"] == "completed" and r["generator"] == "deterministic_receipt"
        assert r["request"]["surface"] == "student_loans"
        assert [t["name"] for t in r["tools"]] == ["application_status"]
        assert len(r["facts"]["application_status"]["missing_document_ids"]) == count
        assert "proof of income" in r["answer"] and ("proof of identity" in r["answer"]) == (count != 1)
    _, loan = run(client, "Check my student loan payment for account ending 4242.")
    assert [t["name"] for t in loan["tools"]] == ["loan_status"]
    assert not loan.get("confirmation") and "TPD" not in str(loan["facts"])
    _, denied = run(client, "Check application TPD-2002.")
    assert denied["status"] == "safe_stop" and "under_review" not in str(denied)
    history = client.get(PREFIX+"loans").json()["items"]
    assert len(history) == 5 and history[0]["run_id"] == denied["run_id"]


def loan_turn(client, text, previous=None):
    link = {"reply_to": previous["run_id"]} if previous else {}
    return run(client, text, **link)[1]


def test_loan_switch_return_explain_and_refresh(api):
    client = api[0]
    original = loan_turn(client, "Look up application TPD-1001.")
    correction = loan_turn(client, "Actually, I meant TPD-1004.", original)
    assert "only" in correction["answer"].lower() and "correct" in correction["answer"].lower()
    q = loan_turn(client, "Money left my bank but the loan payment is missing.", correction)
    assert q["intent"]["missing"] == ["account_last4"] and q["intent"]["transition"] == "switch"
    loan = loan_turn(client, "4242", q)
    assert "bank" in loan["answer"].lower() and loan["intent"]["reported_debit"]
    explain = loan_turn(client, "Did that payment fail?", loan)
    assert not explain["tools"] and explain["answer"] != loan["answer"]
    assert "fail" in explain["answer"] and explain["intent"]["action"] == "explain"
    assert explain["context_source"]["run_id"] == loan["run_id"]
    assert explain["metrics"]["tool_calls"] == 0
    back = loan_turn(client, "Which documents do I still need for my application?", explain)
    assert back["intent"]["transition"] == "resume"
    assert not back["tools"] and back["context_source"]["run_id"] == correction["run_id"]
    assert "income" in back["answer"] and "identity" not in back["answer"]
    assert "TPD-1004" in back["answer"] and "1001" not in str(back.get("facts"))
    yes = loan_turn(client, "Yes, please.", back)
    assert not yes.get("confirmation") and not yes["tools"]
    refreshed = loan_turn(client, "Could you check my application again?", yes)
    assert [t["arguments"] for t in refreshed["tools"]] == [{"application_id":"TPD-1004"}]


def test_loan_abandoned_or_denied_correction_does_not_revive_old_record(api):
    client = api[0]
    a = loan_turn(client, "Where is application TPD-1001?")
    b = loan_turn(client, "That was the wrong application number.", a)
    c = loan_turn(client, "Check my loan ending 4242.", b)
    d = loan_turn(client, "Back to my application. What documents are missing?", c)
    assert d["intent"]["missing"] == ["application_id"] and not d["tools"]
    denied = loan_turn(client, "TPD-2002", d)
    assert denied["status"] == "safe_stop"
    unrelated = loan_turn(client, "Check my loan ending 4242.", denied)
    follow = loan_turn(client, "What documents does my application need?", unrelated)
    assert not follow["tools"] and "TPD-1001" not in str(follow)
    assert follow["intent"]["missing"] == ["application_id"]


def test_payment_first_with_decline_then_return_to_each_record(api):
    client=api[0]
    receipt=loan_turn(client,"Check my payment on loan ending in 4242.")
    declined=loan_turn(client,"No thanks.",receipt)
    aid=loan_turn(client,"How is my application TPD-1006 coming along?",declined)
    back=loan_turn(client,"What about that transaction we discussed?",aid)
    assert back["context_source"]["run_id"]==receipt["run_id"] and not back["tools"]
    assert not back["offer_investigation"] and not back.get("confirmation")
    docs=loan_turn(client,"Which documents should I send in?",back)
    assert docs["context_source"]["run_id"]==aid["run_id"]
    assert not docs["tools"] and "tax" in docs["answer"]
    updated=loan_turn(client,"Could you check my payment again?",docs)
    assert [t["arguments"] for t in updated["tools"]]==[{"account_last4":"4242"}]
    assert not updated["offer_investigation"] and not updated.get("confirmation")


def test_loan_explaining_a_receipt_is_not_consent(api):
    client = api[0]
    paid = loan_turn(client, "Check my payment on loan 4242.")
    explain = loan_turn(client, "I don't want a ticket. What does that mean?", paid)
    assert not explain["tools"] and not explain.get("offer_investigation")
    assert "matched" in explain["answer"] and not explain.get("confirmation")
    again = loan_turn(client, "Yes", explain)
    assert not again.get("confirmation") and not again["tools"]
    new = loan_turn(client, "Can you tell me what documents my application needs?")
    assert new["intent"]["missing"] == ["application_id"] and not new["tools"]


@pytest.mark.parametrize("decision", ["confirm", "cancel"])
def test_parked_draft_allows_other_business_but_never_transfers_consent(api, decision):
    client, jobs, root = api
    read = loan_turn(client, "Check loan 4242.")
    draft = loan_turn(client, "Yes, please", read)
    path = PREFIX + "runs/" + draft["run_id"] + "/"
    cid = draft["confirmation"]["draft"]["case_id"]
    command = dict(payload_sha256=draft["confirmation"]["payload_sha256"], confirmation_request_id=uuid4().hex)
    parked = client.post(path + "pause", json={}).raise_for_status().json()
    assert parked["confirmation"]["paused"] and ticket_count(root, cid) == 0
    assert client.post(path + "confirm", json=command).status_code == 409
    app = loan_turn(client, "Check my application TPD-1004.", parked)
    assert app["facts"]["application_status"]["application_id"] == "TPD-1004"
    yes = loan_turn(client, "Yes", app)
    assert not yes["tools"] and not yes.get("confirmation")
    blocked = loan_turn(client, "Please start a new investigation for loan 4242.", yes)
    assert not blocked["tools"] and blocked["intent"]["scope_reason"] == "pending_draft"
    assert ticket_count(root, cid) == 0
    resumed = client.post(path + "resume", json={}).raise_for_status().json()
    assert not resumed["confirmation"]["paused"]
    assert resumed["confirmation"]["expires_at_ms"] == draft["confirmation"]["expires_at_ms"]
    assert client.post(PREFIX + "loans", json=dict(query="Yes", reply_to=blocked["run_id"],
                                                     client_request_id=uuid4().hex)).status_code == 409
    payload = command if decision == "confirm" else {}
    receipt = client.post(path + decision, json=payload).raise_for_status().json()
    assert client.post(path + decision, json=payload).json()["replay"]
    assert ticket_count(root, cid) == int(decision == "confirm")
    assert receipt["status"] == ("completed" if decision == "confirm" else "cancelled")
    follow = loan_turn(client, "Which documents are missing on my application?", blocked)
    assert follow["context_source"]["run_id"] == app["run_id"] and not follow["tools"]
    assert len(jobs.loan_history()) == 1


def test_loan_thread_uses_the_current_turn_and_rechecks_corrections(api):
    client, jobs, _ = api
    first = loan_turn(client, "Could you check my application?")
    assert first["intent"]["missing"] == ["application_id"] and not first["tools"]
    wrong = loan_turn(client, "1001", first)
    assert wrong["status"] == "clarification" and not wrong["tools"]
    result = loan_turn(client, "TPD-1001", wrong)
    assert "proof of identity" in result["answer"]
    changed = loan_turn(client, "Sorry, that was the wrong one. It's TPD-1004.", result)
    assert "proof of identity" not in changed["answer"] and "proof of income" in changed["answer"]
    assert changed["intent"]["update"] == "correction"
    assert [t["name"] for t in changed["tools"]] == ["application_status"]
    assert changed["tools"][0]["arguments"] == {"application_id": "TPD-1004"}
    denied = loan_turn(client, "Actually TPD-2002", changed)
    assert denied["status"] == "safe_stop" and not denied.get("facts")
    assert "under_review" not in str(denied)
    assert not loan_turn(client, "4242", denied)["tools"]
    thread = client.get(PREFIX+"loans/"+first["run_id"]).json()
    assert thread["conversation_id"] == first["run_id"]
    assert len(thread["turns"]) == 6 and thread["turns"][2] == result
    assert jobs.loan_history()[0]["turn_count"] == 6 and len(jobs.loan_history()) == 1
    assert jobs.loan_history()[0]["query"] == first["request"]["query"]
    assert client.get(PREFIX+"loans/"+first["run_id"], headers={"X-Session-ID":"wrong"}).status_code == 403


def test_loan_retries_cannot_fork_or_import_context(api):
    client, jobs, _ = api
    first = loan_turn(client, "My loan payment is missing.")
    assert first["intent"]["missing"] == ["account_last4"]
    assert not loan_turn(client, "4242")["tools"]
    assert not loan_turn(client, "Yes, please.")["tools"]
    second = loan_turn(client, "4242", first)
    assert second["offer_investigation"] and not second.get("confirmation")
    payload = {"client_request_id": second["request"]["client_request_id"],
               "query": "4242", "reply_to": first["run_id"]}
    duplicate = client.post(PREFIX+"loans", json=payload).json()
    assert duplicate["replay"] and duplicate["run_id"] == second["run_id"]
    size = len(jobs.loan_history())
    for invalid in ("demo-"+"0"*32, first["run_id"]):
        res = client.post(PREFIX+"loans", json=dict(payload, client_request_id=uuid4().hex, reply_to=invalid))
        assert res.status_code == 409
    assert len(jobs.loan_history()) == size
    decline = loan_turn(client, "No, thanks", second)
    assert not decline["tools"] and not decline.get("confirmation")
    assert not loan_turn(client, "yes", decline).get("confirmation")


@pytest.mark.parametrize("action", ["confirm", "cancel"])
def test_multiturn_draft_requires_current_verified_issue_then_button(api, action):
    client, jobs, root = api
    first = loan_turn(client, "My student loan payment is missing.")
    second = loan_turn(client, "It's 4242.", first)
    assert second["status"] == "completed" and second["offer_investigation"]
    assert [t["name"] for t in second["tools"]] == ["loan_status"]
    assert not second.get("confirmation")
    third = loan_turn(client, "Yes, please.", second)
    assert third["status"] == "waiting_confirmation" and third["intent"]["update"] == "accept_draft"
    assert [t["name"] for t in third["tools"]] == ["loan_status"]
    assert third["intent"]["field_source"] == "verified_receipt"
    cid = third["confirmation"]["draft"]["case_id"]
    assert ticket_count(root, cid) == 0
    for q in ("Yes", "Actually it's 7373."):
        assert client.post(PREFIX+"loans", json={"query":q,"reply_to":third["run_id"],
                          "client_request_id":uuid4().hex}).status_code == 409
    path = PREFIX+"runs/"+third["run_id"]+"/"+action
    body = {} if action == "cancel" else {"confirmation_request_id":uuid4().hex,
        "payload_sha256":third["confirmation"]["payload_sha256"]}
    decision = client.post(path,json=body).json()
    assert client.post(path,json=body).json()["replay"]
    assert ticket_count(root,cid) == int(action == "confirm")
    assert not loan_turn(client,"Yes, please",decision).get("confirmation")
    assert len(jobs.loan_history()) == 1


def test_loan_no_draft_after_denied_or_corrected_payment(api):
    client, jobs, _ = api
    read = loan_turn(client, "Look up loan 4242.")
    assert read["offer_investigation"]
    corrected = loan_turn(client, "Sorry, I meant 7373.", read)
    assert corrected["status"] == "safe_stop" and corrected["tools"][0]["status_code"] == 403
    assert not corrected.get("confirmation") and not corrected.get("offer_investigation")
    assert not loan_turn(client, "Yes", corrected)["tools"]
    read = loan_turn(client, "Look up loan 4242.")
    jobs.faults["loan_status"] = ("5xx", "5xx")
    failed = loan_turn(client, "Yes, please.", read)
    assert failed["status"] != "waiting_confirmation" and not failed.get("confirmation")
    assert len(failed["tools"]) == 1 and failed["tools"][0]["attempts"] == 2


def test_loan_history_survives_a_new_jobs_instance(api):
    client, jobs, _ = api
    first = loan_turn(client, "Where's my missing payment?")
    assert first["intent"]["missing"] == ["account_last4"]
    resumed = Jobs(jobs.root, jobs.core)
    try:
        with TestClient(web_app(resumed), headers=HEADERS) as restored:
            next_turn = loan_turn(restored, "It ends in 4242.", first)
            assert next_turn["offer_investigation"] and len(resumed.loan_history()) == 1
            assert [r["run_id"] for r in resumed.loan_thread(first["run_id"])["turns"]] == [
                first["run_id"], next_turn["run_id"]]
    finally:
        resumed.pool.shutdown(wait=True)


def test_failed_id_can_be_corrected_but_does_not_authorize_a_draft(api):
    client = api[0]
    blocked = loan_turn(client, "Check my loan ending in 7373.")
    assert blocked["status"]=="safe_stop"
    actual = loan_turn(client,"4242",blocked)
    assert actual["intent"]["update"]=="correction" and actual["offer_investigation"]
    assert not actual.get("confirmation")
    assert [t["arguments"] for t in actual["tools"]]==[{"account_last4":"4242"}]
    assert not loan_turn(client,"Yes")["tools"]


@pytest.mark.parametrize("query", [
    "4242", "How do I renew my vehicle registration?", "What is Social Security?",
    "My credit card payment is missing for account ending 4242.",
    "Check my application TPD-1001 and the payment for loan 4242.",
    "My student loan payment is missing.", "Check my application.", "中文提问",
])
def test_loan_scope_clarifies_before_account_or_policy_lookup(api, query):
    _, item = run(api[0], query)
    assert item["status"] == "clarification" and not item["tools"] and not item.get("confirmation")


@pytest.mark.parametrize("action", ["confirm", "cancel"])
def test_loan_draft_is_separate_from_an_explicit_decision(api, action):
    client, _, root = api
    path, r = run(client, "I made a payment on my student loan ending in 4242, but it's still not showing up. Can you check and prepare a support ticket if it's still unmatched?")
    assert r["status"] == "waiting_confirmation" and r["intent"]["ticket"]
    assert r["confirmation"]["original_answer"] == r["answer"]
    assert "No ticket has been submitted" in r["answer"] and "not been matched" in r["answer"]
    cid = r["confirmation"]["draft"]["case_id"]
    assert ticket_count(root, cid) == 0
    command = {"confirmation_request_id":"confirm-"+r["run_id"],
               "payload_sha256":r["confirmation"]["payload_sha256"]} if action == "confirm" else {}
    for _ in range(2):
        decision = client.post(path+"/"+action, json=command).json()
        assert decision["status"] == ("completed" if action == "confirm" else "cancelled")
        assert decision["confirmation"]["original_answer"] == r["answer"]
        elapsed = decision["trace"][-1]["elapsed_ms"]
        assert abs(decision["metrics"]["elapsed_ms"] - r["metrics"]["elapsed_ms"] - elapsed) < .011
        assert ticket_count(root, cid) == int(action == "confirm")
    assert decision["replay"]


def draft(api):
    client, jobs, root = api
    path, item = run(client, "I made a payment on my student loan ending in 4242, but it is missing. Can you check and prepare a support ticket if it is still unmatched?")
    assert item["status"] == "waiting_confirmation", item
    data = item["confirmation"]
    assert data["write_executed"] is False and item["completion"]["confirmation_failure"] == "confirmation_missing"
    cid = data["draft"]["case_id"]
    assert ticket_count(root, cid) == 0
    return path, item, cid, {"confirmation_request_id":uuid4().hex, "payload_sha256":data["payload_sha256"]}


@pytest.mark.parametrize("faults,success,attempts", [
    (("429","success"),True,2), (("5xx","5xx"),False,2),
    (("invalid_json","success"),True,2), (("schema_mismatch","success"),False,1)])
def test_read_failure_never_fabricates_a_result(api, faults, success, attempts):
    client, jobs, root = api
    jobs.faults["application_status"] = faults
    path, item = run(client, "Check application TPD-1001.")
    assert len(item["tools"]) == 1
    tool = item["tools"][0]
    assert tool["success"] == success and tool["attempts"] == attempts
    assert len(set(tool["request_ids"])) == attempts
    assert (item["status"] == "completed") == success
    assert ("proof of income" in item["answer"]) == success
    assert item["completion"]["task_completed"] == success
    assert client.get(path).json()["tools"] == item["tools"]


def test_acl_and_actor_scope(api):
    client, _, _ = api
    for query in ("Check application TPD-2002.", "Check my loan account ending 7373. Prepare a ticket."):
        path, r = run(client, query)
        assert r["status"] == "safe_stop" and not r.get("confirmation")
        assert r["tools"][0]["status_code"] == 403 and r["tools"][0]["attempts"] == 1
        assert "under_review" not in str(r) and "Payments are current" not in str(r)
        assert client.get(path, headers={"X-User-ID":"user-002"}).status_code == 403
        assert client.get(path, headers={"X-Session-ID":"wrong"}).status_code == 403


def test_repeat_cancel_and_stale_confirmation(api):
    client, _, root = api
    path, r, cid, command = draft(api)
    for _ in range(2):
        assert client.post(path+"/cancel").json()["status"] == "cancelled"
    assert client.post(path+"/confirm",json=command).status_code == 409
    assert ticket_count(root,cid) == 0


def test_expired_confirmation(api):
    client, jobs, root = api
    path, r, cid, command = draft(api)
    with closing(sqlite3.connect(jobs.root/"demo_cases.sqlite3")) as conn, conn:
        conn.execute("update case_runs set pending_expires_at_ms=1 where case_run_id=?",(r["case_run_id"],))
    res = client.post(path+"/confirm",json=command)
    assert res.status_code == 409 and "expired" in res.text
    assert ticket_count(root,cid) == 0


def test_authenticated_frozen_payload_and_exactly_one_ticket(api):
    client, jobs, root = api
    path, r, cid, command = draft(api)
    assert client.post(path+"/confirm",json=command,headers={"X-User-ID":"user-002"}).status_code == 403
    bad = dict(command,payload_sha256="0"*64)
    assert client.post(path+"/confirm",json=bad).status_code == 409
    assert ticket_count(root,cid) == 0
    first = client.post(path+"/confirm",json=command).json()
    second = client.post(path+"/confirm",json=command).json()
    assert second["replay"] and first["status"] == second["status"] == "completed"
    assert first["confirmation"]["receipt"] == second["confirmation"]["receipt"]
    assert [t["name"] for t in first["tools"]] == ["loan_status","user_confirmation","support_ticket"]
    decisions = [e for e in second["trace"] if e["node"] == "confirmation_result"]
    assert len(decisions) == 1
    assert decisions[0]["request_ids"] == [rid for t in first["tools"]
        if t["name"] in {"user_confirmation", "support_ticket"} for rid in t["request_ids"]]
    assert client.post(path+"/confirm",json=dict(command,confirmation_request_id="different")).status_code == 409
    assert client.post(path+"/cancel").status_code == 409
    assert ticket_count(root,cid) == 1


def test_unknown_after_commit_and_idempotent_recovery(api):
    client, jobs, root = api
    path, r, cid, command = draft(api)
    jobs.faults["support_ticket"] = ("response_lost_after_commit",)*2
    first = client.post(path+"/confirm", json=command).json()
    assert first["status"] == "write_unknown", first
    assert first["confirmation"]["write_executed"] is None
    assert first["tools"][-1]["error_code"] == "response_lost_after_commit"
    assert ticket_count(root,cid) == 1
    assert client.post(path+"/cancel").status_code == 409
    jobs.faults.clear()
    second = client.post(path+"/confirm", json=command).json()
    assert second["status"] == "completed" and second["confirmation"]["receipt"]["output"]["idempotent_replay"]
    decisions = [e for e in second["trace"] if e["node"] == "confirmation_result"]
    assert [e["status"] for e in decisions] == ["write_unknown", "completed"]
    ids = [set(e["request_ids"]) for e in decisions]
    assert ids[0].isdisjoint(ids[1])
    writes = [t for t in second["tools"] if t["name"] == "support_ticket"]
    assert len(writes) == 2
    for receipt in writes:
        assert set(receipt["request_ids"]) <= ids[1 if receipt["success"] else 0]
    assert ticket_count(root,cid) == 1
