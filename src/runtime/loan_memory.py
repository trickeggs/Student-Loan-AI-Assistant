"""Project the authenticated loan thread into a few scoped, expiring references.

The source of truth is the saved run, not a model summary or a client payload.
No model-supplied identifiers, inherited authorizations or cached tool calls.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from time import time
from typing import Iterable

FIELDS = {"application": "application_id", "payment": "account_last4"}
READS = {"application": "application_status", "payment": "loan_status"}
# Beyond the first window, a personal answer needs a fresh authorized lookup.
# Beyond the second, even the identifier must be supplied again.
FRESH_MS = 5 * 60_000
REMEMBER_MS = 15 * 60_000
MAX_TURNS = 64


def verified_read(run: dict) -> dict:
    """Validate a real source receipt, never a later explanation of it."""
    if (run.get("status") != "completed" or run.get("confirmation")
            or not run.get("completion", {}).get("task_completed")):
        return {}
    intent = run.get("intent", {})
    topic = intent.get("focus")
    key = FIELDS.get(topic)
    if not key or not intent.get(key):
        return {}
    name = READS[topic]
    tools = [t for t in run.get("tools", []) if t.get("name") == name]
    if len(tools) != 1:
        return {}
    tool = tools[0]
    facts = run.get("facts", {}).get(name) or {}
    output = tool.get("output") or {}
    if (not tool.get("success") or not tool.get("request_ids")
            or tool.get("status_code", 200) != 200
            or tool.get("arguments", {}).get(key, intent[key]) != intent[key]
            or facts.get(key) != intent[key] or output.get(key) != intent[key]
            or any(output.get(k) != v for k, v in facts.items())):
        return {}
    return facts


@dataclass
class Record:
    topic: str
    run_id: str
    turn: int
    captured: int
    facts: dict
    request_ids: list
    offered: bool

    def source(self):
        return {"run_id": self.run_id, "turn": self.turn, "captured": self.captured,
                "tool": READS[self.topic], "request_ids": self.request_ids}

    def fresh(self, now):
        if self.topic == "application":
            valid = bool(self.facts.get("status_code")) and isinstance(self.facts.get("missing_document_ids"), list)
        else:
            valid = bool(self.facts.get("payment_status_code") and self.facts.get("servicer_message"))
        return valid and 0 <= now - self.captured <= FRESH_MS


@dataclass
class Topic:
    turn: int = 0
    waiting: str = ""
    record: Record | None = None
    no_ticket: bool = False
    reported_debit: bool = False
    correcting: bool = False
    expired: bool = False
    public_query: str = ""
    public_answer: str = ""
    source_run: str = ""
    retry_value: str = ""


@dataclass
class Memory:
    previous: dict = field(default_factory=dict)
    topics: dict[str, Topic] = field(default_factory=dict)
    active: str = ""
    paused_draft: bool = False
    now: int = field(default_factory=lambda: int(time() * 1000))

    def topic(self, name: str) -> Topic:
        return self.topics.get(name, Topic())

    def offer(self):
        """A short yes is valid for the immediately preceding offer only."""
        run = self.previous
        i = run.get("intent", {})
        slot = self.topic("payment")
        rec = slot.record
        if (i.get("focus") != "payment" or not run.get("offer_investigation")
                or run.get("status") != "completed" or run.get("confirmation") or slot.no_ticket
                or not rec or not rec.offered or rec.facts.get("payment_status_code") != "payment_issue"
                or i.get("account_last4") != rec.facts.get("account_last4")):
            return False
        return bool(verified_read(run) or (rec.run_id and
            run.get("context_source", {}).get("run_id") == rec.run_id))

    @classmethod
    def from_turns(cls, turns: Iterable[dict], *, now=None):
        mem = cls(now=now if now is not None else int(time() * 1000))
        for n, r in enumerate(turns, 1):
            i = r.get("intent", {})
            status = r.get("status")
            focus = i.get("focus", "")
            stamp = r.get("created", mem.now)
            if not 0 <= mem.now - stamp <= REMEMBER_MS:
                # Old links remain readable, not authority to use old personal IDs.
                if focus in FIELDS:
                    mem.topics[focus] = Topic(expired=True)
                continue
            mem.previous = r
            if focus not in (*FIELDS, "policy"):
                continue
            mem.active = focus
            slot = mem.topics.setdefault(focus, Topic())
            if focus == "policy":
                if status == "completed" and r.get("citations"):
                    slot.turn = r.get("position", n)
                    slot.public_query = i.get("policy_query", "")[-350:]
                    slot.public_answer = r.get("answer", "")[:400]
                    slot.source_run = r.get("run_id", "")
                elif status not in ("clarification", "completed"):
                    slot.public_query = slot.public_answer = slot.source_run = ""
                continue
            slot.turn = r.get("position", n)
            key, tool = FIELDS[focus], READS[focus]
            value = i.get(key)
            slot.waiting = next(iter(i.get("missing", [])), "") if status == "clarification" else ""
            if i.get("update") == "decline" or r.get("confirmation"):
                # Declining an offer (or acting on a draft) can never renew it.
                slot.no_ticket = True
                if r.get("confirmation") and slot.record and value != slot.record.facts[key]:
                    slot.record = None
                continue
            if i.get("scope_reason") == "correct_number" or i.get("reset_record"):
                slot.record = None
                slot.retry_value = ""
                slot.correcting = i.get("scope_reason") == "correct_number"
                slot.no_ticket = True
                slot.reported_debit = False
            if i.get("reported_debit") is not None:
                slot.reported_debit = bool(i["reported_debit"])
            if "no_ticket" in i:
                slot.no_ticket = bool(i["no_ticket"])
            if not value or r.get("path") == "explain_record":
                continue
            # Any attempted replacement or failed recheck invalidates the old reference.
            slot.record = None
            slot.correcting = False
            slot.retry_value = ""
            parts = verified_read(r)
            reads = [t for t in r.get("tools", []) if t.get("name") == tool]
            if parts:
                slot.record = Record(focus, r.get("run_id", ""), slot.turn, stamp, parts,
                                     reads[0]["request_ids"], bool(r.get("offer_investigation")))
                slot.expired = False
            elif len(reads) == 1 and not reads[0].get("success") and (
                    reads[0].get("error_code") == "timeout" or reads[0].get("status_code") in (429, 500, 502, 503, 504)):
                slot.retry_value = value
        return mem
