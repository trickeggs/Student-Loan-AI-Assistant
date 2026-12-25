"""Student loan product boundary and readable answers for verified single reads."""
from __future__ import annotations

import re

from src.case_resolution.runtime import GOAL_APPLICATION, GOAL_LOAN
from src.runtime.loan_dialogue import SCOPE_MESSAGE, understand, _public_text as public_question


def asserts_eligibility(text):
    """Catch direct individual eligibility claims. This is not an entailment check."""
    return bool(re.search(
        r"(?:^|[.!?,]\s+)(?:you(?:\s+definitely)?\s+(?:qualify|are eligible|are entitled|will qualify)\b|"
        r"you['’]re\s+(?:eligible|entitled|qualified)\b|your (?:application|request) (?:is|was) approved\b)",
        text, re.I))


AMOUNT = re.compile(r"[$£€]\s*\d|\b(?:usd|dollars?|zero dollars|zero payment|no monthly payments?)\b", re.I)
EMERGENCY = re.compile(r"\b(?:covid(?:[- ]?19)?|coronavirus|pandemic|national emergency|"
                       r"emergency (?:payment|relief|suspension)|administrative forbearance)\b", re.I)
DATED_PAUSE = re.compile(r"\b(?:automatic(?:ally)? (?:suspend|suspension|paused|forbearance)|"
                         r"(?:pause|suspension|relief|forbearance)\b.{0,180}\b(?:19|20)\d\d)\b", re.I)
PERSONAL_OFFER = re.compile(r"\byou (?:may|might|could) (?:qualify|be eligible)\b", re.I)
EXCLUSION = re.compile(
    r"\b(?:does not|do not|doesn't|don't|will not|cannot|can't|never|won't|no|excludes?|ineligible for)"
    r"\b[^.!?\n]{0,70}\b(?:forgiven|forgiveness|relief|cancellation|benefits?|discharge|waiver|eligibility)\b"
    r"|\b(?:forgiveness|relief|discharge|benefits?|waivers?) (?:is|are) (?:not (?:available|offered)|unavailable)\b"
    r"|\bunlike\b[^.!?\n]{0,60}\b(?:plans?|loans?|repayment|deferment|forbearance)\b", re.I)
PROMISE = re.compile(
    r"\b(?:guarantee(?:d|s)?|definitely|automatically (?:qualify|eligible)|"
    r"(?:you|your (?:loan|payment|balance|rate|application|request)s?) (?:will|must) (?:be |get |pay |receive |save |qualify|drop|decrease|have )|"
    r"you(?:'ll|’ll) (?:get|save|pay|receive|qualify|be approved)|"
    r"you (?:are|remain) (?:not )?(?:ineligible|eligible|entitled|approved|qualified)|"
    r"you (?:do not |don't |already |may |might |could )?qualify (?:for|under)|"
    r"you (?:may|might|could) be eligible for|"
    r"(?:we|i) (?:have )?(?:approved|changed|reduced|submitted|enrolled))\b", re.I)


def historical_passages(evidence):
    """Keep the source IDs and original text intact. Limit what may support a general answer.

    Archived pages mix ordinary guidance with emergency announcements. Drop the
    rest of an announcement, including continuation sentences without a date.
    """
    def excerpts(content):
        selected = []
        for sentence in re.split(r"(?<=[.!?])\s+", content):
            line = " ".join(sentence.split())
            if EMERGENCY.search(line) or DATED_PAUSE.search(line):
                break
            if AMOUNT.search(line) or PERSONAL_OFFER.search(line):
                continue
            selected.append(sentence)
        return " ".join(selected)
    return [dict(e, content=excerpts(e["content"])) for e in evidence]


def policy_limits(text, supporting=()):
    if asserts_eligibility(text):
        return "personal_eligibility_not_verified"
    if AMOUNT.search(text):
        return "historical_amount"
    if EMERGENCY.search(text) or DATED_PAUSE.search(text):
        return "historical_emergency"
    # The existence of a benefit for one plan is not evidence against any
    # other plan. Only accept a negative comparison quoted from its own source.
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if not EXCLUSION.search(sentence):
            continue
        ids = {int(n) for n in re.findall(r"\[(\d+)\]", sentence)}
        words = lambda s: " ".join(re.findall(r"[a-z0-9]+", s.lower()))
        claim = words(re.sub(r"\[\d+\]", "", sentence))
        if not any(1 <= n <= len(supporting) and claim in words(supporting[n-1]["content"]) for n in ids):
            return "unverified_comparison"
    if PROMISE.search(text):
        return "personal_promise"
    return ""


def frame_policy(intent, answer):
    """Keep service follow-ups separate from the cited, model-authored statements."""
    if intent.get("personal_eligibility"):
        return ("I can't determine your eligibility from historical guidance. "
                "Please check the current requirements with your loan servicer.\n\n" + answer)
    if intent.get("ask_horizon"):
        return ("That sounds stressful. " + answer + "\n\n"
                "Is the next payment your main concern, or do you need a longer-term change?")
    return answer


def progress_view(events, retrieval):
    """Publish completed scope/search steps only, never an unchecked answer or personal receipt."""
    done = {e["node"]: e for e in events if e["graph"] == "demo" and "elapsed_ms" in e}
    path = done.get("select_execution", {}).get("output", {}).get("path")
    if not path:
        return None
    intent = done["understand_query"]["output"]["intent"]
    view = dict(path=path, intent={k: intent[k] for k in ("application_id", "account_last4", "ticket",
                "update", "focus", "field_source", "source", "goals", "action", "transition", "source_turn",
                "from_topic", "prior_turn", "reported_debit", "reuse_record", "refresh_reason",
                "horizon", "choice", "relation") if k in intent},
                trace=[])
    show = {"normalize_input", "read_context", "understand_query", "route_domain", "validate_task", "select_execution"}
    search = done.get("retrieve_policy", {})
    ids = search.get("output", {}).get("evidence_ids")
    if ids:
        show.add("retrieve_policy")
        view["selected_count"] = len(set(ids))
        counts = {"sparse", "dense", "candidates", "scored", "selected", "attempts"}
        view["retrieval"] = [{"events": [
            {"node": e["node"], "elapsed_ms": e["elapsed_ms"],
             "output": {k: v for k, v in e["output"].items() if k in counts and type(v) is int}}
            for e in s["events"]]} for s in retrieval]
    for name, e in done.items():
        if name in show:
            view["trace"].append({k: e[k] for k in ("node", "graph", "elapsed_ms", "model_calls")})
    return view


DOCUMENTS = {"income-proof": "proof of income", "identity-proof": "proof of identity",
             "tax-proof": "tax documentation"}


def receipt_answer(intent, facts, status, *, offer=False, related=None):
    """Format real successful reads only. No model guesses about amounts or outcomes."""
    reused = bool(intent.get("reuse_record"))
    corrected = intent.get("update") == "correction"
    prefix = "Thanks for correcting that. " if corrected else ""
    if intent.get("relation"):
        available = {**(related or {}).get("facts", {}), **facts}
        statements = ["The records don't establish a link between your payment and your application."]
        if available.get("application_status"):
            statements.append(receipt_answer(dict(goals=[GOAL_APPLICATION], reuse_record=True),
                                             available, "completed"))
        if available.get("loan_status"):
            loan = available["loan_status"]
            tail = loan["account_last4"]
            message = loan.get("servicer_message") or loan["payment_status_code"].replace("_", " ")
            if loan.get("payment_status_code") == "payment_issue" and "not been matched" in message.lower():
                statements.append(f"The latest payment hasn't been matched to the loan ending in {tail} yet. "
                                  "That alone doesn't mean the payment failed.")
            else:
                statements.append(f"For the loan ending in {tail}, the servicer reports: {message}")
        return " ".join(statements)
    if intent["goals"] == [GOAL_APPLICATION]:
        app = facts["application_status"]
        number = app["application_id"]
        state = app["status_code"]
        if state == "waiting_materials":
            labels = [DOCUMENTS.get(k, k) for k in dict.fromkeys(app["missing_document_ids"])]
            missing = ", ".join(labels[:-1]) + " and " + labels[-1] if len(labels) > 1 else "".join(labels)
            if labels and (corrected or reused):
                where = "The last check for application" if reused else "The corrected application"
                only = "only " if len(labels) == 1 else ""
                return (prefix + f"{where} {number} lists {only}{missing} as missing."
                        + (" Please use this list instead of the earlier one." if intent.get("supersedes_turn") else ""))
            return (f"Your student aid application {number} is waiting for supporting documents."
                    + (f" You still need to provide {missing}." if missing else " Please check the document list."))
        description = {"under_review": "under review", "approved": "approved",
                       "rejected": "not approved"}.get(state, state.replace("_", " "))
        return prefix + f"The last check for student aid application {number} showed it was {description}."
    if intent["goals"] == [GOAL_LOAN]:
        loan = facts["loan_status"]
        message = loan.get("servicer_message", "").strip() or loan["payment_status_code"].replace("_", " ")
        tail = loan["account_last4"]
        answer = prefix + f"For the loan ending in {tail}, the servicer reports: {message}"
        if loan.get("payment_status_code") == "payment_issue":
            if reused:
                answer = (f"I can't tell whether the payment failed. For the loan ending in {tail}, "
                          f"the last check showed: {message}")
                if "not been matched" in message.lower():
                    answer = (f"I can't tell whether the payment failed. The latest payment hasn't been "
                              f"matched to the loan ending in {tail} yet.")
            if intent.get("reported_debit"):
                if not reused:
                    answer = "You mentioned a debit at your bank. " + answer
                answer += " I can't verify whether that's the same transaction you saw at your bank."
            elif not reused:
                answer += " This doesn't tell us whether the bank processed the payment."
        if reused and intent.get("no_ticket"):
            answer += " I haven't submitted a new ticket."
        if offer:
            answer += (" Would you like me to prepare a request to trace it?" if reused else
                       " Would you like me to draft a request for an investigation?")
        if status == "waiting_confirmation":
            if intent.get("update") == "accept_draft":
                answer = f"I rechecked the loan ending in {loan['account_last4']}. The issue is still open."
            answer += " I've prepared a draft for your review. No ticket has been submitted."
        return answer
    raise ValueError("Expected a verified application or loan read")
