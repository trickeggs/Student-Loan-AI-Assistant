"""Regressions for the public student-loan experience, without model weights."""
from __future__ import annotations

import json

import pytest

from src.case_resolution.runtime import GOAL_APPLICATION, GOAL_LOAN, GOAL_POLICY
from src.runtime.demo_contracts import StudentLoanRequest
from src.runtime.demo_loan import asserts_eligibility, historical_passages, policy_limits, progress_view, understand
from src.runtime.loan_memory import FRESH_MS, REMEMBER_MS, Memory
from src.inference.demo_worker import label_constraint


class Proposal:
    def complete(self, *_):
        # A proposal by itself is never permission for a read or write.
        return {"text": '{"loan":true,"application":true,"checklist":false,"policy":false}'}


def test_classification_constraint_permits_all_topic_action_combinations():
    class Tokens:
        eos_token_id = 0

        def encode(self, text, add_special_tokens):
            assert not add_special_tokens
            return list(map(ord, text))

    class Sequence(list):
        def __getitem__(self, key):
            return Sequence(super().__getitem__(key))

        def tolist(self):
            return list(self)

    groups = [["application","payment","policy"],["ask","explain","refresh"]]
    tokenizer = Tokens()
    allowed = label_constraint(tokenizer,groups,3)
    for topic in groups[0]:
        for action in groups[1]:
            prefix = Sequence([123,124,125])
            for token in tokenizer.encode(f"{topic} {action}", False)+[0]:
                assert token in allowed(0, prefix)
                prefix.append(token)
    with pytest.raises(ValueError):
        label_constraint(tokenizer,[["loan"],["invalid choice"]],0)


@pytest.mark.parametrize("question,goal,draft", [
    ("I'm struggling to afford my monthly student loan payments. Are there any options to lower them?",
     GOAL_POLICY, False),
    ("What student loan repayment plans could help reduce my monthly bill?", GOAL_POLICY, False),
    ("I submitted my student aid application a while ago, but I haven't heard anything back. "
     "My application ID is TPD-1001. Is there anything I still need to do?", GOAL_APPLICATION, False),
    ("Is TPD-1004 still pending?", GOAL_APPLICATION, False),
    ("My loan payment is missing for the account ending in 4242. Can you help?", GOAL_LOAN, False),
    ("Look up loan 4242. Please don't open a ticket.", GOAL_LOAN, False),
    ("Look up loan 4242. Draft a ticket if the payment is still missing.", GOAL_LOAN, True),
])
def test_loan_intents_come_from_current_text(question, goal, draft):
    request = StudentLoanRequest(query=question, client_request_id="case")
    result = understand(question, request, Proposal())
    assert result["goals"] == [goal] and not result["issue"] and result["ticket"] is draft
    assert bool(result["application_id"]) == (goal == GOAL_APPLICATION)
    assert bool(result["account_last4"]) == (goal == GOAL_LOAN)


def test_no_premature_personal_result_or_answer():
    def done(name, **output):
        return dict(graph="demo", node=name, model_calls=[], elapsed_ms=2.1, output=output)
    intro = [done("understand_query", intent=dict(application_id="", account_last4="", ticket=False,
                                                 model_proposal="private"))]
    assert progress_view(intro, []) is None
    intro.append(done("select_execution", path="retrieve_policy"))
    events = [*intro, done("retrieve_policy", evidence_ids=["one", "two"]),
              done("compose_answer", raw_answer="private"),
              dict(node="verify_answer",graph="demo", output={})]
    search = dict(events=[dict(node="retrieve",elapsed_ms=1,query="private",output={"sparse":20,"raw":"private"})])
    view = progress_view(events, [search])
    assert view["selected_count"] == 2
    assert [e["node"] for e in view["trace"]] == ["understand_query", "select_execution", "retrieve_policy"]
    assert "private" not in json.dumps(view)
    assert view["retrieval"][0]["events"][0]["output"] == {"sparse": 20}
    private = progress_view([*intro, done("workflow", facts={"private":"do not publish"})], [])
    assert "private" not in json.dumps(private)


def test_policy_never_decides_individual_eligibility():
    for text in ("You qualify [1].", "Yes, you are eligible [1].", "Your application was approved."):
        assert asserts_eligibility(text)
    for text in ("If you qualify, your payments may change [1].", "Ask whether you are eligible [1].",
                 "You may be able to change your repayment plan [2]."):
        assert not asserts_eligibility(text)


def test_examples_filtered_only_in_prompt_and_checked_after_generation():
    entry = {"evidence_id":"p1","content":"A plan depends on income. This example is $0 per month."}
    assert historical_passages([entry]) == [{"evidence_id":"p1","content":"A plan depends on income."}]
    assert "$0" in entry["content"]
    assert policy_limits("You could pay $0 [1].") == "historical_amount"
    assert policy_limits("You are eligible for this plan [2].")
    assert policy_limits("Your loan will be approved [2].")
    assert not policy_limits("The guide describes repayment plans based on income [2].")


def test_emergency_and_personal_offers_are_not_current_evidence():
    first = {"evidence_id":"a","content":"A short pause might help. You may qualify for relief. "
             "NEW: COVID-19 National Emergency\n\nAutomatic changes. This suspension will last until July."}
    second = {"evidence_id":"b","content":"The suspension of payments runs through June 2020. It is automatic."}
    third = {"evidence_id":"c","content":"Some repayment plans depend on income."}
    assert historical_passages([first, second, third]) == [
        dict(first,content="A short pause might help."), dict(second,content=""), third]
    assert "July" in first["content"]
    assert policy_limits("An administrative forbearance now applies [1].")=="historical_emergency"
    assert not policy_limits("Forbearance may temporarily reduce payments [2].")


def test_a_benefit_in_one_plan_is_not_an_exclusion_for_another():
    example = "The extended plan does not offer loan forgiveness"
    source = [{"content":"Income-driven plans may offer loan forgiveness."},{"content":example+"."}]
    assert policy_limits(example+" [1].",source)=="unverified_comparison"
    assert policy_limits("Unlike other plans, this one offers relief [1].",source)=="unverified_comparison"
    assert not policy_limits(example+" [2].",source)


def test_completely_filtered_history_cannot_trigger_a_policy_answer():
    from src.runtime.demo_graph import RunGraph
    from types import SimpleNamespace
    req = StudentLoanRequest(query="Tell me about payment relief",client_request_id="empty")
    source = {"evidence_id":"x","content":"The COVID-19 emergency has changed payment schedules."}
    demo = SimpleNamespace(loan_page=True, request=req)
    result = RunGraph.compose(demo, dict(domain="studentaid", evidence=[source], intent={}))
    assert result["status"]=="insufficient_evidence" and not result["citations"]
    assert result["prompt"]["excerpted_ids"] == ["x"] and not result["prompt"]["evidence_ids"]
    assert RunGraph.verify_answer(demo,result)["status"] == result["status"]


class DialogueModel:
    """Free-text classification only. Never supplies an account or permission."""
    def __init__(self, label, question=""):
        self.label = label
        self.question = question
        self.prompts = []

    def complete(self, system, user, version, limit, purpose):
        assert purpose == "task_extraction"
        self.prompts.append(json.loads(user))
        return {"text": json.dumps({"intent": self.label, "question": self.question})}


def decide(text, model, last=None):
    request = StudentLoanRequest(query=text,client_request_id="qa")
    previous = {"status":"clarification", "intent":last, "answer":last["issue"]} if last else None
    return understand(text, request, model, previous)


def test_free_text_can_change_the_meaning_of_a_payment_problem():
    first_model = DialogueModel("ambiguous","Is the bill hard to afford, or is a payment missing?")
    first = decide("Something's off with my repayments.", first_model)
    assert first["question_by"] == "model" and first["missing"] == ["payment_kind"]
    second = DialogueModel("policy")
    policy = decide("The monthly amount is more than I can manage.", second, first)
    assert policy["goals"] == [GOAL_POLICY] and "repayments" in policy["policy_query"]
    assert second.prompts[0]["last_question"] == first["issue"]
    lookup = decide("I've already paid.", DialogueModel("ambiguous"), first)
    assert lookup["goals"] == [GOAL_LOAN] and lookup["missing"] == ["account_last4"]
    payment = decide("It ends with 1489.", first_model, lookup)
    assert payment["account_last4"] == "1489" and payment["update"] == "supplement"
    assert len(first_model.prompts) == 1


@pytest.mark.parametrize("text,missing", [
    ("I made a payment last month and it's missing.", "account_last4"),
    ("My bank was debited twice.", "account_last4"),
    ("I'm just having a hard time with loan payments.", "payment_kind"),
])
def test_payment_decision_can_use_explicit_context(text,missing):
    i = decide(text, DialogueModel("ambiguous"))
    assert i["missing"] == [missing] and not i["ticket"]


def test_minimum_information_guard_for_model_questions_and_numbers():
    for unsafe in ("Send your full account number and the last four digits of your loan?",
                   "Please send your loan password and last four digits?",
                   "Your loan was approved. What are the last four digits?",
                   "Can I submit a ticket instead of asking for your loan's last four digits?"):
        i = decide("Where's my payment?",DialogueModel("payment",unsafe))
        assert i["issue"] != unsafe and i["question_by"] == "rule"
        assert "last four" in i["issue"] and not i["ticket"]
    bad = decide("Could you check my application?",DialogueModel("application","Can I see your full name?"))
    assert bad["question_by"]=="rule" and "application ID" in bad["issue"]
    assert not decide("8591",DialogueModel("payment"),bad)["account_last4"]
    assert decide("TPD-8591",DialogueModel("payment"),bad)["application_id"]=="TPD-8591"
    assert decide("What happened in 2021?",DialogueModel("unclear"),bad)["missing"] == ["application_id"]


def test_answering_an_actual_pair_of_choices_never_selects_an_id_or_grants_consent():
    model = DialogueModel("ambiguous")
    question = decide("Something is wrong with my payments.", model)
    first = decide("The former.", model, question)
    assert first["goals"] == [GOAL_POLICY] and "afford" in first["policy_query"]
    second = decide("Second one, please.", model, question)
    assert second["missing"] == ["account_last4"] and not second["ticket"]
    assert len(model.prompts) == 1
    unknown = decide("The first one.", DialogueModel("unclear"))
    assert unknown["issue"] and "choice" not in unknown and not unknown["ticket"]
    prior = dict(status="completed", run_id="first-policy", intent=first, citations=[{"number":1}],
                 answer="The guidance describes an income-driven repayment plan [1].")
    long = understand("The second one", None, model, prior)
    assert long["horizon"]=="ongoing" and long["source_run"]=="first-policy"
    assert "income-driven" not in long["policy_query"] and not long.get("ask_horizon")
    assert len(model.prompts) == 1
    prior["citations"] = []
    assert "choice" not in understand("The second one", None, model, prior)


def test_new_time_constraint_replaces_old_search_terms_without_rewriting_the_source():
    prior = dict(status="completed",run_id="source",intent=dict(focus="policy",ask_horizon=True),
                 answer="Ask about the extended repayment plan [2].",citations=[{"number":2}])
    temporary = understand("Just the next installment.", None, DialogueModel("payment"), prior)
    assert temporary["horizon"] == "temporary" and temporary["source_run"] == "source"
    assert "extended" not in temporary["policy_query"]
    assert "next installment" in temporary["policy_query"]
    assert not temporary.get("ask_horizon") and not temporary["account_last4"]
    ongoing = understand("This is an ongoing problem.", None, DialogueModel("previous"), prior)
    assert ongoing["horizon"]=="ongoing" and "short-term" not in ongoing["policy_query"]
    missing = understand("My bank was debited this month but no payment posted.", None, DialogueModel("payment"),prior)
    assert missing["missing"]==["account_last4"] and "horizon" not in missing
    assert prior["answer"] == "Ask about the extended repayment plan [2]."


def test_a_user_can_move_on_while_missing_an_id():
    first = decide("Where is my application?", DialogueModel("application"))
    assert decide("I don't know", DialogueModel("payment"), first)["scope_reason"]=="unknown_id"
    changed = decide("I can't find it. My bank was debited but I can't see the payment.",
                     DialogueModel("payment"), first)
    assert changed["missing"] == ["account_last4"] and changed["transition"] == "switch"
    blocked = decide("Please edit the date on the application TPD-2345.", DialogueModel("unsupported"), first)
    assert blocked["issue"] and not blocked["application_id"]


def test_consent_cannot_be_inferred_from_messages_and_an_unverified_offer():
    answer = understand("Yes, please",StudentLoanRequest(query="Yes, please",client_request_id="qa"),
                        DialogueModel("payment"),{"status":"completed","offer_investigation":True,
                        "intent":{"account_last4":"1111","focus":"payment"},
                        "facts":{"loan_status":{"payment_status_code":"payment_issue"}}})
    assert not answer["ticket"] and not answer["account_last4"]
    assert not decide("Please do not open a ticket for loan 1489.", DialogueModel("payment"))["ticket"]
    assert not decide("It's 1489", DialogueModel("payment"))["account_last4"]


def test_guard_does_not_promote_a_public_question_to_a_personal_read():
    i = decide("Policy only, don't look up loan 8496 or application TPD-1475.",DialogueModel("payment"))
    # Conflicting identifiers may prompt clarification. They never authorize a lookup.
    assert i["goals"] in ([],[GOAL_POLICY]) and not i["ticket"]
    j = decide("Policy only. Explain my loan 8234 repayment options.",DialogueModel("payment"))
    assert j["goals"] == [GOAL_POLICY] and "8234" not in j["policy_query"]


def test_vague_help_should_not_ask_for_personal_data():
    problem = decide("Can you help me with my payments?", DialogueModel("payment"))
    assert problem["missing"] == ["payment_kind"]
    assert decide("I paid two weeks ago", DialogueModel("ambiguous"), problem)["missing"] == ["account_last4"]
    policy = decide("I can't keep up with the installments.", DialogueModel("policy"), problem)
    assert "loan" in policy["policy_query"].lower() and "payments" in policy["policy_query"].lower()
    assert not policy["ticket"] and not policy["account_last4"]


def test_unknown_number_preserves_topic_and_disallows_accidental_submission():
    model = DialogueModel("application")
    first = decide("How's my application going?",model)
    lost = decide("I don't have my number",model,first)
    assert lost["scope_reason"]=="unknown_id" and lost["missing"]==["application_id"]
    fixed = decide("TPD-7890", model, lost)
    assert fixed["application_id"]=="TPD-7890" and fixed["update"]=="supplement"
    assert len(model.prompts)==1


def test_short_correction_is_bound_to_a_prefixed_application_and_current_topic():
    model = DialogueModel("application")
    first = decide("Is my application missing anything?",model)
    corrected = decide("Actually, I meant TPD-1075.", model, first)
    assert corrected["application_id"] == "TPD-1075" and corrected["field_source"]=="current_turn"
    assert corrected["update"]=="correction" and len(model.prompts)==1
    assert not decide("Sorry, I meant 1075.",model,first)["account_last4"]
    assert len(model.prompts)==1
    longer = decide("Can you please look up TPD-1076 and tell me if any forms are missing?",model,first)
    assert longer["application_id"]=="TPD-1076" and len(model.prompts)==2


def test_request_or_exclusion_must_survive_a_follow_up():
    model = DialogueModel("payment")
    yes = decide("My payment is missing. Can you open an investigation?",model)
    assert yes["draft_requested"] and not yes["ticket"]
    assert decide("Here you go: 6491",model,yes)["ticket"]
    no = decide("I paid last month. Please don't open a ticket.",model)
    assert decide("6491",model,no)["no_ticket"]
    assert not decide("Loan 6491 but please do not create a ticket.",model,yes)["ticket"]


def test_question_about_a_different_case_must_not_use_previous_id():
    prior = dict(status="completed",intent={"focus":"application","application_id":"TPD-4321"},
                 completion={"task_completed":True},facts={"application_status":{"application_id":"TPD-4321"}},
                 tools=[dict(name="application_status",success=True,request_ids=["r"],output={"application_id":"TPD-4321"})])
    def follow(q):
        return understand(q, StudentLoanRequest(query=q,client_request_id="qa"), DialogueModel("application"),prior)
    assert follow("Which documents do I still need?")["field_source"] == "verified_receipt"
    assert not follow("Which documents are missing on another application?")["application_id"]
    assert not follow("I gave you the wrong application number.")["application_id"]
    prior["tools"][0]["request_ids"]=[]
    assert not follow("Which documents do I still need?")["application_id"]


def test_expiry_always_uses_source_time_not_time_of_last_explanation():
    a = dict(application_id="TPD-4571", status_code="waiting_materials", missing_document_ids=["tax-proof"])
    read = dict(status="completed",created=100,run_id="receipt",intent={"focus":"application",
                "application_id":a["application_id"]}, completion={"task_completed":True},
                facts={"application_status":a},tools=[dict(name="application_status",success=True,
                request_ids=["http"],output=a)])
    follow = dict(path="explain_record",created=FRESH_MS, status="completed",
                  intent=read["intent"],facts=read["facts"], context_source={"run_id":"receipt"})
    def decision(at):
        return understand("What paperwork do I need?", None, DialogueModel("application"),
                          memory=Memory.from_turns([read,follow],now=at+100))
    assert decision(FRESH_MS)["reuse_record"]
    assert decision(FRESH_MS+1)["refresh_reason"]=="stale"
    assert decision(REMEMBER_MS+1)["missing"]==["application_id"]
    read["tools"][0]["output"]=dict(a,missing_document_ids=[])
    assert not decision(FRESH_MS)["application_id"]


def test_explicit_payment_reference_after_an_application_is_not_a_public_plan_question():
    facts = dict(account_last4="8612", payment_status_code="payment_issue", servicer_message="Not matched")
    read = dict(status="completed",run_id="pay",intent={"focus":"payment","account_last4":"8612"},
                completion={"task_completed":True},facts={"loan_status":facts},
                tools=[dict(name="loan_status",success=True,request_ids=["pay-rid"],output=facts)])
    decline = dict(status="completed",intent={"focus":"payment","update":"decline"})
    app = dict(status="clarification",intent={"focus":"application","missing":["application_id"]})
    memory = Memory.from_turns([read,decline,app])
    def decide_after_switch(q):
        return understand(q,None,DialogueModel("policy"),memory=memory)
    for q in ("What happened to my payment?", "How about that transaction?", "The debit we discussed earlier?"):
        i = decide_after_switch(q)
        assert i["focus"]=="payment" and i["reuse_record"] and i["source_turn"]==1
        assert i["no_ticket"] and not i["ticket"] and not i["application_id"]
    again = decide_after_switch("Please check the payment again.")
    assert again["action"]=="refresh" and again["focus"]=="payment" and again["account_last4"]=="8612"
    for q in ("What about that payment plan?", "How is the minimum payment calculated?", "How about the next payment?",
              "How can I lower my next payment?"):
        i = decide_after_switch(q)
        assert i["focus"]=="policy" and not i["account_last4"] and not i["ticket"]
