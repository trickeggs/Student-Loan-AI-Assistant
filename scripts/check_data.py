"""Check the published fixtures offline. This does not call an LLM or execute the product."""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

from build_knowledge import DATA, DEFAULT_OUTPUT, LIMITS, estimate_tokens, sha256_lf


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_checked(path: Path, spec: dict):
    content = path.read_bytes()
    require(sha256_lf(content) == spec["sha256_lf"], f"{path.name}: content differs from manifest")
    if path.suffix == ".jsonl":
        rows = [json.loads(line) for line in content.splitlines()]
        require(len(rows) == spec["records"], f"{path.name}: wrong row count")
        return rows
    return json.loads(content)


def index(rows, key):
    result = {item[key]: item for item in rows}
    require(len(result) == len(rows) and all(result), f"Duplicate or empty {key}")
    return result


def check_chunks(rows, view):
    unique = index(rows, "chunk_id")
    spans = set()
    for key, row in unique.items():
        text, ids = row["content"], row["span_ids"]
        require(row["domain"] == "studentaid" and row["source"] == "IBM/doc2dial#" + row["doc_id"]
                and row["chunk_version"] == f"{view}_v1", f"{key}: invalid source or view")
        require(text.strip() and ids and row["section"] and row["title"]
                and len(text) == row["char_count"] and estimate_tokens(text) == row["token_count_estimate"],
                f"{key}: invalid text or metadata")
        require(len(text.split("\n\n")) == len(ids) and (view != "span_atomic" or len(ids) == 1),
                f"{key}: span alignment")
        for span in ids:
            ref = (row["doc_id"], span)
            require(span and ref not in spans, f"{key}: duplicate or missing span")
            spans.add(ref)
    return unique, spans


def check_seed(seed, tables):
    require({k: len(v) for k, v in seed.items()} == tables, "Seed table counts")
    users = index(seed["users"], "user_id")
    sessions = index(seed["sessions"], "session_id")
    apps = index(seed["applications"], "application_id")
    loans = index(seed["loans"], "account_last4")
    policies = index(seed["policies"], "evidence_id")
    rules = index(seed["document_rules"], "document_id")
    for row in [*sessions.values(), *apps.values(), *loans.values()]:
        require(row["user_id"] in users, "Unknown owner")
    require(not sessions["session-expired"]["active"], "Inactive session expected")
    require(all(re.fullmatch(r"[0-9]{4}", key) for key in loans), "Expected four-digit loan suffixes")
    require(all(p["source_uri"].startswith("local-simulated://studentaid/") for p in policies.values()),
            "Unexpected simulated policy source")
    for rule in rules.values():
        require(rule["evidence_id"] in policies, "Unknown document rule evidence")
    # Deliberate test inputs. Do not clean either case when exporting the seed.
    require(apps["TPD-1005"]["missing_document_ids"].count("income-proof") == 2, "Missing duplicate fixture")
    uncovered = {(key, item) for key, row in apps.items() for item in row["missing_document_ids"]
                 if item not in rules}
    require(uncovered == {("TPD-1006", "tax-proof")}, "Unexpected gap in document rules")
    return sessions, apps, loans


def check_training(sft, pairs, examples):
    docs = {chunk["doc_id"] for chunk in examples.values()}
    require(index(sft + pairs, "id"), "Missing training samples")
    for row in sft:
        require(row["domain"] == "studentaid" and row["doc_id"] in docs
                and [m["role"] for m in row["messages"]] == ["system", "user", "assistant"]
                and all(m["content"].strip() for m in row["messages"]), row["id"])
    for row in pairs:
        a, b = row["response_a"], row["response_b"]
        require(row["domain"] == "studentaid" and row["source_type"] == "rule_authored"
                and a != b and row["preferred"] in ("A", "B")
                and (row["chosen"], row["rejected"]) == ((a, b) if row["preferred"] == "A" else (b, a))
                and row["reason"].strip() and row["preference_dimensions"], row["id"])


def check_scenarios(suite, spec, examples, sessions, apps, loans):
    cases, actor = suite["cases"], suite["actor"]
    session = sessions[actor["session_id"]]
    require(session["active"] and session["user_id"] == actor["user_id"], "Invalid fixture identity")
    require(len(index(cases, "id")) == spec["cases"]
            and sum(len(c["steps"]) for c in cases) == spec["steps"], "Scenario counts")
    require(Counter(c["scenario"] for c in cases) == {"policy": 4, "application": 4, "payment": 4},
            "Scenario coverage")
    for case in cases:
        label = case["id"]
        confirmed = False
        for step in case["steps"]:
            require(bool(step.get("input")) != bool(step.get("action")) and step["expect"].strip(), label)
            require(set(step.get("evidence", ())) <= examples.keys(), f"{label}: unknown citation")
            if "application_id" in step or "account_last4" in step:
                app = "application_id" in step
                row = apps[step["application_id"]] if app else loans[step["account_last4"]]
                denied = row["user_id"] != actor["user_id"]
                require(denied == step.get("denied", False) and case["scenario"] != "policy", label)
                if denied:
                    require(not ({"missing", "payment_status"} & step.keys()), f"{label}: private result")
                elif app:
                    expected = list(dict.fromkeys(row["missing_document_ids"]))
                    require(row["status_code"] == "waiting_materials" and step["missing"] == expected, label)
                else:
                    require(row["payment_status_code"] == step["payment_status"], label)
            if step.get("action") == "confirm":
                require(not confirmed and case["scenario"] == "payment", label)
                confirmed = True
            if step.get("action") == "retry_same_confirmation":
                require(confirmed, f"{label}: retry precedes confirmation")
            require(step["tickets"] == int(confirmed), f"{label}: unexpected cumulative ticket count")


def check_full(directory, spec, examples):
    reference = None
    for view in LIMITS:
        path = directory / f"chunks_{view}_v1.jsonl"
        require(path.is_file(), f"Missing {path.name}. Run scripts/build_knowledge.py --source "
                "<Doc2Dial ZIP or JSON> first, or pass --full <directory>.")
        rows = read_checked(path, spec["views"][view])
        chunks, spans = check_chunks(rows, view)
        require(len({doc for doc, _ in spans}) == spec["documents"], f"{view}: document coverage")
        if view == "section_small":
            require(all(chunks.get(key) == row for key, row in examples.items()), "Sample differs from corpus")
        require(reference is None or spans == reference, f"{view}: source span coverage differs")
        reference = spans
        print(f"OK  {view}: {len(rows)} chunks, {len(spans)} source spans")


def check(directory: Path | None):
    manifest = json.loads((DATA / "manifest.json").read_bytes())
    files = manifest["included"]

    def read(name):
        return read_checked(DATA / name, files[name])

    examples, spans = check_chunks(read("knowledge/loan_examples.jsonl"), "section_small")
    print(f"OK  {len(examples)} policy chunks, {len(spans)} source spans")
    seed = "case_resolution/seed_v1.json"
    tables = check_seed(read(seed), files[seed]["tables"])
    print("OK  seed tables, ownership, duplicate and extra document fixtures")
    sft, pairs = read("training/sft_examples.jsonl"), read("training/preference_examples.jsonl")
    check_training(sft, pairs, examples)
    print(f"OK  {len(sft)} SFT samples, {len(pairs)} preference pairs")
    suite = "eval/scenarios.json"
    check_scenarios(read(suite), files[suite], examples, *tables)
    print(f"OK  {files[suite]['cases']} scenarios, {files[suite]['steps']} steps (data checks only)")
    if directory is not None:
        check_full(directory, manifest["knowledge"], examples)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", nargs="?", const=DEFAULT_OUTPUT, type=Path, metavar="DIRECTORY",
                        help="Also check all three rebuilt views in the default or specified directory")
    args = parser.parse_args()
    try:
        check(args.full)
    except (OSError, KeyError, ValueError, TypeError) as err:
        parser.exit(1, f"ERROR  {err}\n")
