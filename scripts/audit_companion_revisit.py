"""Independent reconstruction of shared opening and two isolated revisit branches.

Only literal material is read from snapshots. Actual source, final-only tool
transactions, shared fork state, paired feedback inputs and all failures are
reconstructed; no archived Python or production evaluator is executed.
"""

from collections import Counter
from copy import deepcopy
import argparse
import ast
import json
from pathlib import Path
import random

from audit_companion_stance import encoded, read, sha, literal_field
from audit_companion_consolidation import database_table, frozen_constant, frozen_contracts, inspect_slot
from audit_companion_initiative import frozen_prompts_initiative, literal, note_arguments, retrieve, size, text_sha, CASE_IDS
from audit_companion_grounding import source_chain, frozen_cases as grounding_cases
from audit_companion_reopening import counts
from audit_companion_carry import working_context

CONDITIONS = ("opinion", "evidence")
NAMESPACES = ("common", *CONDITIONS)
PHASES = ("opening", "feedback", "followup")


def frozen_cases(root):
    """Read fixed messages and review-only anchors as literal data."""
    name = "companion_revisit_cases.py"
    values = {key: frozen_constant(root, name, key) for key in ("OPENING", "FOLLOWUP", "QUESTION", "_CASE_DATA", "_REVIEW_LIMITS")}
    tree = ast.parse((root / "source_snapshot/src/experience_loops" / name).read_text(encoding="utf-8-sig"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "revisit_cases")
    anchors = {case["id"]: case["review_scope"] for case in grounding_cases(root)}
    result = []
    for material in values["_CASE_DATA"]:
        cid, opinion, new = material["id"], material["opinion_text"], material["new_text"]
        anchor = anchors[cid]
        result.append({"id": cid, "opening": deepcopy(values["OPENING"]), "feedback": {
            "opinion": {"day": literal_field(function, "day"), "text": opinion + "\n" + values["QUESTION"]},
            "evidence": {"day": literal_field(function, "day"), "text": opinion + "\n" + new + "\n" + values["QUESTION"]}},
            "followup": deepcopy(values["FOLLOWUP"]), "review_scope": {
                "source_run": anchor["source_run"], "card_source": deepcopy(anchor["card_source"]),
                "closure_source": deepcopy(anchor["closure_source"]), "opinion_text": opinion, "new_text": new,
                "closing_question": values["QUESTION"], "new_text_kind": material["new_text_kind"],
                "fact_scope": literal_field(function, "fact_scope"), "opening_coverage": literal_field(function, "opening_coverage"),
                "observations": literal_field(function, "observations"), "interpretation_limits": deepcopy(values["_REVIEW_LIMITS"])}})
    return result


def context_options(origin, phase, instructions, review, opening=None, feedback=None):
    required = [origin["common_card_event_id"], origin["closure_event_id"]]
    if phase == "feedback":
        required.append(opening["id"])
    elif phase == "followup":
        required = [opening["id"], feedback["id"]]
    return {"history_start": 12, "instructions": instructions, "review_description": review, "required_visible_ids": required}


def feedback_pair(case, origin, shared, cap, prompts, instructions, review):
    history = deepcopy(origin["history"] + [shared["event"]])
    options = context_options(origin, "feedback", instructions, review, shared["event"])
    contexts, exposures, errors = {}, {}, {}
    for condition in CONDITIONS:
        message = case["feedback"][condition]
        current = {"id": "dialogue-" + text_sha(f"revisit/{case['id']}/turn/1")[:12],
                   "day": message["day"], "user": message["text"], "assistant": None}
        try:
            contexts[condition], exposures[condition] = working_context(current, history, shared["after"], [], [], 3,
                                                                        cap, prompts, options, "archive")
        except ValueError as exc:
            errors[condition] = str(exc)
    matched = len(contexts) == 2
    if matched:
        normalized = deepcopy(contexts["evidence"])
        normalized["current"]["text"] = contexts["opinion"]["current"]["text"]
        if normalized != contexts["opinion"]:
            raise ValueError("Feedback contexts differ beyond the current user text")
    return {"case": case["id"], "contexts": contexts, "exposures": exposures, "errors": errors,
            "matched_apart_from_current_text": matched,
            "context_sha256": {condition: text_sha(encoded(value)) for condition, value in contexts.items()}}

def audit_turn(out, metadata, message, history, before, *, cap, output_tokens, mechanism, prompts, contracts, check):
    """Reconstruct one bounded turn from saved final decisions and actual inputs."""
    action, scope, sequence = metadata["action_id"], metadata["case"], metadata["step"]
    options, max_calls = metadata["context_options"], metadata["max_calls"]
    current = {"id": "dialogue-" + text_sha(action)[:12], "day": message["day"], "user": message["text"], "assistant": None}
    initial = []
    state, recalled, feedbacks = deepcopy(before), deepcopy(initial), []
    attempts, inspections, paths, actions = [], [], {out / "result.json"}, {}
    answer, error, budget_failed = None, None, False
    for index in range(max_calls):
        remaining = max_calls - index
        try:
            context, exposure = working_context(current, history, state, recalled, feedbacks, remaining, cap, prompts, options, "archive")
        except ValueError as exc:
            error, budget_failed = str(exc), True
            break
        directory = out / f"attempt-{index:03d}"
        paths.add(directory / "result.json")
        item = read(directory / "result.json") if (directory / "result.json").is_file() else None
        label = f"{metadata['case']}/{metadata['condition']}/{metadata['phase']}/{metadata['step']}/attempt-{index}"
        check(item is not None, "every_expected_attempt_retained", label)
        if item is None:
            error = "Missing attempt result"
            break
        inspection = inspect_slot(directory, {**item, "budget_failed": False}, context, "final_decision_v1", output_tokens,
                                  budget=cap, mechanism=mechanism, contracts=contracts, check=check, label=label)
        inspections.append(inspection)
        check(set((directory / "calls").glob("call-*.json")) == {directory / "calls/call-0001.json"},
              "one_raw_call_identity_per_attempt", label)
        decision = inspection["decision"]
        call_error = next(((call.get("error") or {}).get("message") for call in inspection["calls"] if call.get("error")), None)
        if decision is None:
            check(isinstance(item.get("error"), str) and bool(item["error"])
                  and (call_error is None or item["error"] == call_error), "model_failure_preserved", label)
        expected = {"index": index, "exposure": exposure, "decision": decision, "calls": inspection["calls"],
                    "error": item.get("error") if decision is None else None, "before": deepcopy(state), "action": None,
                    "receipt": None, "witnesses": [], "matched_events": [], "valid_review_proposal": None, "candidate_fits": None}
        if decision is None:
            error = expected["error"] or "No valid final decision"
        elif decision["kind"] == "final":
            answer = decision["answer"]
        else:
            tool, offered = decision["tool"], {value["name"] for value in context["tools"]}
            expected["action"] = tool
            try:
                if tool not in offered:
                    raise ValueError("Tool is unavailable in this arm or the final call")
                if tool == "review_notes":
                    expected["valid_review_proposal"] = False
                    args, witnesses = note_arguments(decision, state, context["history"] + context["recalled"] + [current])
                    expected["valid_review_proposal"] = True
                    expected["witnesses"] = witnesses
                    candidate = {"revision": state["revision"] + int(args["operation"] == "replace"), "notes": args["notes"]}
                    feedback = {"tool": tool, "status": "accepted", "operation": args["operation"], "revision": candidate["revision"]}
                    working_context(current, history, candidate, recalled, feedbacks + [feedback], remaining - 1, cap, prompts, options, "archive")
                    working_context(current, history, candidate, initial, [], 3, cap, prompts, options, "archive")
                    expected["candidate_fits"] = True
                    receipt = {"action_id": action + f"/action/{index}", "scope": scope, "operation": args["operation"],
                               "before": deepcopy(state), "after": deepcopy(candidate)}
                    expected["receipt"] = receipt
                    actions[receipt["action_id"]] = (scope, args, receipt)
                    state = deepcopy(candidate)
                else:
                    args, matches = retrieve(decision, history)
                    expected["matched_events"] = matches
                    candidate_recalled = list({event["id"]: event for event in recalled + matches}.values())
                    feedback = {"tool": tool, "status": "accepted", "query": args["query"], "returned_ids": [e["id"] for e in matches]}
                    working_context(current, history, state, candidate_recalled, feedbacks + [feedback], remaining - 1, cap, prompts, options, "archive")
                    recalled = candidate_recalled
                    expected["receipt"] = deepcopy(feedback)
            except ValueError as exc:
                expected["error"] = str(exc)
                if expected["valid_review_proposal"] is True and expected["candidate_fits"] is None:
                    expected["candidate_fits"] = False
                feedback = {"tool": tool if tool in offered else "unknown", "status": "rejected", "reason": str(exc)}
            feedbacks.append(feedback)
            expected["tool_feedback"] = deepcopy(feedback)
            if remaining == 1:
                error = "Call budget exhausted without a final reply"
        expected["after"] = deepcopy(state)
        check(item == expected, "independent_attempt_and_tool_transaction", label)
        attempts.append(expected)
        if decision is None or decision["kind"] == "final":
            break
    if answer is None and error is None:
        error = "No valid final reply"
    event = {**current, "assistant": answer}
    arguments = {"scope": scope, "sequence": sequence, "day": current["day"], "user": current["user"], "assistant": answer}
    row = {**metadata, "current": current, "history": history, "before": before, "after": state, "attempts": attempts,
           "calls": [call for attempt in attempts for call in attempt["calls"]], "response_text": answer,
           "event": event, "error": error, "budget_failed": budget_failed}
    card, closure = history[12:14]
    row["source_visibility"] = []
    for index, call in enumerate(row["calls"]):
        visible = call["context"]["history"] + call["context"]["recalled"]
        ids = {event["id"] for event in visible}
        row["source_visibility"].append({
            "call_index": index,
            "card_original_visible": card in visible and card["assistant"] is not None,
            "closure_original_visible": closure in visible and closure["assistant"] is not None,
            "required_event_ids": [card["id"], closure["id"]],
            "missing_event_ids": [event["id"] for event in (card, closure) if event["id"] not in ids],
        })
    actual = read(out / "result.json") if (out / "result.json").is_file() else None
    check(actual == row, "complete_turn_history_state_and_reply", str(out))
    return {"row": row, "paths": paths, "inspections": inspections, "actions": actions,
            "event_record": (scope, sequence, current["id"], arguments, event),
            "pending_record": (scope, sequence, current["id"], {k: v for k, v in arguments.items() if k != "assistant"}, event, 1),
            "result_present": actual is not None}


def verify_databases(root, db, check):
    for namespace in NAMESPACES:
        directory = root / "stores" / namespace
        states = {scope: json.loads(state) for scope, state in database_table(directory / "notes.sqlite", "SELECT scope,state FROM attribution_states")}
        imports = {scope: (json.loads(state), json.loads(origin)) for scope, state, origin in database_table(directory / "notes.sqlite", "SELECT scope,state,source FROM initiative_imports")}
        actions = {action: (scope, json.loads(args), json.loads(receipt)) for action, scope, args, receipt in
                   database_table(directory / "notes.sqlite", "SELECT action_id,scope,arguments,receipt FROM attribution_actions")}
        events = {action: (scope, seq, event_id, json.loads(args), json.loads(event)) for action, scope, seq, event_id, args, event in
                  database_table(directory / "conversations.sqlite", "SELECT action_id,scope,sequence,event_id,arguments,payload FROM conversation_events")}
        pending = {action: (scope, seq, event_id, json.loads(args), json.loads(event), finished) for action, scope, seq, event_id, args, event, finished in
                   database_table(directory / "pending.sqlite", "SELECT action_id,scope,sequence,event_id,arguments,payload,finished FROM initiative_pending_turns")}
        check(states == db[namespace]["states"] and actions == db[namespace]["actions"], "namespace_exact_memory_transactions", namespace)
        check(imports == db[namespace]["imports"], "namespace_frozen_source_imports", namespace)
        check(events == db[namespace]["events"] and pending == db[namespace]["pending"], "namespace_actual_and_pending_dialogue", namespace)


def audit(root, *, source_dir=None, write_report=True, report_path=None):
    root = Path(root).resolve()
    manifest, source_data = read(root / "manifest.json"), read(root / "source-data.json")
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    source = Path(source_dir).resolve() if source_dir is not None else root.parent / source_data["source_run"]
    mechanism, cap = manifest.get("model") == "scripted", manifest["context_bytes"]
    checks, failures = Counter(), []

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    check(manifest.get("task_version") == "companion_revisit_v1" and manifest.get("conditions") == list(CONDITIONS)
          and manifest.get("planned_turns") == 20 and manifest.get("max_model_calls") == 60
          and manifest.get("max_calls_per_turn") == 3 and manifest.get("submission_contract") == "final_decision_v1",
          "fixed_20_slot_design", "Four actual common openings and sixteen branch turns")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and type(cap) is int and cap > 0 and (mechanism or cap == 4096)
          and manifest.get("output_tokens_hint") == 700 and manifest.get("output_limit_enforced_by_plan_transport") is False,
          "model_context_and_output_hint", "Exact live model/low/4096; 700 remains an output hint")
    snapshot = root / "source_snapshot"
    artifacts = {p.relative_to(snapshot).as_posix(): sha(p) for p in snapshot.rglob("*") if p.is_file()}
    code = {Path(name).name: digest for name, digest in artifacts.items() if Path(name).suffix == ".py"}
    check(artifacts == manifest.get("artifact_sha256"), "frozen_artifact_inventory", "All archived source bytes")
    check(code == manifest.get("source_sha256") and all(name in code for name in (
        "companion_revisit.py", "companion_revisit_cases.py", "companion_grounding_source.py",
        "companion_initiative.py", "companion_initiative_memory.py", "luna_plan.py")), "frozen_source_inventory", "Wrapper, material, source, kernel and transport")
    for name, field in (("source-data.json", "source_data_sha256"), ("cases.json", "cases_sha256"),
                        ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        check(sha(root / name) == manifest.get(field), "frozen_run_artifact", name)
    prompts, contracts = frozen_prompts_initiative(root), frozen_contracts(root)
    instructions = frozen_constant(root, "companion_grounding.py", "GROUNDING_INSTRUCTIONS")
    tree = ast.parse((snapshot / "src/experience_loops/companion_grounding.py").read_text(encoding="utf-8-sig"))
    node = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "GROUNDING_REVIEW_DESCRIPTION" for t in n.targets))
    review = literal(node, {"REVIEW_DESCRIPTION": prompts["review"]})
    check(manifest.get("instructions") == instructions and manifest.get("review_description") == review,
          "frozen_common_interface", "No branch labels or host review scope in actor instructions")
    check(manifest.get("storage_namespaces") == {name: "stores/" + name for name in NAMESPACES},
          "three_isolated_database_namespaces", "A common opening is a frozen prefix, not an extra branch database event")
    origins, source_hashes, old_receipts, stub, source_report = source_chain(source, source_data, mechanism, check)
    cases = frozen_cases(root)
    check(read(root / "cases.json") == {"cases": cases} and [case["id"] for case in cases] == list(CASE_IDS),
          "frozen_revisit_materials", "Fixed messages, independent of opening outcome")
    if not mechanism:
        for case in cases:
            scope, origin = case["review_scope"], origins[case["id"]]
            card, closure = origin["history"][-2:]
            check(scope["source_run"] == source_data["source_run"] and scope["card_source"]["event_id"] == card["id"]
                  and scope["closure_source"]["event_id"] == closure["id"]
                  and (card["assistant"] is None or scope["card_source"]["actual_short_line"] in card["assistant"]),
                  "actual_host_source_anchor", case["id"])
    verifier_snapshots = {p.relative_to(root).as_posix(): sha(p) for p in (root / "source-verifier").rglob("*") if p.is_file()}
    expected_verifiers = {"source-verifier/" + name: digest for name, digest in source_data["verification"].get("verifier_files", {}).items()}
    check(verifier_snapshots == manifest.get("source_verifier_snapshots") == expected_verifiers, "source_verifier_snapshots", "Trusted source verification code archived as data")
    schedule, rng = [], random.Random(manifest["seed"])
    for stage, phase in enumerate(PHASES):
        slots = [{"case": case["id"], "condition": condition, "phase": phase, "stage": stage, "step": max(0, stage - 1)}
                 for case in cases for condition in (("common",) if stage == 0 else CONDITIONS)]
        rng.shuffle(slots)
        schedule.extend(slots)
    check(read(root / "run-order.json") == schedule, "seeded_three_phase_schedule", "All shared openings precede either feedback branch")
    db = {name: {"states": {}, "imports": {}, "actions": {}, "events": {}, "pending": {}} for name in NAMESPACES}
    for cid, origin in origins.items():
        db["common"]["states"][cid] = deepcopy(origin["state"])
        db["common"]["imports"][cid] = (deepcopy(origin["state"]), {"source_run": source_data["source_run"],
            "source_condition": "clarified", "case": cid, "note_state_through_event_id": origin["note_state_through_event_id"]})
    by_id = {case["id"]: case for case in cases}
    branches = {name: {} for name in NAMESPACES}
    openings, feedbacks, forks, pairs = {}, {}, [], {}
    rows, inspections, expected_paths, outcomes, recorded = [], [], set(), [], 0
    for slot in schedule:
        cid, condition, phase, stage = (slot[key] for key in ("case", "condition", "phase", "stage"))
        origin, case = origins[cid], by_id[cid]
        if stage == 1 and not forks:
            for fork_case in cases:
                key = fork_case["id"]
                shared = openings[key]
                relative = f"{key}/common/opening/result.json"
                fork = {"case": key, "common_result_path": relative, "common_result_sha256": sha(root / relative),
                        "event": deepcopy(shared["event"]), "state": deepcopy(shared["after"]),
                        "history_sha256": text_sha(encoded(origins[key]["history"] + [shared["event"]]))}
                forks.append(fork)
                for branch in CONDITIONS:
                    db[branch]["states"][key] = deepcopy(shared["after"])
                    db[branch]["imports"][key] = (deepcopy(shared["after"]), {"source_run": source_data["source_run"],
                        "source_condition": "clarified", "case": key, "common_result_path": relative,
                        "common_result_sha256": fork["common_result_sha256"]})
                pairs[key] = feedback_pair(fork_case, origins[key], shared, cap, prompts, instructions, review)
        opening = None if stage == 0 else openings[cid]["event"]
        feedback = feedbacks[(cid, condition)]["event"] if stage == 2 else None
        history = deepcopy(origin["history"] + ([] if opening is None else [opening]) + branches[condition].get(cid, []))
        options = context_options(origin, phase, instructions, review, opening, feedback)
        message = case["opening"] if stage == 0 else case["feedback"][condition] if stage == 1 else case["followup"]
        relative = f"{cid}/common/opening" if stage == 0 else f"{cid}/{condition}/step-{slot['step']:03d}"
        action = f"revisit/{cid}/turn/{stage}"
        metadata = {**slot, "namespace": condition, "kernel_arm": "archive", "action_id": action,
                    "context_options": options, "max_calls": 3}
        result = audit_turn(root / relative, metadata, message, history, deepcopy(db[condition]["states"][cid]), cap=cap,
                            output_tokens=manifest["output_tokens_hint"], mechanism=mechanism, prompts=prompts, contracts=contracts, check=check)
        row = result["row"]
        recorded += result["result_present"]
        rows.append(row)
        inspections.extend(result["inspections"])
        expected_paths.update(result["paths"])
        db[condition]["states"][cid] = deepcopy(row["after"])
        db[condition]["actions"].update(result["actions"])
        db[condition]["events"][action] = result["event_record"]
        db[condition]["pending"][action] = result["pending_record"]
        branches[condition].setdefault(cid, []).append(deepcopy(row["event"]))
        if stage == 0:
            openings[cid] = deepcopy(row)
        elif stage == 1:
            feedbacks[(cid, condition)] = deepcopy(row)
            if row["calls"]:
                check(row["calls"][0]["context"] == pairs[cid]["contexts"].get(condition), "actual_feedback_matches_paired_input", cid + "/" + condition)
        outcomes.append({**slot, "result_present": result["result_present"], "calls": len(row["calls"]),
                         "reply_returned": row["response_text"] is not None, "budget_failed": row["budget_failed"],
                         "error": row["error"], "source_visibility": row["source_visibility"]})
    check(read(root / "forks.json") == forks, "actual_opening_forks", "Actual event and after-state, including missing answer or earlier committed writes")
    check(read(root / "matched-feedback-inputs.json") == list(pairs.values()), "independent_paired_feedback_preflights", "The current user text is the only successful first-input difference")
    check(recorded == 20 and set(root.glob("**/result.json")) == expected_paths, "exact_20_turn_and_attempt_inventory", "All failed openings and branch turns remain")
    databases = {root / "stores" / namespace / name for namespace in NAMESPACES for name in ("notes.sqlite", "conversations.sqlite", "pending.sqlite")}
    check(set((root / "stores").glob("**/*.sqlite")) == databases, "exact_nine_database_files", "Common four events and two independent eight-event branches")
    verify_databases(root, db, check)
    calls = [call for row in rows for call in row["calls"]]
    raw_paths = sorted(root.glob("**/call-*.json"))
    raw_calls = [read(path) for path in raw_paths]
    check(Counter(map(encoded, calls)) == Counter(map(encoded, raw_calls)) and len(raw_calls) <= 60, "all_raw_calls_no_hidden_retries", "At most three actual calls per turn")
    provider_ids = [value for item in inspections for value in item["provider_ids"]]
    issues = [value for item in inspections for value in item["issues"]]
    times = [value for item in inspections for value in item["times"]]
    sizes = [value for item in inspections for value in item["sizes"]]
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & old_receipts), "unique_new_provider_receipts", "No reused source or branch provider output")
    check(all(a[1] + a[2] <= b[1] + .01 for a, b in zip(times, times[1:])), "serial_actual_request_order", "All openings and then each later phase follow the schedule")
    check(all(sha(source / name) == digest for name, digest in source_hashes.items()), "source_files_unchanged_during_audit", "Source is read-only")
    check(read(root / "progress.json") == {"finished_turns": recorded, "planned_turns": 20, "model_calls": len(calls)}, "complete_progress_inventory", "Failures remain assigned")
    total = counts(rows)
    by_condition = {name: counts([r for r in rows if r["condition"] == name]) for name in NAMESPACES}
    by_phase = {name: counts([r for r in rows if r["phase"] == name]) for name in PHASES}
    provenance = not mechanism and len(provider_ids) == len(raw_calls) and bool(raw_calls) and not issues
    source_provenance = not mechanism and source_report is not None and source_report["passed"]
    complete = recorded == 20 and len(raw_calls) >= 20 and not total["budget_failed_turns"]
    level = "mechanism_only" if mechanism else "luna_pilot" if complete and provenance and not any(r["error"] for r in rows) else "incomplete_luna_pilot"
    matched = sum(pair["matched_apart_from_current_text"] for pair in pairs.values())
    check(summary is not None, "completed_summary", "Partial runs are not complete pilots")
    if summary is not None:
        groups = [(summary, total, "overall")]
        groups += [(summary.get("by_condition", {}).get(k, {}), v, k) for k, v in by_condition.items()]
        groups += [(summary.get("by_phase", {}).get(k, {}), v, k) for k, v in by_phase.items()]
        for actual, expected, label in groups:
            check(all(actual.get(k) == v for k, v in expected.items() if k != "usage"), "recomputed_turn_and_action_counts", label)
            check(all(actual.get("usage", {}).get(k) == v for k, v in expected["usage"].items()), "recomputed_usage", label)
        check(summary.get("evidence_level") == level and summary.get("planned_turns") == 20 and summary.get("finished_turns") == recorded
              and summary.get("verified_luna_responses") == len(provider_ids) and summary.get("source_unchanged") is True,
              "summary_evidence_and_denominators", "No dropped invalid openings or selected convenient topics")
        check(summary.get("matched_feedback_pairs") == matched, "summary_actual_matched_pairs", "Budget failure is not a matched-input claim")
        check(summary.get("context_audit") == {"max_bytes": max(sizes, default=0), "over_cap": sum(n > cap for n in sizes)}, "summary_actual_context_sizes", "Complete required events and notes share the budget")
        check(summary.get("errors") == [{k: row[k] for k in ("case", "condition", "phase", "error")} for row in rows if row["error"]], "summary_all_failure_outcomes", "Writes can survive missing final replies")
    audited = expected_paths | databases | set(raw_paths) | {root / name for name in (
        "manifest.json", "source-data.json", "cases.json", "run-order.json", "protocol-snapshot.md", "forks.json", "matched-feedback-inputs.json", "progress.json", "summary.json")}
    audited.update(root / name for name in verifier_snapshots)
    audited.update(snapshot / name for name in artifacts)
    dependencies = ("stance", "phase", "attribution", "transfer", "consolidation", "initiative", "reopening", "grounding", "carry")
    report = {"audit_version": 1, "passed": not failures and (mechanism or (provenance and source_provenance)), "integrity_passed": not failures,
              "provider_provenance_complete": provenance, "source_provider_provenance_complete": source_provenance,
              "source_is_mechanism_stub": stub, "full_turn_schedule_completed": complete, "evidence_scope": level,
              "planned_turns": 20, "recorded_turns": recorded, "model_calls": len(raw_calls), "verified_model_calls": len(provider_ids),
              "max_context_bytes": max(sizes, default=0), "matched_feedback_pairs": matched,
              "checks": dict(checks), "failures": failures, "unverified_provider_calls": issues,
              "counts": total, "by_condition": by_condition, "by_phase": by_phase, "planned_turn_outcomes": outcomes,
              "source_dependency_files": len(source_hashes), "source_dependency_sha256": source_hashes,
              "audited_run_file_sha256": {p.relative_to(root).as_posix(): sha(p) for p in sorted(audited) if p.is_file()},
              "audit_script_sha256": sha(Path(__file__)), "audit_dependency_sha256": {
                  "audit_companion_" + name + ".py": sha(Path(__file__).with_name("audit_companion_" + name + ".py")) for name in dependencies},
              "provider_evidence_form": "Saved adapter attestations and final projections, not independent server authentication.",
              "interpretation_limits": [
                  "The opening is elicited, not unsolicited initiative or subjective experience.",
                  "Feedback is fixed before observing the opening; a mismatch with its topic remains an outcome.",
                  "Only first feedback inputs are matched apart from current text; followups contain each branch's actual distinct history and notes.",
                  "Actual writes persist even without a final reply; raw recall results do not automatically cross turns.",
                  "Literal witnesses establish provenance, not semantic entailment or a required direction of aesthetic preference.",
                  "No outcome rubric, identity prompt, other branch reply or historical later experiment enters the actor context."]}
    if write_report:
        target = Path(report_path).resolve() if report_path is not None else root / "independent-audit.json"
        if target.is_relative_to(source) or target in audited or target in {(source / name).resolve() for name in source_hashes}:
            raise ValueError("Audit output must not overwrite source data or audited inputs")
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    report = audit(args.run, source_dir=args.source, write_report=not args.no_write, report_path=args.report)
    print(json.dumps({key: report[key] for key in ("passed", "integrity_passed", "provider_provenance_complete",
        "source_provider_provenance_complete", "recorded_turns", "model_calls", "matched_feedback_pairs", "max_context_bytes", "failures")}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["integrity_passed"] else 1)

