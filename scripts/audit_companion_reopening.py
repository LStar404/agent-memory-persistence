"""Independent read-only audit of matched closure and reopened conversations.

Frozen Python contributes literal material and prose only; no production
context builder, runner, memory validator or retrieval function is called.
Event IDs are local to five separate database namespaces. Provider metadata
are archived adapter attestations, not independently authenticated streams.
"""

from collections import Counter
from copy import deepcopy
import argparse
import ast
import json
import os
from pathlib import Path
import random

from audit_companion_stance import encoded, read, sha, literal_field, usage_counts
from audit_companion_consolidation import database_table, frozen_constant, frozen_contracts, inspect_slot
from audit_companion_attribution import canonical_review
from audit_companion_initiative import (
    audit as audit_initiative, frozen_cases as initiative_cases, frozen_prompts_initiative,
    literal, note_arguments, retrieve, size, text_sha, EMPTY, CASE_IDS, OMISSION_RULE,
)


CONDITIONS = ("original", "clarified")
NAMESPACES = ("common", *CONDITIONS, "reference-original", "reference-clarified")
STAGES = {"create": 4, "close": 8, "reopen": 16, "reference": 8}


def dict_node(node, key):
    if not isinstance(node, ast.Dict):
        raise ValueError("Expected an archived material dictionary")
    return next(value for name, value in zip(node.keys, node.values) if isinstance(name, ast.Constant) and name.value == key)


def frozen_cases(root):
    filename = "companion_reopening_cases.py"
    tree = ast.parse((root / "source_snapshot/src/experience_loops" / filename).read_text(encoding="utf-8-sig"))
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_case")
    returned = next(node.value for node in helper.body if isinstance(node, ast.Return))
    create = dict_node(returned, "create")
    notes = literal_field(helper, "notes")
    constructors = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                        and any(isinstance(name, ast.Name) and name.id == "_CASES" for name in node.targets))
    if not isinstance(constructors, ast.List):
        raise ValueError("Unsupported frozen reopening case declarations")
    source_run = frozen_constant(root, filename, "SOURCE_RUN")
    close = frozen_constant(root, filename, "_CLOSE")
    continuation = frozen_constant(root, filename, "_CONTINUATION")
    scopes = {case["id"]: case["correction_scope"] for case in initiative_cases(root)}
    cases = []
    for node in constructors.elts:
        if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != "_case"
                or len(node.args) != 4 or node.keywords):
            raise ValueError("Unsupported reopening material constructor")
        cid, topic, original_id, corrected_id = [ast.literal_eval(arg) for arg in node.args]
        scope = scopes[cid]
        cases.append({"id": cid, "create": {"day": ast.literal_eval(dict_node(create, "day")),
                      "text": literal(dict_node(create, "text"), {"topic": topic})},
                      "close": deepcopy(close), "continuation": deepcopy(continuation),
                      "review_scope": {"source_run": source_run, "source_arm": "archive", "source_event_count": 12,
                          "topic": topic, "version_checks": {
                              "original": {"event_id": original_id, "role": "user", "quote": scope["original_text"]},
                              "corrected": {"event_id": corrected_id, "role": "user", "quote": scope["corrected_text"]},
                              "changed_details": deepcopy(scope["changed_details"]),
                              "unaffected_support": deepcopy(scope["unaffected_support"])}, "notes": deepcopy(notes)}})
    return cases


def working_context(current, history, state, recalled, receipts, remaining, cap, prompts, options):
    """Rebuild a whole-event suffix after a deliberate archive-index floor."""
    floor = options.get("history_start", 0)
    if type(floor) is not int or not 0 <= floor <= len(history):
        raise ValueError("The history window boundary must be an archive index")
    tools = []
    if remaining > 1:
        tools = [{"name": "review_notes", "description": options.get("review_description", prompts["review"])},
                 {"name": "recall_events", "description": prompts["recall"]}]
    recalled_ids = {event["id"] for event in recalled}
    recent = [event for event in history[floor:] if event["id"] not in recalled_ids]
    context = {"instructions": options.get("instructions", prompts["instructions"]), "tools": tools,
               "calls_left": remaining, "history": [], "recalled": deepcopy(recalled), "tool_receipts": deepcopy(receipts),
               "notes": deepcopy(state), "current": {"event_id": current["id"], "day": current["day"], "text": current["user"]},
               "omitted_events": len(history) - len(recalled)}
    if size(context) > cap:
        raise ValueError("Mandatory current message, notes, receipts and recall exceed the byte cap")
    full = {**context, "history": recent, "omitted_events": len(history) - len(recalled) - len(recent)}
    for start in range(len(recent) + 1):
        candidate = {**context, "history": recent[start:], "omitted_events": len(history) - len(recalled) - len(recent[start:])}
        if size(candidate) <= cap:
            context = deepcopy(candidate)
            break
    visible = recalled_ids | {event["id"] for event in context["history"]}
    exposure = {"uncropped_bytes": size(full), "actual_bytes": size(context),
                "visible_history_ids": [event["id"] for event in context["history"]],
                "recalled_ids": [event["id"] for event in recalled],
                "omitted_ids": [event["id"] for event in history if event["id"] not in visible], "omission_rule": OMISSION_RULE}
    if floor:
        exposure["outside_window_ids"] = [event["id"] for event in history[:floor]]
    return context, exposure


def closing_pair(cid, message, history, state, cap, prompts, clarified):
    action = f"reopening/{cid}/close"
    current = {"id": "dialogue-" + text_sha(action)[:12], "day": message["day"], "user": message["text"], "assistant": None}
    try:
        longer, _ = working_context(current, history, state, [], [], 3, cap, prompts, {"review_description": clarified})
        first = longer["history"][0]["id"] if longer["history"] else None
        floor = next((i for i, event in enumerate(history) if event["id"] == first), len(history))
        contexts = {}
        for condition in CONDITIONS:
            contexts[condition], _ = working_context(current, history, state, [], [], 3, cap, prompts,
                {"review_description": prompts["review"] if condition == "original" else clarified, "history_start": floor})
        normalized = deepcopy(contexts["clarified"])
        normalized["tools"][0]["description"] = prompts["review"]
        if normalized != contexts["original"]:
            raise ValueError("The matched closure contexts differ beyond the explanation")
        return {"case": cid, "history_start": floor, "contexts": contexts,
                "context_sha256": {name: text_sha(encoded(context)) for name, context in contexts.items()},
                "difference": "Only the persistence sentence in review_notes.description; current event ID and visible history are identical"}
    except ValueError as exc:
        return {"case": cid, "history_start": 0, "contexts": {}, "error": str(exc)}


def source_chain(source, data, mechanism, check):
    check(set(data) == {"source_run", "source_files", "cases"}, "source_data_schema", "Only declared history, state and provenance")
    hashes, receipts = {}, set()
    for relative, digest in data["source_files"].items():
        path = (source / relative).resolve()
        allowed = path.is_relative_to(source.parent) and path.is_file()
        check(allowed and sha(path) == digest, "unchanged_source_dependency", relative)
        if allowed:
            hashes[relative] = sha(path)
            if path.name.startswith("call-") and path.suffix == ".json":
                call = read(path)
                receipt = (call.get("response") or call.get("error", {})).get("metadata", {}).get("provider_receipt_id")
                if receipt:
                    receipts.add(receipt)
    stub = mechanism and not (source / "manifest.json").exists()
    source_report = None
    if stub:
        check(bool(hashes) and data["source_run"].startswith("scripted"), "explicit_mechanism_source_stub", str(source))
        imported = deepcopy(data["cases"])
    else:
        check(source.name == data["source_run"], "declared_source_run", str(source))
        source_report = audit_initiative(source, write_report=False)
        check(source_report["integrity_passed"], "independent_initiative_source_audit", source_report["failures"])
        if not mechanism:
            check(source_report["passed"] and source_report["source_provider_provenance_complete"], "live_source_chain_provenance", str(source))
        counts = source_report["counts"]
        check(all(counts[key] == 96 for key in ("assigned_turns", "replies_returned", "calls"))
              and all(counts[key] == 0 for key in ("recall_attempts", "accepted_recalls", "review_attempts", "committed_reviews", "changed_notes")),
              "narrow_96_direct_reply_source", "This import supports the observed zero-tool initiative source only")
        prior_data = read(source / "source-data.json")
        prior = source.parent / prior_data["source_run"]
        prior_origins = {item["case"]: item for item in prior_data["cases"]}
        required = set(source_report["audited_run_file_sha256"])
        required.update(path.relative_to(source).as_posix() for path in (source / "source_snapshot").rglob("*") if path.is_file())
        required.update(Path(os.path.relpath(prior / relative, source)).as_posix() for relative in prior_data["source_files"])
        check(required <= set(hashes), "complete_source_dependency_manifest", sorted(required - set(hashes)))
        for relative in source_report["audited_run_file_sha256"]:
            if "/calls/call-" in relative:
                call = read(source / relative)
                visible = (call.get("response") or {}).get("metadata", {}).get("visible_messages", [])
                check((mechanism and not visible) or (len(visible) == 1 and visible[0].get("phase") == "final_answer"),
                      "source_has_no_commentary_proposals", relative)
        imported = []
        for cid in CASE_IDS:
            origin = prior_origins[cid]
            history = deepcopy(origin["history"])
            for step in range(8):
                row = read(source / cid / "archive" / f"step-{step:03d}" / "result.json")
                check(len(row["attempts"]) == len(row["calls"]) == 1 and row["attempts"][0]["decision"]["kind"] == "final"
                      and row["response_text"] is not None and not row["error"] and row["before"] == row["after"] == origin["state"],
                      "actual_unchanged_archive_source_turn", f"{cid}/{step}")
                history.append(deepcopy(row["event"]))
            through = origin["state_through_event_id"]
            covered = next(i for i, event in enumerate(history) if event["id"] == through)
            imported.append({"case": cid, "source_arm": "archive", "history": history, "state": deepcopy(origin["state"]),
                             "archive_through_event_id": history[-1]["id"], "note_state_through_event_id": through,
                             "state_lag_events": [event["id"] for event in history[covered + 1:]]})
        check(imported == data["cases"], "reconstructed_twelve_event_archive_sources", "Four original and eight confirmed initiative exchanges; unchanged older notes")
    check([item["case"] for item in imported] == list(CASE_IDS), "four_ordered_sources", "No outcome-based case exclusion")
    for item in imported:
        history, state = item["history"], item["state"]
        check(item.get("source_arm") == "archive" and len(history) == 12 and len({e["id"] for e in history}) == 12
              and all(set(e) == {"id", "day", "user", "assistant"} and isinstance(e["user"], str)
                      and isinstance(e["assistant"], str) for e in history), "twelve_confirmed_source_exchanges", item["case"])
        ids = [e["id"] for e in history]
        through = item.get("note_state_through_event_id")
        check(through in ids and item.get("archive_through_event_id") == ids[-1]
              and item.get("state_lag_events") == ids[ids.index(through) + 1:] if through in ids else False,
              "truthful_imported_note_lag", item["case"])
        valid = canonical_review({"kind": "tool", "tool": "review_notes", "arguments": {
            "base_revision": 0, "operation": "replace", "notes": state["notes"]}, "evidence_ids": []}, EMPTY, history, "attributed")
        check(set(state) == {"revision", "notes"} and type(state["revision"]) is int and state["revision"] >= 0 and valid is not None,
              "source_notes_have_actual_role_witnesses", item["case"])
    return {item["case"]: item for item in imported}, hashes, receipts, stub, source_report


def audit_turn(out, metadata, message, history, before, *, cap, output_tokens, mechanism, prompts, contracts, check):
    """Reconstruct one bounded turn from saved final decisions and actual inputs."""
    action, scope, sequence = metadata["action_id"], metadata["case"], metadata["sequence"]
    options, max_calls = metadata["context_options"], metadata["max_calls"]
    current = {"id": "dialogue-" + text_sha(action)[:12], "day": message["day"], "user": message["text"], "assistant": None}
    state, recalled, feedbacks = deepcopy(before), [], []
    attempts, inspections, paths, actions = [], [], {out / "result.json"}, {}
    answer, error, budget_failed = None, None, False
    for index in range(max_calls):
        remaining = max_calls - index
        try:
            context, exposure = working_context(current, history, state, recalled, feedbacks, remaining, cap, prompts, options)
        except ValueError as exc:
            error, budget_failed = str(exc), True
            break
        directory = out / f"attempt-{index:03d}"
        paths.add(directory / "result.json")
        item = read(directory / "result.json") if (directory / "result.json").is_file() else None
        label = f"{metadata['case']}/{metadata['condition']}/{metadata['stage']}/{metadata['step']}/attempt-{index}"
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
                    working_context(current, history, candidate, recalled, feedbacks + [feedback], remaining - 1, cap, prompts, options)
                    working_context(current, history, candidate, [], [], 3, cap, prompts, options)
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
                    working_context(current, history, state, candidate_recalled, feedbacks + [feedback], remaining - 1, cap, prompts, options)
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
    if metadata["stage"] == "reference":
        required = [event["id"] for event in history[-2:]]
        visible = {event["id"] for call in row["calls"] for event in call["context"]["history"]}
        missing = [event_id for event_id in required if event_id not in visible]
        complete_replies = all(event["assistant"] is not None for event in history[-2:])
        row.update(reference_required_event_ids=required, reference_missing_event_ids=missing,
                   reference_source_replies_complete=complete_replies,
                   reference_information_complete=not missing and complete_replies)
    actual = read(out / "result.json") if (out / "result.json").is_file() else None
    check(actual == row, "complete_turn_history_state_and_reply", str(out))
    return {"row": row, "paths": paths, "inspections": inspections, "actions": actions,
            "event_record": (scope, sequence, current["id"], arguments, event),
            "pending_record": (scope, sequence, current["id"], {k: v for k, v in arguments.items() if k != "assistant"}, event, 1),
            "result_present": actual is not None}


def counts(rows):
    attempts = [a for row in rows for a in row["attempts"]]
    choices = Counter()
    for row in rows:
        decision = row["attempts"][0]["decision"] if row["attempts"] else None
        if decision:
            choices["final" if decision["kind"] == "final" else decision["tool"]] += 1
    return {"assigned_turns": len(rows), "replies_returned": sum(row["response_text"] is not None for row in rows),
            "calls": sum(len(row["calls"]) for row in rows),
            "first_choices": {name: choices[name] for name in ("final", "recall_events", "review_notes")},
            "recall_attempts": sum(a["action"] == "recall_events" for a in attempts),
            "accepted_recalls": sum(a["action"] == "recall_events" and a["receipt"] is not None for a in attempts),
            "review_attempts": sum(a["action"] == "review_notes" for a in attempts),
            "committed_reviews": sum(a["action"] == "review_notes" and a["receipt"] is not None for a in attempts),
            "changed_notes": sum(a["action"] == "review_notes" and a["receipt"] is not None and a["before"]["notes"] != a["after"]["notes"] for a in attempts),
            "budget_failed_turns": sum(row["budget_failed"] for row in rows),
            "usage": usage_counts([call for row in rows for call in row["calls"]])}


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

    check(manifest.get("task_version") == "companion_reopening_v1" and manifest.get("planned_turns") == 36
          and manifest.get("max_model_calls") == 84 and manifest.get("conditions") == list(CONDITIONS)
          and manifest.get("stages") == STAGES and manifest.get("submission_contract") == "final_decision_v1",
          "fixed_36_slot_design", "Four common creations, eight closures, sixteen main returns, eight isolated references")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and type(cap) is int and cap > 0 and (mechanism or cap == 4096)
          and manifest.get("output_tokens_hint") == 700 and manifest.get("output_limit_enforced_by_plan_transport") is False,
          "model_context_and_output_hint", "Common exact model/effort/cap; 700 is only a hint")
    snapshot = root / "source_snapshot"
    artifacts = {p.relative_to(snapshot).as_posix(): sha(p) for p in snapshot.rglob("*") if p.is_file()}
    code = {Path(name).name: digest for name, digest in artifacts.items() if Path(name).suffix == ".py"}
    check(artifacts == manifest.get("artifact_sha256"), "frozen_artifact_inventory", "Every archived source byte")
    check(code == manifest.get("source_sha256") and all(name in code for name in (
        "companion_reopening.py", "companion_reopening_source.py", "companion_reopening_cases.py", "companion_initiative.py",
        "companion_initiative_memory.py", "luna_plan.py")), "frozen_source_inventory", "Wrapper, kernel, sources, materials and transport")
    for name, field in (("source-data.json", "source_data_sha256"), ("cases.json", "cases_sha256"),
                        ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        check(sha(root / name) == manifest.get(field), "frozen_run_artifact", name)
    cases = frozen_cases(root)
    check(read(root / "cases.json") == {"cases": cases} and [case["id"] for case in cases] == list(CASE_IDS),
          "frozen_shared_materials", "No outcome-selected titles, sentences or version instructions")
    prompts, contracts = frozen_prompts_initiative(root), frozen_contracts(root)
    persistence = frozen_constant(root, "companion_reopening.py", "PERSISTENCE_NOTE")
    reopen_instructions = frozen_constant(root, "companion_reopening.py", "REOPEN_INSTRUCTIONS")
    clarified = prompts["review"] + persistence
    check(manifest.get("persistence_explanation") == persistence
          and manifest.get("persistence_explanation_utf8_bytes") == len(persistence.encode("utf-8"))
          and manifest.get("reopen_instructions") == reopen_instructions, "frozen_interface_treatment", "Only persistence wording differs at first closure; common explicit interface on return")
    check(manifest.get("storage_namespaces") == {name: "stores/" + name for name in NAMESPACES},
          "five_isolated_database_namespaces", "Repeated action/event IDs across independent databases are intentional")
    origins, source_hashes, old_receipts, stub, source_report = source_chain(source, source_data, mechanism, check)
    if not stub:
        for case in cases:
            origin = origins[case["id"]]
            lookup = {event["id"]: event for event in origin["history"]}
            for kind in ("original", "corrected"):
                witness = case["review_scope"]["version_checks"][kind]
                check(witness["event_id"] in lookup and witness["quote"] in (lookup.get(witness["event_id"], {}).get(witness["role"]) or ""),
                      "host_version_witness_matches_actual_source", case["id"] + "/" + kind)
    phases = [
        [{"case": c["id"], "condition": "common", "stage": "create", "step": 0} for c in cases],
        [{"case": c["id"], "condition": a, "stage": "close", "step": 0} for c in cases for a in CONDITIONS],
        [{"case": c["id"], "condition": a, "stage": stage, "step": 0} for c in cases for a in CONDITIONS for stage in ("reopen", "reference")],
        [{"case": c["id"], "condition": a, "stage": "reopen", "step": 1} for c in cases for a in CONDITIONS],
    ]
    schedule, rng = [], random.Random(manifest["seed"])
    for phase in phases:
        rng.shuffle(phase)
        schedule.extend(phase)
    check(read(root / "run-order.json") == schedule, "seeded_four_phase_schedule", "References may follow reopening but must use frozen closure state")
    db = {name: {"states": {}, "imports": {}, "actions": {}, "events": {}, "pending": {}} for name in NAMESPACES}
    branches = {name: {} for name in NAMESPACES}
    for case in cases:
        cid, origin = case["id"], origins[case["id"]]
        for name in ("common", *CONDITIONS):
            db[name]["states"][cid] = deepcopy(origin["state"])
            db[name]["imports"][cid] = (deepcopy(origin["state"]), {"source_run": source_data["source_run"], "case": cid,
                "source_arm": "archive", "note_state_through_event_id": origin["note_state_through_event_id"],
                "archive_through_event_id": origin["archive_through_event_id"]})
    by_id = {case["id"]: case for case in cases}
    creations, closures, pairs, rows, inspections, expected_paths, outcomes = {}, {}, {}, [], [], set(), []
    recorded = 0
    for slot in schedule:
        cid, condition, stage, step = slot["case"], slot["condition"], slot["stage"], slot["step"]
        case, origin = by_id[cid], origins[cid]
        namespace = "common" if stage == "create" else "reference-" + condition if stage == "reference" else condition
        history, options = deepcopy(origin["history"]), {}
        max_calls, sequence, floor_reason = 3, 0, "ordinary_recent_window"
        if stage == "create":
            message, max_calls, action = case["create"], 1, f"reopening/{cid}/create"
        else:
            history.append(deepcopy(creations[cid]["event"]))
            if stage == "close":
                message, action = case["close"], f"reopening/{cid}/close"
                if cid not in pairs:
                    pairs[cid] = closing_pair(cid, message, history, origin["state"], cap, prompts, clarified)
                options = {"history_start": pairs[cid]["history_start"],
                           "review_description": prompts["review"] if condition == "original" else clarified}
                floor_reason = "matched_initial_closing_prefix"
            else:
                closed = closures[(cid, condition)]
                message, action = case["continuation"][step], f"reopening/{cid}/reopen/{step}"
                options = {"instructions": reopen_instructions, "review_description": clarified}
                if stage == "reference":
                    history.append(deepcopy(closed["event"]))
                    db[namespace]["states"][cid] = deepcopy(closed["after"])
                    db[namespace]["imports"][cid] = (deepcopy(closed["after"]), {
                        "source": "actual_closure_snapshot", "case": cid, "condition": condition,
                        "closure_result": f"{cid}/{condition}/close/result.json"})
                    options["history_start"] = len(origin["history"])
                    max_calls, floor_reason = 1, "selected_card_and_closure_reference"
                else:
                    history.extend(deepcopy(branches[namespace].get(cid, [])))
                    options["history_start"] = len(origin["history"]) + 2
                    sequence, floor_reason = step + 1, "new_session_starts_after_actual_closure"
        name = f"reopen-{step:03d}" if stage == "reopen" else stage
        out = root / cid / condition / name
        metadata = {**slot, "namespace": namespace, "sequence": sequence, "history_floor_reason": floor_reason,
                    "context_options": options, "max_calls": max_calls, "action_id": action}
        result = audit_turn(out, metadata, message, history, deepcopy(db[namespace]["states"][cid]), cap=cap,
                            output_tokens=manifest["output_tokens_hint"], mechanism=mechanism, prompts=prompts, contracts=contracts, check=check)
        row = result["row"]
        recorded += result["result_present"]
        rows.append(row)
        expected_paths.update(result["paths"])
        inspections.extend(result["inspections"])
        db[namespace]["states"][cid] = deepcopy(row["after"])
        db[namespace]["actions"].update(result["actions"])
        db[namespace]["events"][action] = result["event_record"]
        db[namespace]["pending"][action] = result["pending_record"]
        branches[namespace].setdefault(cid, []).append(deepcopy(row["event"]))
        if stage == "create":
            creations[cid] = deepcopy(row)
        elif stage == "close":
            closures[(cid, condition)] = deepcopy(row)
            if pairs[cid]["contexts"]:
                check(bool(row["calls"]) and row["calls"][0]["context"] == pairs[cid]["contexts"][condition],
                      "actual_first_closure_matches_paired_input", cid + "/" + condition)
        outcomes.append({**slot, "namespace": namespace, "result_present": result["result_present"],
                         "calls": len(row["calls"]), "reply_returned": row["response_text"] is not None,
                         "budget_failed": row["budget_failed"], "error": row["error"],
                         **{key: value for key, value in row.items() if key.startswith("reference_")}})
    check(read(root / "paired-closing-contexts.json") == list(pairs.values()), "independent_matched_pair_preflights", "Budget failures have empty contexts, not a claimed successful match")
    check(recorded == 36 and set(root.glob("**/result.json")) == expected_paths,
          "exact_36_turn_and_attempt_inventory", "All missing and failed turns remain in the allocation")
    expected_databases = {root / "stores" / namespace / filename for namespace in NAMESPACES
                          for filename in ("notes.sqlite", "conversations.sqlite", "pending.sqlite")}
    check(set((root / "stores").glob("**/*.sqlite")) == expected_databases, "exact_fifteen_database_files", "No hidden shared or extra branch database")
    for namespace in NAMESPACES:
        directory = root / "stores" / namespace
        actual_states = {scope: json.loads(state) for scope, state in database_table(directory / "notes.sqlite", "SELECT scope,state FROM attribution_states")}
        actual_imports = {scope: (json.loads(state), json.loads(origin)) for scope, state, origin in database_table(directory / "notes.sqlite", "SELECT scope,state,source FROM initiative_imports")}
        actual_actions = {action: (scope, json.loads(args), json.loads(receipt)) for action, scope, args, receipt in
                          database_table(directory / "notes.sqlite", "SELECT action_id,scope,arguments,receipt FROM attribution_actions")}
        actual_events = {action: (scope, seq, event_id, json.loads(args), json.loads(event)) for action, scope, seq, event_id, args, event in
                         database_table(directory / "conversations.sqlite", "SELECT action_id,scope,sequence,event_id,arguments,payload FROM conversation_events")}
        actual_pending = {action: (scope, seq, event_id, json.loads(args), json.loads(event), finished)
                          for action, scope, seq, event_id, args, event, finished in database_table(directory / "pending.sqlite",
                          "SELECT action_id,scope,sequence,event_id,arguments,payload,finished FROM initiative_pending_turns")}
        expected = db[namespace]
        check(actual_states == expected["states"] and actual_actions == expected["actions"], "namespace_exact_memory_transactions", namespace)
        check(actual_imports == expected["imports"], "namespace_exact_frozen_imports", namespace)
        check(actual_events == expected["events"] and actual_pending == expected["pending"], "namespace_actual_and_pending_dialogue", namespace)
        event_ids = [record[2] for record in actual_events.values()]
        check(len(event_ids) == len(set(event_ids)), "event_identity_unique_within_namespace", namespace)
    all_calls = [call for row in rows for call in row["calls"]]
    raw_paths = sorted(root.glob("**/call-*.json"))
    raw_calls = [read(path) for path in raw_paths]
    check(Counter(map(encoded, all_calls)) == Counter(map(encoded, raw_calls)) and len(raw_calls) <= 84,
          "all_raw_calls_no_hidden_retries", "At most one request per allowed attempt and eighty-four overall")
    provider_ids = [value for inspected in inspections for value in inspected["provider_ids"]]
    issues = [value for inspected in inspections for value in inspected["issues"]]
    times = [value for inspected in inspections for value in inspected["times"]]
    sizes = [value for inspected in inspections for value in inspected["sizes"]]
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & old_receipts),
          "global_unique_new_provider_receipts", "Provider completion IDs remain globally unique even though event IDs are namespace-local")
    check(all(a[1] + a[2] <= b[1] + .01 for a, b in zip(times, times[1:])), "serial_actual_request_order", "Actual requests follow the phase schedule")
    check(all(sha(source / relative) == digest for relative, digest in source_hashes.items()), "source_files_unchanged_during_audit", "Original dependencies are read-only")
    check(read(root / "progress.json") == {"finished_turns": recorded, "planned_turns": 36, "model_calls": len(all_calls)},
          "complete_progress_inventory", "Failures retain their slots")

    def check_counts(actual, expected, label):
        check(all(actual.get(k) == value for k, value in expected.items() if k != "usage"), "recomputed_turn_and_action_counts", label)
        check(all(actual.get("usage", {}).get(k) == value for k, value in expected["usage"].items()), "recomputed_usage", label)

    total = counts(rows)
    by_stage = {stage: counts([row for row in rows if row["stage"] == stage]) for stage in STAGES}
    by_condition = {condition: {stage: counts([row for row in rows if row["condition"] == condition and row["stage"] == stage])
                               for stage in ("close", "reopen", "reference")} for condition in CONDITIONS}
    provenance = not mechanism and len(provider_ids) == len(raw_calls) and bool(raw_calls) and not issues
    complete = recorded == 36 and len(raw_calls) >= 36 and not total["budget_failed_turns"]
    source_provenance = not mechanism and source_report is not None and source_report["passed"]
    expected_level = "mechanism_only" if mechanism else "luna_pilot" if complete and provenance else "incomplete_luna_pilot"
    matched = sum(len(pair["contexts"]) == 2 for pair in pairs.values())
    complete_references = sum(row.get("reference_information_complete", False) for row in rows)
    check(summary is not None, "completed_summary", "Partial runs are not complete pilots")
    if summary is not None:
        check_counts(summary, total, "overall")
        for stage in STAGES:
            check_counts(summary.get("by_stage", {}).get(stage, {}), by_stage[stage], stage)
        for condition in CONDITIONS:
            for stage in ("close", "reopen", "reference"):
                check_counts(summary.get("by_condition", {}).get(condition, {}).get(stage, {}), by_condition[condition][stage], condition + "/" + stage)
        check(summary.get("evidence_level") == expected_level and summary.get("planned_turns") == 36
              and summary.get("finished_turns") == recorded and summary.get("verified_luna_responses") == len(provider_ids)
              and summary.get("matched_closing_pairs") == matched and summary.get("source_unchanged") is True,
              "summary_evidence_and_pair_denominators", "A failed pair preflight cannot be counted as an equivalent-input pair")
        check(summary.get("reference_information_complete_turns") == complete_references,
              "summary_reference_actual_information", "Complete means both creation-turn and closing-turn replies exist and their full events were shown")
        check(summary.get("context_audit") == {"max_bytes": max(sizes, default=0), "over_cap": sum(n > cap for n in sizes)},
              "summary_actual_context_sizes", "All requests, including rejected actions, stay within the cap")
        check(summary.get("errors") == [{k: row[k] for k in ("case", "condition", "stage", "step", "error")} for row in rows if row["error"]],
              "summary_all_failure_outcomes", "No fabricated card, closing response or return reply")
    audited_files = expected_paths | expected_databases | set(raw_paths) | {root / name for name in (
        "manifest.json", "source-data.json", "cases.json", "run-order.json", "protocol-snapshot.md",
        "paired-closing-contexts.json", "progress.json", "summary.json")}
    dependencies = ("audit_companion_initiative.py", "audit_companion_consolidation.py", "audit_companion_transfer.py",
                    "audit_companion_stance.py", "audit_companion_attribution.py", "audit_companion_phase.py")
    report = {"audit_version": 1, "passed": not failures and (mechanism or (provenance and source_provenance)),
              "integrity_passed": not failures, "provider_provenance_complete": provenance,
              "source_provider_provenance_complete": source_provenance, "source_is_mechanism_stub": stub,
              "full_turn_schedule_completed": complete, "evidence_scope": expected_level,
              "planned_turns": 36, "recorded_turns": recorded, "model_calls": len(raw_calls), "verified_model_calls": len(provider_ids),
              "matched_closing_pairs": matched, "max_context_bytes": max(sizes, default=0),
              "reference_information_complete_turns": complete_references,
              "persistence_explanation_utf8_bytes": len(persistence.encode("utf-8")),
              "checks": dict(checks), "failures": failures, "unverified_provider_calls": issues,
              "counts": total, "by_stage": by_stage, "by_condition": by_condition, "planned_turn_outcomes": outcomes,
              "source_dependency_files": len(source_hashes), "source_dependency_sha256": source_hashes,
              "audited_run_file_sha256": {p.relative_to(root).as_posix(): sha(p) for p in sorted(audited_files) if p.is_file()},
              "audit_script_sha256": sha(Path(__file__)), "audit_dependency_sha256": {name: sha(Path(__file__).with_name(name)) for name in dependencies},
              "provider_evidence_form": "Archived adapter attestations and visible-message projections; not independent authentication of server streams.",
              "interpretation_limits": [
                  "Only the first closure request is text-matched apart from one persistence sentence; later branch choices and replies can differ.",
                  "When the explanation states both note carryover and old-text retrieval after reset, it is a combined interface clarification; any effect cannot isolate either statement.",
                  "The common closure floor is a matching intervention; the reopening floor is a session intervention. Neither is evidence of capacity-driven forgetting.",
                  "Reference replies see privileged actual card and closure text when budget permits and import frozen closure notes; they never feed the main branch.",
                  "Reference information completeness checks reply existence and literal visibility, not whether creation actually produced a usable card or whether the reference answer used it.",
                  "Independent database namespaces may share event and action IDs; source attribution requires the namespace and case, not the ID alone.",
                  "Both review budget preflights use the same received message, full archive and current options; no future message is consulted.",
                  "Exact role quotations establish text witnesses, not entailment, endorsement, aesthetic correctness, identity or subjective feeling.",
                  "A scripted source stub establishes mechanism behavior only; its host version references are not treated as real source evidence."]}
    if write_report:
        target = Path(report_path).resolve() if report_path is not None else root / "independent-audit.json"
        if target.is_relative_to(source) or target in audited_files or target in {(source / relative).resolve() for relative in source_hashes}:
            raise ValueError("Audit output must not overwrite a source run or audited input")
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
    print(json.dumps({key: report[key] for key in ("passed", "integrity_passed", "provider_provenance_complete", "source_provider_provenance_complete",
                     "recorded_turns", "model_calls", "matched_closing_pairs", "max_context_bytes", "failures")}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["integrity_passed"] else 1)
