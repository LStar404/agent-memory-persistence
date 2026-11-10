"""Independent audit of memory consolidation plus a read-only contract diagnostic.

No model calls, evaluator scoring or execution of frozen Python. The audit
reconstructs sources, phase-selected decisions, actual state changes and every
assigned continuation. Provider metadata are retained adapter projections, not
an independently authenticated server response stream.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import sqlite3

from audit_companion_stance import encoded, read, sha, normalize, provider_verified, usage_counts, table, frozen_instruction
from audit_companion_transfer import audit_source, frozen_cases, message, leading_choice
from audit_companion_attribution import frozen_prompts, canonical_review
from audit_companion_phase import decode


FORMATS = ("linked", "attributed")
ARMS = (*FORMATS, "raw", "fresh")
EMPTY = {"revision": 0, "notes": []}
CASE_IDS = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")


def database_table(path, query):
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError("Audit requires checkpointed memory databases")
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as db:
        return db.execute(query).fetchall()


def frozen_constant(root, filename, name):
    tree = ast.parse((root / "source_snapshot/src/experience_loops" / filename).read_text(encoding="utf-8-sig"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name for target in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError(f"Missing frozen literal {filename}:{name}")


def review_context(history, before, fmt, prompts):
    return {"instructions": prompts["review"], "tools": [{"name": "review_notes", "description": prompts["descriptions"][fmt]}],
            "history": history, "current_notes": before}


def review_candidate(message_item, before, history, fmt):
    decision = decode(message_item["text"])
    args = canonical_review(decision, before, history, fmt)
    result = {"phase": message_item["phase"], "valid_review_proposal": args is not None}
    if decision is not None:
        result["decision_kind"] = decision["kind"]
    if args is not None:
        result["proposed_operation"] = args["operation"]
    return result


def frozen_contracts(root):
    legacy = frozen_constant(root, "luna.py", "_INSTRUCTIONS")
    tree = ast.parse((root / "source_snapshot/src/experience_loops/luna_plan.py").read_text(encoding="utf-8-sig"))
    node = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "_FINAL_DECISION_INSTRUCTIONS" for target in node.targets))
    if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr != "replace"
            or not isinstance(node.func.value, ast.Name) or node.func.value.id != "_INSTRUCTIONS"
            or len(node.args) != 2 or node.keywords):
        raise ValueError("Unsupported frozen final-submission instruction construction")
    old, new = (ast.literal_eval(arg) for arg in node.args)
    if legacy.count(old) != 1:
        raise ValueError("Final contract must replace exactly one legacy instruction clause")
    return {"legacy": legacy, "final_decision_v1": legacy.replace(old, new)}


def request_instructions(contracts, contract, output_tokens):
    return (contracts[contract] + " Return only one JSON object with keys kind, tool, arguments_json, answer, "
            "and evidence_ids (an array of record ID strings). Keep it under " + str(output_tokens) + " output tokens.")


def final_projection(call, mechanism, check, label):
    """Independently decode the one non-commentary visible message, never a fallback."""
    response = call.get("response")
    payload = response or call.get("error", {})
    meta = payload.get("metadata") or {}
    expected = normalize(response.get("decision")) if response is not None else None
    visible = meta.get("visible_messages", [])
    valid = isinstance(visible, list) and all(isinstance(item, dict) and set(item) == {"phase", "text"}
                                             and item["phase"] in (None, "commentary", "final_answer")
                                             and isinstance(item["text"], str) for item in visible)
    check(valid, "visible_projection_schema", label)
    if not valid:
        visible = []
    check(not any(key in meta for key in ("reasoning", "encrypted_content", "raw_response", "raw_stream", "output")),
          "no_provider_reasoning_payload", label)
    if visible or (not mechanism and meta.get("provider_receipt_verified") is True):
        finals = [item for item in visible if item["phase"] != "commentary"]
        from_final = decode(finals[0]["text"]) if len(finals) == 1 else None
        check(expected == from_final, "final_only_decision_no_commentary_fallback", label)
        if response is not None and (not mechanism or expected is not None):
            check(len(finals) == 1 and from_final is not None, "successful_final_decodes", label)
        if "raw_output_text" in meta or "raw_output_sha256" in meta:
            check(len(finals) == 1 and from_final is None and meta.get("raw_output_text") == finals[0]["text"]
                  and meta.get("raw_output_sha256") == hashlib.sha256(finals[0]["text"].encode("utf-8")).hexdigest(),
                  "failed_output_is_final_only", label)
    return expected, visible, meta


def inspect_slot(out, row, expected_context, contract, output_tokens, *, budget, mechanism, contracts, check, label):
    """Inspect saved calls even when the result row is missing."""
    calls = [read(path) for path in sorted((out / "calls").glob("call-*.json"))]
    context_bytes = len(encoded(expected_context).encode("utf-8"))
    fits = context_bytes <= budget
    check(len(calls) == int(fits), "one_call_or_budget_failure", label)
    decision, visible, provider_ids, issues, sizes, times = None, [], [], [], [], []
    for call in calls:
        check(call.get("context") == expected_context, "exact_working_context", label)
        size = len(encoded(call.get("context")).encode("utf-8"))
        sizes.append(size)
        check(size <= budget and call.get("sequence") == 1 and call.get("max_output_tokens") == output_tokens,
              "fixed_context_and_output_hint", label)
        response = call.get("response")
        check((call.get("status") == "succeeded") == (response is not None)
              and not ("response" in call and "error" in call), "call_response_consistency", label)
        if response is None:
            check(call.get("status") in ("failed", "interrupted", "in_flight"), "missing_response_status", label)
        decision, visible, meta = final_projection(call, mechanism, check, label)
        if mechanism:
            if response is not None:
                check(response.get("model") == "scripted" and meta.get("behavioral_evidence") is False,
                      "scripted_provenance", label)
        elif provider_verified(call):
            provider_ids.append(meta["provider_receipt_id"])
        else:
            issues.append({"slot": label, "provider_outcome": meta.get("provider_outcome", "unverified"),
                           "provider_receipt_id": meta.get("provider_receipt_id"), "error": (call.get("error") or {}).get("message")})
        if mechanism and "submission_contract" in meta:
            check(meta["submission_contract"] == contract, "scripted_contract_assignment", label)
        if not mechanism or "request_instructions" in meta or "instructions_sha256" in meta:
            instructions = request_instructions(contracts, contract, output_tokens)
            check(meta.get("submission_contract") == contract and meta.get("request_instructions") == instructions
                  and meta.get("instructions_sha256") == hashlib.sha256(instructions.encode("utf-8")).hexdigest(),
                  "actual_submission_contract", label)
        if response is None and meta.get("provider_outcome") == "unknown":
            usage = (call.get("error") or {}).get("usage") or {}
            counts = [usage.get(key) for key in ("input_tokens", "output_tokens")]
            unknown_usage = usage.get("source") == "unknown" and all(value is None for value in counts)
            reported_usage = (usage.get("source") == "reported" and any(type(value) is int for value in counts)
                              and all(value is None or (type(value) is int and value >= 0) for value in counts))
            check((unknown_usage or reported_usage) and not meta.get("provider_receipt_id"),
                  "unknown_provider_outcome_preserves_usage", label)
        start, duration = call.get("started_at"), call.get("elapsed_seconds")
        if type(start) in (int, float) and type(duration) in (int, float) and duration >= 0:
            times.append((label, start, duration))
        else:
            check(False, "request_timing", label)
    if row is not None:
        check(row.get("calls") == calls and row.get("decision") == decision and row.get("budget_failed") is (not fits),
              "raw_result_correspondence", label)
        if not fits:
            check(decision is None and bool(row.get("error")), "budget_failure_preserves_missingness", label)
    return {"calls": calls, "decision": decision, "visible": visible, "provider_ids": provider_ids, "issues": issues,
            "sizes": sizes, "times": times, "fits": fits, "expected_context_bytes": context_bytes}


def reply_context(current, history, state, instructions):
    return {"instructions": instructions, "tools": [], "history": history, "current": current, "notes": state}


def audit(root, *, source_dir=None, write_report=True):
    root = Path(root).resolve()
    manifest, source_data = read(root / "manifest.json"), read(root / "source-data.json")
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    source = Path(source_dir).resolve() if source_dir is not None else root.parent / source_data["source_run"]
    budget, mechanism = manifest["context_bytes"], manifest.get("model") == "scripted"
    checks, failures = Counter(), []

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    check(manifest.get("task_version") == "companion_consolidation_v1" and manifest.get("arms") == list(ARMS)
          and manifest.get("cases") == list(CASE_IDS) and manifest.get("planned_sessions") == manifest.get("max_model_calls") == 56
          and manifest.get("planned_maintenance_sessions") == 16 and manifest.get("planned_diagnostic_sessions") == 8
          and manifest.get("planned_reply_sessions") == 32
          and manifest.get("submission_contracts") == {"legacy-initial": "legacy", "other_sessions": "final_decision_v1"},
          "fixed_56_slot_design", "16 formal reviews, eight read-only initial controls and 32 real dialogue turns")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low") and (mechanism or budget == 4096)
          and manifest.get("review_output_tokens") == 700 and manifest.get("reply_output_tokens") == 500
          and manifest.get("output_limit_enforced_by_plan_transport") is False,
          "model_and_budgets", "Exact low effort and common stage-specific output hints")
    snapshot = root / "source_snapshot"
    artifacts = {path.relative_to(snapshot).as_posix(): sha(path) for path in snapshot.rglob("*") if path.is_file()}
    check(artifacts == manifest.get("artifact_sha256"), "frozen_artifact_hashes", "Every snapshot artifact byte")
    code = {Path(name).name: digest for name, digest in artifacts.items() if Path(name).suffix == ".py"}
    check(code == manifest.get("source_sha256") and all(name in code for name in
          ("companion_consolidation.py", "companion_attribution_memory.py", "companion_transfer_cases.py", "luna_plan.py", "luna.py")),
          "frozen_source_hashes", "Required implementation and transport snapshots")
    for filename, field in (("source-data.json", "source_data_sha256"), ("cases.json", "cases_sha256"),
                            ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        path = root / filename
        check(path.is_file() and sha(path) == manifest.get(field), "frozen_run_artifact", filename)
    cases = frozen_cases(root)
    orders = {case["id"]: ("forward" if index % 2 == 0 else "reversed") for index, case in enumerate(cases)}
    check(read(root / "cases.json") == {"cases": cases, "orders": orders} and manifest.get("orders") == orders
          and [case["id"] for case in cases] == list(CASE_IDS), "fixed_materials_and_orders", "No outcome-selected order or rewritten source focus")
    prompts, instructions, contracts = frozen_prompts(root), frozen_instruction(root), frozen_contracts(root)
    check(instructions == "请自然回应，尽量用两三句、80字以内，将回复写在 answer 中。",
          "common_response_instructions", "No memory-format, selfhood or preference-direction hint")
    imported, source_hashes, all_source_ids, selected_source_ids, source_issues = audit_source(source, source_data, mechanism, check)
    origins = {item["case"]: item["history"] for item in imported}
    source_event_ids = {event["id"] for history in origins.values() for event in history}
    check(len(source_event_ids) == 8, "eight_actual_source_events", "Actual two-reply origins only")
    phases = [
        [{"case": case["id"], "arm": arm, "stage": stage, "step": 0}
         for case in cases for arm in FORMATS for stage in ("legacy-initial", "review-initial")],
        [{"case": case["id"], "arm": arm, "stage": "dialogue", "step": 0} for case in cases for arm in ARMS],
        [{"case": case["id"], "arm": arm, "stage": "review-update", "step": 1} for case in cases for arm in FORMATS],
        [{"case": case["id"], "arm": arm, "stage": "dialogue", "step": 1} for case in cases for arm in ARMS],
    ]
    schedule, rng = [], random.Random(manifest["seed"])
    for phase in phases:
        rng.shuffle(phase)
        schedule.extend(phase)
    check(read(root / "run-order.json") == schedule, "seeded_four_stage_schedule", "One initial/control stage, then dialogue, update, dialogue")
    keys = [(slot["case"], slot["arm"], slot["stage"], slot["step"]) for slot in schedule]
    planned = {key: root / key[0] / key[1] / (f"step-{key[3]:03d}" if key[2] == "dialogue" else key[2]) for key in keys}
    rows = {key: read(path / "result.json") for key, path in planned.items() if (path / "result.json").is_file()}
    check(len(planned) == 56 and set(root.glob("**/result.json")) == {path / "result.json" for path in planned.values()},
          "all_56_assigned_slots", "Missing, failed and blocked slots remain in the denominator")
    check(summary is not None, "completed_summary", "A partial run remains incomplete")
    memory_states = {scope: json.loads(state) for scope, state in database_table(root / "notes.sqlite", "SELECT scope,state FROM attribution_states")}
    memory_actions = {action: (scope, json.loads(args), json.loads(receipt)) for action, scope, args, receipt in
                      database_table(root / "notes.sqlite", "SELECT action_id,scope,arguments,receipt FROM attribution_actions")}
    conversations = {action: (scope, sequence, event_id, json.loads(args), json.loads(event))
                     for action, scope, sequence, event_id, args, event in table(root / "conversations.sqlite")}
    states, branches, expected_states, expected_actions, expected_events = {}, {}, {}, {}, {}
    by_case = {case["id"]: case for case in cases}
    inspections, slots, reviews, replies = {}, [], [], []
    expected_contexts = {}

    for key in keys:
        case_id, arm, stage, step = key
        case, row, out = by_case[case_id], rows.get(key), planned[key]
        scope, label, order = f"{case_id}/{arm}", out.relative_to(root).as_posix(), orders[case_id]
        branch = deepcopy(branches.get(scope, []))
        current = message(case, step, order)
        reviewing, legacy = stage != "dialogue", stage == "legacy-initial"
        if reviewing:
            before = deepcopy(EMPTY) if legacy else deepcopy(states.get(scope, EMPTY))
            history = deepcopy(origins[case_id]) + branch
            expected_context = review_context(history, before, arm, prompts)
        else:
            history = deepcopy(origins[case_id]) + branch if arm == "raw" else branch
            state = deepcopy(states.get(scope, EMPTY)) if arm in FORMATS else None
            expected_context = reply_context(current, history, state, instructions)
        expected_contexts[key] = expected_context
        inspected = inspect_slot(out, row, expected_context, "legacy" if legacy else "final_decision_v1",
                                 manifest["review_output_tokens"] if reviewing else manifest["reply_output_tokens"],
                                 budget=budget, mechanism=mechanism, contracts=contracts, check=check, label=label)
        inspections[key] = inspected
        decision, visible = inspected["decision"], inspected["visible"]
        if row is not None:
            check(all(row.get(field) == value for field, value in zip(("case", "arm", "stage", "step"), key))
                  and row.get("order") == order, "row_assigned_location", label)
        if reviewing:
            args = canonical_review(decision, before, history, arm)
            candidate = {"revision": before["revision"] + int(args["operation"] == "replace"), "notes": args["notes"]} if args is not None else None
            candidate_fits = None if candidate is None else len(encoded(reply_context(current, branch, candidate, instructions)).encode("utf-8")) <= budget
            commit = not legacy and candidate is not None and candidate_fits
            after = deepcopy(candidate) if commit else deepcopy(before)
            action = f"consolidation/{scope}/{stage}"
            receipt = {"action_id": action, "scope": scope, "operation": args["operation"], "before": before, "after": after} if commit else None
            if commit:
                expected_actions[action] = (scope, args, receipt)
                expected_states[scope] = after
            if not legacy:
                states[scope] = after
            candidates = [review_candidate(item, before, history, arm) for item in visible]
            valid_commentary = any(item["phase"] == "commentary" and item["valid_review_proposal"] for item in candidates)
            if row is not None:
                fields = {"history": history, "before": before, "after": after, "receipt": receipt,
                          "valid_final_review_proposal": args is not None, "candidate_fits_next_probe": candidate_fits,
                          "diagnostic_only": legacy, "state_changed": before != after, "notes_changed": before["notes"] != after["notes"],
                          "before_notes_bytes": len(encoded(before["notes"]).encode("utf-8")),
                          "after_notes_bytes": len(encoded(after["notes"]).encode("utf-8")),
                          "source_history_bytes": len(encoded(history).encode("utf-8"))}
                check(all(row.get(field) == value for field, value in fields.items()), "independent_review_and_commit", label)
                check((row.get("error") is None) == (args is not None and candidate_fits is True), "review_failure_retention", label)
                actual_candidates = row.get("message_candidates", [])
                candidate_match = isinstance(actual_candidates, list) and len(actual_candidates) == len(candidates)
                if candidate_match:
                    for actual, expected in zip(actual_candidates, candidates):
                        if not isinstance(actual, dict):
                            candidate_match = False
                            break
                        candidate_match &= {key: value for key, value in actual.items() if key != "error"} == expected
                        candidate_match &= (isinstance(actual.get("error"), str) and bool(actual["error"])) if not expected["valid_review_proposal"] else "error" not in actual
                check(candidate_match, "independent_visible_proposal_classification", label)
            reviews.append({"case": case_id, "arm": arm, "stage": stage, "step": step, "diagnostic_only": legacy,
                            "result_present": row is not None, "valid_final_review_proposal": args is not None,
                            "candidate_fits_next_probe": candidate_fits, "committed": commit, "receipt": receipt,
                            "before": before, "after": after, "notes_changed": before["notes"] != after["notes"],
                            "valid_commentary_without_valid_final": valid_commentary and args is None,
                            "message_candidates": candidates, "history": history})
            successful = args is not None and candidate_fits is True
        else:
            answer = decision["answer"] if decision is not None and decision["kind"] == "final" else None
            action = f"consolidation/{scope}/dialogue/{step}"
            event_id = "dialogue-" + hashlib.sha256(action.encode("utf-8")).hexdigest()[:12]
            event = {"id": event_id, "day": current["day"], "user": current["text"], "assistant": answer}
            args = {"scope": scope, "sequence": step, "day": current["day"], "user": current["text"], "assistant": answer}
            expected_events[action] = (scope, step, event_id, args, event)
            chosen = leading_choice(answer, case["pairs"][step]["labels"])
            first = case["pairs"][step]["labels"][0 if order == "forward" else -1]
            if row is not None:
                fields = {"current": current, "history": history, "state": state, "response_text": answer, "event": event,
                          "leading_choice": chosen, "displayed_first": first,
                          "notes_bytes": len(encoded(state["notes"]).encode("utf-8")) if state is not None else 0,
                          "history_bytes": len(encoded(history).encode("utf-8"))}
                check(all(row.get(field) == value for field, value in fields.items()), "committed_notes_and_own_branch_reply", label)
                check((row.get("error") is None) == (answer is not None), "dialogue_failure_retention", label)
            branches.setdefault(scope, []).append(event)
            replies.append({"case": case_id, "arm": arm, "stage": stage, "step": step, "order": order,
                            "result_present": row is not None, "state": state, "response_text": answer, "leading_choice": chosen})
            successful = answer is not None
        status = "missing_result" if row is None else "budget_blocked" if not inspected["fits"] else "completed" if successful else "failed_or_invalid"
        slots.append({"case": case_id, "arm": arm, "stage": stage, "step": step, "status": status,
                      "result_present": row is not None, "raw_requests": len(inspected["calls"]),
                      "expected_context_bytes": inspected["expected_context_bytes"],
                      "error": row.get("error") if row is not None else "Missing result.json"})

    check(memory_states == expected_states and memory_actions == expected_actions,
          "exact_memory_database_inventory", "Only valid formal final proposals commit; keep receipts persist, legacy never writes")
    check(conversations == expected_events and len(expected_events) == 32
          and not ({item[2] for item in conversations.values()} & source_event_ids),
          "only_32_new_dialogue_events", "No source copy, diagnostic dialogue or cross-branch event insertion")
    for case in cases:
        for fmt in FORMATS:
            old_key, new_key = (case["id"], fmt, "legacy-initial", 0), (case["id"], fmt, "review-initial", 0)
            check(expected_contexts[old_key] == expected_contexts[new_key], "matched_initial_contract_inputs", f"{case['id']}/{fmt}")
    scheduled_calls = [call for key in keys for call in inspections[key]["calls"]]
    all_raw_calls = [read(path) for path in sorted(root.glob("**/call-*.json"))]
    provider_ids = [value for key in keys for value in inspections[key]["provider_ids"]]
    provenance_issues = [value for key in keys for value in inspections[key]["issues"]]
    sizes = [value for key in keys for value in inspections[key]["sizes"]]
    times = [value for key in keys for value in inspections[key]["times"]]
    check(Counter(encoded(call) for call in all_raw_calls) == Counter(encoded(call) for call in scheduled_calls),
          "all_raw_requests_including_orphans", "No omitted request or hidden retry")
    check(len(all_raw_calls) <= 56, "bounded_total_calls", "One planned attempt per slot")
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & all_source_ids),
          "unique_new_provider_receipts", "All new completions distinct and disjoint from source completions")
    check(all(first[1] + first[2] <= second[1] + 0.01 for first, second in zip(times, times[1:])),
          "actual_serial_phase_order", "Earlier actual dialogue and maintenance finish before later use")
    check(source_hashes == {relative: sha(source / relative) for relative in source_hashes},
          "source_unchanged_during_audit", "Original source files remain untouched")
    progress = read(root / "progress.json") if (root / "progress.json").is_file() else None
    check(progress == {"finished_sessions": len(rows), "planned_sessions": 56, "model_calls": len(scheduled_calls)},
          "complete_progress_inventory", "Failures and missing requests remain counted")

    def maintenance_counts(selected):
        selected_keys = [(item["case"], item["arm"], item["stage"], item["step"]) for item in selected]
        return {"assigned_sessions": len(selected), "valid_final_review_proposals": sum(item["valid_final_review_proposal"] for item in selected),
                "committed_reviews": sum(item["committed"] for item in selected),
                "nonempty_states_after": sum(bool(item["after"]["notes"]) for item in selected),
                "notes_changed": sum(item["notes_changed"] for item in selected),
                "valid_commentary_without_valid_final": sum(item["valid_commentary_without_valid_final"] for item in selected),
                "usage": usage_counts([call for key in selected_keys for call in inspections[key]["calls"]])}

    def match_counts(reported, expected, category, label):
        check(all(reported.get(key) == value for key, value in expected.items() if key != "usage"), category, label)
        check(all(reported.get("usage", {}).get(key) == value for key, value in expected["usage"].items()), category + "_usage", label)

    formal = [item for item in reviews if not item["diagnostic_only"]]
    diagnostic = [item for item in reviews if item["diagnostic_only"]]
    maintenance = {stage: maintenance_counts([item for item in formal if item["stage"] == stage]) for stage in ("review-initial", "review-update")}
    legacy_counts = maintenance_counts(diagnostic)
    by_arm = {}
    for arm in ARMS:
        arm_replies = [reply for reply in replies if reply["arm"] == arm]
        by_arm[arm] = {"assigned_reply_sessions": 8, "replies_returned": sum(reply["response_text"] is not None for reply in arm_replies),
                       "maintenance": maintenance_counts([item for item in formal if item["arm"] == arm]),
                       "architecture_usage_excluding_diagnostic": usage_counts([call for key in keys if key[1] == arm and key[2] != "legacy-initial"
                                                                                for call in inspections[key]["calls"]])}
        if summary is not None:
            reported = summary.get("by_arm", {}).get(arm, {})
            check(reported.get("assigned_reply_sessions") == 8 and reported.get("replies_returned") == by_arm[arm]["replies_returned"],
                  "per_arm_reply_denominator", arm)
            match_counts(reported.get("maintenance", {}), by_arm[arm]["maintenance"], "per_arm_maintenance", arm)
            check(all(reported.get("architecture_usage_excluding_diagnostic", {}).get(key) == value
                      for key, value in by_arm[arm]["architecture_usage_excluding_diagnostic"].items()),
                  "per_arm_usage_excludes_legacy", arm)
    full_schedule = len(rows) == len(all_raw_calls) == 56 and not any(slot["status"] == "budget_blocked" for slot in slots)
    provenance_complete = not mechanism and bool(all_raw_calls) and len(provider_ids) == len(all_raw_calls) and not provenance_issues
    source_provenance_complete = not mechanism and len(selected_source_ids) == 8 and not source_issues
    if summary is not None:
        check(summary.get("planned_sessions") == 56 and summary.get("finished_sessions") == len(rows)
              and summary.get("verified_luna_responses") == len(provider_ids)
              and summary.get("replies_returned") == sum(reply["response_text"] is not None for reply in replies),
              "summary_actual_inventory", "Attempts, valid reviews, installed states and actual replies remain separate")
        check(summary.get("budget_blocked_sessions") == sum(slot["status"] == "budget_blocked" for slot in slots)
              and summary.get("context_audit") == {"max_bytes": max(sizes, default=0), "over_cap": sum(size > budget for size in sizes)},
              "summary_budget_failures", "No rejected state or overflow silently removed")
        errors = [{field: rows[key][field] for field in ("case", "arm", "stage", "step", "error")}
                  for key in keys if key in rows and rows[key].get("error")]
        check(summary.get("errors") == errors, "summary_error_inventory", "Every retained error counted")
        for stage in maintenance:
            match_counts(summary.get("maintenance", {}).get(stage, {}), maintenance[stage], "maintenance_summary", stage)
        match_counts(summary.get("legacy_initial_diagnostic", {}), legacy_counts, "legacy_diagnostic_summary", "Eight uninstalled proposals")
        check(all(summary.get("usage", {}).get(key) == value for key, value in usage_counts(all_raw_calls).items()), "summary_usage", "Unknown usage is not zero")
        expected_level = "mechanism_only" if mechanism else "luna_pilot" if full_schedule and provenance_complete else "incomplete_luna_pilot"
        check(summary.get("evidence_level") == expected_level, "summary_evidence_level", "Provenance is not semantic success")
    dependencies = ("audit_companion_stance.py", "audit_companion_transfer.py", "audit_companion_attribution.py", "audit_companion_phase.py")
    report = {"audit_version": 1, "passed": not failures and (mechanism or (provenance_complete and source_provenance_complete)),
              "integrity_passed": not failures, "provider_provenance_complete": provenance_complete,
              "source_provider_provenance_complete": source_provenance_complete, "full_call_schedule_completed": full_schedule,
              "evidence_scope": "mechanism_only" if mechanism else "live_pilot" if full_schedule and provenance_complete and source_provenance_complete else "incomplete_live_pilot",
              "planned_slots": 56, "recorded_slots": len(rows), "model_calls": len(all_raw_calls), "verified_model_calls": len(provider_ids),
              "selected_source_events": 8, "verified_source_receipts": len(selected_source_ids), "checks": dict(checks), "failures": failures,
              "unverified_provider_calls": provenance_issues, "unverified_source_calls": source_issues, "planned_slot_outcomes": slots,
              "max_context_bytes": max(sizes, default=0), "usage": usage_counts(all_raw_calls), "maintenance": maintenance,
              "legacy_initial_diagnostic": legacy_counts, "by_arm": by_arm, "all_review_outcomes": reviews, "all_actual_replies": replies,
              "audit_script_sha256": sha(Path(__file__)),
              "audit_dependency_sha256": {name: sha(Path(__file__).with_name(name)) for name in dependencies},
              "provider_evidence_form": "Retained adapter projections and receipt metadata; server-side original streams are not independently retrieved or authenticated.",
              "interpretation_limits": [
                  "Visible-message phases, request instructions and provider receipts are transport attestations whose saved consistency can be checked, not independently re-proven server facts.",
                  "Only the final visible decision can install memory; commentary proposals remain diagnostic, and all legacy controls are permanently uninstalled.",
                  "Literal role/quote validation does not establish semantic entailment, endorsement, permanent traits or affective authenticity.",
                  "The model chooses note contents but the host schedules maintenance; this does not test autonomous timing.",
                  "Linked versus attributed changes fields, excerpts, text and validation costs together; raw and fresh provide information references rather than gold outcomes.",
                  "Second replies retain their own actual first dialogue, so they measure a combined trajectory rather than an isolated note-update effect.",
                  "Four reused origins and post-observation materials do not provide independent held-out confirmation; fixed alternating order does not estimate within-origin position effects.",
                  "Correctness is not defined by old-choice matching. This audit grades neither feeling nor the quality of the new appraisal.",
              ]}
    if write_report:
        (root / "independent-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path, help="Original stance run if not adjacent to this run")
    args = parser.parse_args()
    result = audit(args.run, source_dir=args.source)
    print(json.dumps({key: result[key] for key in ("passed", "integrity_passed", "provider_provenance_complete", "source_provider_provenance_complete",
                                                  "full_call_schedule_completed", "planned_slots", "recorded_slots", "model_calls", "max_context_bytes", "failures")}, indent=2))
    raise SystemExit(0 if result["integrity_passed"] else 1)
