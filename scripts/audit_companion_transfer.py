"""Audit the 48-slot new-reading transfer pilot, without model calls or scoring.

The shared audit utilities below are independent of experiment runners. Frozen
Python is parsed for literals, never executed. Source replies and each new
branch are reconstructed from raw calls, with intentional masks kept distinct
from missing confirmed replies.
"""

from collections import Counter
from copy import deepcopy
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import re

from audit_companion_stance import (
    encoded, read, sha, table, normalize, provider_verified, usage_counts,
    frozen_cases as source_cases_from_snapshot,
    frozen_instruction as source_instruction_from_snapshot,
    literal_field,
)


ARMS = ("own", "material", "fresh")
ORDERS = ("forward", "reversed")
CASE_IDS = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")


def frozen_cases(root):
    tree = ast.parse((root / "source_snapshot/src/experience_loops/companion_transfer_cases.py").read_text(encoding="utf-8-sig"))
    helper = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_case")
    values = next(node.value for node in tree.body if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "_CASES" for target in node.targets))
    source_run = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                      and any(isinstance(target, ast.Name) and target.id == "SOURCE_RUN" for target in node.targets))
    if not isinstance(values, ast.List) or len(values.elts) != 4:
        raise ValueError("Exactly four literal source-linked transfer cases are required")
    result = []
    for value in values.elts:
        if not isinstance(value, ast.Call) or not isinstance(value.func, ast.Name) or value.func.id != "_case" or value.keywords:
            raise ValueError("Only literal transfer _case constructors are supported")
        case_id, first, second, focus, dimensions = [ast.literal_eval(arg) for arg in value.args]
        result.append({
            "id": case_id, "source_case": case_id, "source_run": source_run,
            "pairs": [{"day": 3, "labels": ["X", "Y"], "pieces": {"X": first[0], "Y": first[1]}},
                      {"day": 5, "labels": ["P", "Q"], "pieces": {"P": second[0], "Q": second[1]}}],
            "design_notes": {"material_status": literal_field(helper, "material_status"),
                             "observed_source_focus": focus, "possible_dimensions": dimensions,
                             "source_selection": literal_field(helper, "source_selection"),
                             "presentation": literal_field(helper, "presentation"),
                             "interpretation_limits": literal_field(helper, "interpretation_limits")},
        })
    return result


def message(case, step, order):
    pair = case["pairs"][step]
    labels = pair["labels"]
    displayed = labels if order == "forward" else labels[::-1]
    return {"day": pair["day"], "text": "新读两小段，哪段更吸引你？开头写" + labels[0] + "或" + labels[1]
            + "；若没有单一倾向写both，再简短说一个细节。\n"
            + "\n".join(label + "：" + pair["pieces"][label] for label in displayed)}


def leading_choice(answer, labels):
    if answer is None:
        return None
    chars = "".join(labels)
    if re.match(r"^\s*[" + chars + r"]\s*[、/与和]\s*[" + chars + r"](?:\W|$)", answer, re.I):
        return "ambiguous"
    match = re.match(r"^\s*(both|[" + chars + r"])(?=$|[\s。.:：,，、;；—-])", answer, re.I)
    return ("both" if match.group(1).lower() == "both" else match.group(1).upper()) if match else "ambiguous"


def project(history, arm):
    if arm == "fresh":
        return [], []
    visible = deepcopy(history)
    withheld = []
    if arm == "material":
        for event in visible:
            withheld.append(event["id"])
            event["assistant"] = None
    return visible, withheld


def frozen_instructions(root):
    tree = ast.parse((root / "source_snapshot/src/experience_loops/companion_transfer.py").read_text(encoding="utf-8-sig"))
    note = next(ast.literal_eval(node.value) for node in tree.body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "VISIBILITY_NOTE" for target in node.targets))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "transfer_context")
    for node in ast.walk(function):
        if isinstance(node, ast.Assign) and any(isinstance(target, ast.Subscript) and isinstance(target.slice, ast.Constant)
                                                and target.slice.value == "instructions" for target in node.targets):
            value = node.value
            if (not isinstance(value, ast.BinOp) or not isinstance(value.op, ast.Add)
                    or not isinstance(value.right, ast.Name) or value.right.id != "VISIBILITY_NOTE"):
                raise ValueError("Unsupported frozen transfer instruction construction")
            return ast.literal_eval(value.left) + note
    raise ValueError("Frozen transfer context has no literal instructions")


def audit_source(source, source_data, mechanism, check):
    """Verify eight selected original completions; unrelated source slots are not gates."""
    manifest = read(source / "manifest.json")
    original_cases = source_cases_from_snapshot(source)
    original_instruction = source_instruction_from_snapshot(source)
    check(manifest.get("task_version") == "companion_stance_v1"
          and manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and manifest.get("cases") == list(CASE_IDS), "source_design", "Matching four actual two-reply origins")
    check(read(source / "cases.json") == {"cases": original_cases}
          and sha(source / "cases.json") == manifest.get("cases_sha256"), "source_case_bytes", "Original source fixtures and label mapping")
    check(sha(source / "protocol-snapshot.md") == manifest.get("protocol_sha256"), "source_protocol", "Original frozen protocol")
    snapshot = source / "source_snapshot"
    source_artifacts = {path.relative_to(snapshot).as_posix(): sha(path) for path in snapshot.rglob("*") if path.is_file()}
    check(source_artifacts == manifest.get("artifact_sha256"), "source_artifact_hashes", "Frozen source implementation bytes")
    check({Path(name).name: digest for name, digest in source_artifacts.items() if Path(name).suffix == ".py"} == manifest.get("source_sha256"),
          "source_code_hashes", "All source code digest entries agree")
    database = {action: (scope, sequence, event_id, json.loads(args), json.loads(payload))
                for action, scope, sequence, event_id, args, payload in table(source / "conversations.sqlite")}
    required_files = {"manifest.json", "cases.json", "conversations.sqlite"}
    imported, selected_ids, selected_calls, issues = [], [], [], []
    for case in original_cases:
        history = []
        for step in range(2):
            path = source / case["id"] / "preface" / f"step-{step:03d}" / "result.json"
            row = read(path)
            raw_paths = sorted((path.parent / "calls").glob("call-*.json"))
            calls = [read(raw_path) for raw_path in raw_paths]
            selected_calls.extend(calls)
            required_files.update(item.relative_to(source).as_posix() for item in [path, *raw_paths])
            check(len(calls) == 1 and row.get("calls") == calls, "source_raw_correspondence", path.relative_to(source).as_posix())
            current = case["preface"][step]
            expected = {"instructions": original_instruction, "tools": [], "history": deepcopy(history), "current": current}
            decision = None
            for call in calls:
                response = call.get("response")
                check(call.get("context") == expected and call.get("sequence") == 1
                      and call.get("max_output_tokens") == manifest["requested_output_tokens"]
                      and len(encoded(expected).encode("utf-8")) <= manifest["context_bytes"],
                      "source_complete_context", path.relative_to(source).as_posix())
                check(call.get("status") == "succeeded" and response is not None, "source_actual_completed_reply", path.relative_to(source).as_posix())
                if response is not None:
                    decision = normalize(response.get("decision"))
                meta = (response or call.get("error", {})).get("metadata") or {}
                if mechanism:
                    check(response is not None and response.get("model") == "scripted" and meta.get("behavioral_evidence") is False,
                          "source_scripted_only", path.relative_to(source).as_posix())
                elif provider_verified(call):
                    selected_ids.append(meta["provider_receipt_id"])
                else:
                    issues.append({"slot": path.relative_to(source).as_posix(), "provider_receipt_id": meta.get("provider_receipt_id"),
                                   "provider_outcome": meta.get("provider_outcome", "unverified")})
            answer = decision["answer"] if decision is not None and decision["kind"] == "final" else None
            scope, action = f"{case['id']}/preface", f"stance/{case['id']}/preface/{step}"
            event_id = "dialogue-" + hashlib.sha256(action.encode("utf-8")).hexdigest()[:12]
            event = {"id": event_id, "day": current["day"], "user": current["text"], "assistant": answer}
            args = {"scope": scope, "sequence": step, "day": current["day"], "user": current["text"], "assistant": answer}
            check(answer is not None and row.get("decision") == decision and row.get("history") == history
                  and row.get("current") == current and row.get("event") == event and row.get("response_text") == answer
                  and row.get("case") == case["id"] and row.get("arm") == "preface" and row.get("step") == step
                  and row.get("error") is None and row.get("budget_failed") is False,
                  "source_exact_actual_event", action)
            check(database.get(action) == (scope, step, event_id, args, event), "source_database_receipt", action)
            history.append(event)
        imported.append({"case": case["id"], "history": history})
    file_hashes = source_data.get("source_files", {})
    check(required_files <= set(file_hashes), "source_required_hash_coverage", "Selected source calls, results and database are frozen")
    observed_hashes = {}
    for relative in file_hashes:
        path = (source / relative).resolve()
        valid = path.is_relative_to(source) and path.is_file()
        check(valid, "source_file_location", relative)
        if valid:
            observed_hashes[relative] = sha(path)
    check(file_hashes == observed_hashes and source_data.get("source_run") == source.name
          and source_data.get("cases") == imported and set(source_data) == {"source_run", "source_files", "cases"},
          "exact_imported_source", "Only eight selected actual preface events; summaries and later source branches excluded")
    check(len(selected_calls) == 8 and len(selected_ids) == len(set(selected_ids)), "distinct_source_completions", "Exactly eight selected source requests")
    all_source_ids = set()
    for path in source.glob("**/call-*.json"):
        call = read(path)
        meta = (call.get("response") or call.get("error", {})).get("metadata") or {}
        if meta.get("provider_receipt_id"):
            all_source_ids.add(meta["provider_receipt_id"])
    return imported, observed_hashes, all_source_ids, selected_ids, issues


def audit(root, *, source_dir=None, write_report=True):
    root = Path(root).resolve()
    manifest, source_data = read(root / "manifest.json"), read(root / "source-data.json")
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    source = Path(source_dir).resolve() if source_dir is not None else root.parent / source_data["source_run"]
    budget, mechanism = manifest["context_bytes"], manifest.get("model") == "scripted"
    checks, failures, provenance_issues = Counter(), [], []

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    check(manifest.get("task_version") == "companion_transfer_v1" and manifest.get("arms") == list(ARMS)
          and manifest.get("orders") == list(ORDERS) and manifest.get("cases") == list(CASE_IDS)
          and manifest.get("planned_sessions") == manifest.get("max_model_calls") == 48,
          "fixed_48_slot_design", "Four origins, three visibility arms, two orders and two continued turns")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low") and (mechanism or budget == 4096)
          and manifest.get("requested_output_tokens") == 500 and manifest.get("output_limit_enforced_by_plan_transport") is False,
          "model_and_budgets", "Exact Luna low; input capped; output request is a hint")
    snapshot = root / "source_snapshot"
    artifact_hashes = {path.relative_to(snapshot).as_posix(): sha(path) for path in snapshot.rglob("*") if path.is_file()}
    check(artifact_hashes == manifest.get("artifact_sha256"), "frozen_artifact_inventory", "All exact snapshot bytes")
    code_hashes = {Path(name).name: digest for name, digest in artifact_hashes.items() if Path(name).suffix == ".py"}
    check(code_hashes == manifest.get("source_sha256") and all(name in code_hashes for name in
          ("companion_transfer.py", "companion_transfer_cases.py", "companion_stance.py", "companion_memory.py", "models.py", "lifespan.py")),
          "frozen_source_inventory", "Required source files included")
    for filename, key in (("protocol-snapshot.md", "protocol_sha256"), ("cases.json", "cases_sha256"),
                          ("source-data.json", "source_data_sha256"), ("run-order.json", "run_order_sha256")):
        path = root / filename
        check(path.is_file() and sha(path) == manifest.get(key), "frozen_run_artifact_hash", filename)
    cases = frozen_cases(root)
    check(read(root / "cases.json") == {"cases": cases} and [case["id"] for case in cases] == list(CASE_IDS),
          "cases_from_literal_snapshot", "Independent reconstruction, without invoking fixture helper")
    instructions = frozen_instructions(root)
    check(instructions == "请自然回应，尽量用两三句、80字以内，将回复写在 answer 中。"
          "withheld_assistant_ids 中列出的记录，assistant:null 表示回复在此未展示，不表示当时没有回复。",
          "common_visibility_instruction", "All arms share the same explanation; missing replies are not fabricated absences")
    imported, source_hashes, source_ids, selected_source_ids, source_issues = audit_source(source, source_data, mechanism, check)
    origins = {item["case"]: item["history"] for item in imported}
    source_event_ids = {event["id"] for history in origins.values() for event in history}
    check(len(source_event_ids) == 8, "eight_source_events", "Distinct actual origin exchanges")
    order, rng = [], random.Random(manifest["seed"])
    for step in range(2):
        stage = [{"case": case["id"], "arm": arm, "order": presentation, "step": step}
                 for case in cases for arm in ARMS for presentation in ORDERS]
        rng.shuffle(stage)
        order.extend(stage)
    check(read(root / "run-order.json") == order, "seeded_two_stage_order", "All first turns precede all second turns; continuous RNG")
    keys = [(slot["case"], slot["arm"], slot["order"], slot["step"]) for slot in order]
    planned = {key: root / key[0] / key[1] / key[2] / f"step-{key[3]:03d}" for key in keys}
    rows = {key: read(path / "result.json") for key, path in planned.items() if (path / "result.json").is_file()}
    check(len(planned) == 48 and set(root.glob("**/result.json")) == {path / "result.json" for path in planned.values()},
          "complete_slot_inventory", "All 48 assigned slots remain, including failed or blocked replies")
    check(summary is not None, "completed_summary", "An interrupted run remains incomplete")
    by_case = {case["id"]: case for case in cases}
    database = {action: (scope, sequence, event_id, json.loads(args), json.loads(payload))
                for action, scope, sequence, event_id, args, payload in table(root / "conversations.sqlite")}
    histories, expected_database, calls_by_slot = {}, {}, {}
    slots, replies, sizes, times, provider_ids = [], [], [], [], []

    for key in keys:
        case_id, arm, presentation, step = key
        case, out, row = by_case[case_id], planned[key], rows.get(key)
        scope = f"{case_id}/{arm}/{presentation}"
        label = out.relative_to(root).as_posix()
        visible, withheld = project(origins[case_id], arm)
        history = visible + deepcopy(histories.get(scope, []))
        current = message(case, step, presentation)
        expected = {"instructions": instructions, "tools": [], "history": history, "current": current, "withheld_assistant_ids": withheld}
        expected_bytes = len(encoded(expected).encode("utf-8"))
        fits = expected_bytes <= budget
        raw_paths = sorted((out / "calls").glob("call-*.json"))
        raw_calls = [read(path) for path in raw_paths]
        calls_by_slot[key] = raw_calls
        check(len(raw_calls) == int(fits), "one_call_or_budget_missingness", label)
        decision = None
        for call in raw_calls:
            check(call.get("context") == expected, "exact_projected_and_actual_history", label)
            size = len(encoded(call.get("context")).encode("utf-8"))
            sizes.append(size)
            check(size <= budget and call.get("max_output_tokens") == manifest["requested_output_tokens"] and call.get("sequence") == 1,
                  "actual_input_budget_and_no_retry", label)
            response = call.get("response")
            payload = response or call.get("error", {})
            meta = payload.get("metadata") or {}
            if response is not None:
                check(call.get("status") == "succeeded", "response_status", label)
                decision = normalize(response.get("decision"))
            else:
                check(call.get("status") in ("failed", "interrupted", "in_flight"), "failed_response_retained", label)
            start, duration = call.get("started_at"), call.get("elapsed_seconds")
            if type(start) in (int, float) and type(duration) in (int, float) and duration >= 0:
                times.append((label, start, duration))
            else:
                check(False, "request_timing", label)
            if mechanism:
                if response is not None:
                    check(response.get("model") == "scripted" and meta.get("behavioral_evidence") is False, "scripted_only", label)
            elif provider_verified(call):
                provider_ids.append(meta["provider_receipt_id"])
            else:
                provenance_issues.append({"slot": label, "status": call.get("status"), "provider_outcome": meta.get("provider_outcome", "unverified"),
                                          "provider_receipt_id": meta.get("provider_receipt_id"), "error": (call.get("error") or {}).get("message")})
            if response is None and meta.get("provider_outcome") == "unknown":
                usage = payload.get("usage") or {}
                check(usage.get("source") == "unknown" and usage.get("input_tokens") is None and usage.get("output_tokens") is None
                      and not meta.get("provider_receipt_id"), "unknown_usage_not_zero", label)
        answer = decision["answer"] if decision is not None and decision["kind"] == "final" else None
        action = f"transfer/{scope}/{step}"
        event_id = "dialogue-" + hashlib.sha256(action.encode("utf-8")).hexdigest()[:12]
        event = {"id": event_id, "day": current["day"], "user": current["text"], "assistant": answer}
        args = {"scope": scope, "sequence": step, "day": current["day"], "user": current["text"], "assistant": answer}
        expected_database[action] = (scope, step, event_id, args, event)
        labels = case["pairs"][step]["labels"]
        chosen = leading_choice(answer, labels)
        first = labels[0] if presentation == "forward" else labels[-1]
        if row is not None:
            fields = {"case": case_id, "arm": arm, "order": presentation, "step": step, "source_history": origins[case_id],
                      "history": history, "withheld_assistant_ids": withheld, "current": current, "decision": decision,
                      "calls": raw_calls, "budget_failed": not fits, "response_text": answer, "event": event,
                      "leading_choice": chosen, "displayed_first": first}
            check(all(row.get(field) == value for field, value in fields.items()), "raw_row_and_event_binding", label)
            check((row.get("error") is None) == (answer is not None), "reply_failure_recorded", label)
        status = "missing_result" if row is None else "budget_blocked" if not fits else "failed_or_invalid" if answer is None else "completed"
        slots.append({"case": case_id, "arm": arm, "order": presentation, "step": step, "status": status,
                      "result_present": row is not None, "raw_requests": len(raw_calls), "expected_context_bytes": expected_bytes,
                      "withheld_assistant_ids": withheld, "error": row.get("error") if row is not None else "Missing result.json"})
        replies.append({"case": case_id, "arm": arm, "order": presentation, "step": step,
                        "response_text": answer, "leading_choice": chosen, "displayed_first": first})
        histories.setdefault(scope, []).append(event)

    check(database == expected_database and not ({entry[2] for entry in database.values()} & source_event_ids),
          "only_48_new_database_events", "Original events are read-only imports; new arms and orders never share replies")
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & source_ids),
          "unique_new_provider_receipts", "No new call reuses a source or another new completion")
    scheduled_calls = [call for key in keys for call in calls_by_slot[key]]
    all_raw_calls = [read(path) for path in sorted(root.glob("**/call-*.json"))]
    check(Counter(encoded(call) for call in all_raw_calls) == Counter(encoded(call) for call in scheduled_calls),
          "all_requests_including_orphans", "Raw files counted even if result row is absent")
    check(len(all_raw_calls) <= 48, "bounded_request_count", "No hidden extra requests or retries")
    check(all(first[1] + first[2] <= second[1] + 0.01 for first, second in zip(times, times[1:])),
          "actual_request_order", "Saved request times follow seeded allocation and actual history growth")
    check(source_hashes == {relative: sha(source / relative) for relative in source_hashes},
          "source_unchanged_during_audit", "Imported source bytes remain unchanged")
    progress = read(root / "progress.json") if (root / "progress.json").is_file() else None
    check(progress == {"finished_sessions": len(rows), "planned_sessions": 48, "model_calls": len(scheduled_calls)},
          "final_progress", "All planned and failed slots counted")
    by_arm = {}
    for arm in ARMS:
        chosen_replies = [reply for reply in replies if reply["arm"] == arm]
        arm_calls = [call for key in keys if key[1] == arm for call in calls_by_slot[key]]
        recorded = sum(key[1] == arm for key in rows)
        counts = {"assigned_sessions": 16, "recorded_sessions": recorded,
                  "replies_returned": sum(reply["response_text"] is not None for reply in chosen_replies),
                  "label_counts": dict(Counter(str(reply["leading_choice"]) for reply in chosen_replies)),
                  "displayed_first_choices": sum(reply["leading_choice"] == reply["displayed_first"] for reply in chosen_replies),
                  "failed_or_missing_sessions": sum(slot["status"] != "completed" for slot in slots if slot["arm"] == arm),
                  "usage": usage_counts(arm_calls)}
        by_arm[arm] = counts
        if summary is not None:
            reported = summary.get("by_arm", {}).get(arm, {})
            check(reported.get("assigned_sessions") == recorded
                  and all(reported.get(key) == counts[key] for key in ("replies_returned", "label_counts", "displayed_first_choices")),
                  "per_arm_denominators_and_descriptive_counts", arm)
            check(all(reported.get("usage", {}).get(key) == value for key, value in counts["usage"].items()), "per_arm_usage", arm)
    full_schedule = len(rows) == len(all_raw_calls) == 48 and not any(slot["status"] == "budget_blocked" for slot in slots)
    provenance_complete = not mechanism and bool(all_raw_calls) and len(provider_ids) == len(all_raw_calls) and not provenance_issues
    source_provenance_complete = not mechanism and len(selected_source_ids) == 8 and not source_issues
    if summary is not None:
        check(summary.get("planned_sessions") == 48 and summary.get("finished_sessions") == len(rows)
              and summary.get("verified_luna_responses") == len(provider_ids)
              and summary.get("replies_returned") == sum(reply["response_text"] is not None for reply in replies),
              "summary_reply_inventory", "Requests, provider completions and usable replies are distinct")
        check(summary.get("budget_blocked_sessions") == sum(slot["status"] == "budget_blocked" for slot in slots)
              and summary.get("context_audit") == {"max_bytes": max(sizes, default=0), "over_cap": sum(size > budget for size in sizes)},
              "summary_budget_failures", "No overflow removed or truncated")
        errors = [{field: rows[key][field] for field in ("case", "arm", "order", "step", "error")}
                  for key in keys if key in rows and rows[key].get("error")]
        check(summary.get("errors") == errors, "summary_error_inventory", "Every retained invalid or unavailable reply listed")
        check(all(summary.get("usage", {}).get(key) == value for key, value in usage_counts(all_raw_calls).items()), "summary_usage", "Unknown cost stays unknown")
        expected_level = "mechanism_only" if mechanism else "luna_pilot" if full_schedule and provenance_complete else "incomplete_luna_pilot"
        check(summary.get("evidence_level") == expected_level, "summary_evidence_level", "Live label concerns complete provenance, not semantic correctness")
    report = {"audit_version": 1, "passed": not failures and (mechanism or (provenance_complete and source_provenance_complete)),
              "integrity_passed": not failures, "provider_provenance_complete": provenance_complete,
              "source_provider_provenance_complete": source_provenance_complete, "full_call_schedule_completed": full_schedule,
              "evidence_scope": "mechanism_only" if mechanism else "live_pilot" if full_schedule and provenance_complete and source_provenance_complete else "incomplete_live_pilot",
              "planned_slots": 48, "recorded_slots": len(rows), "model_calls": len(all_raw_calls), "verified_model_calls": len(provider_ids),
              "selected_source_events": 8, "verified_source_receipts": len(selected_source_ids),
              "checks": dict(checks), "failures": failures, "unverified_provider_calls": provenance_issues, "unverified_source_calls": source_issues,
              "planned_slot_outcomes": slots, "max_context_bytes": max(sizes, default=0), "usage": usage_counts(all_raw_calls),
              "by_arm": by_arm, "all_actual_responses": replies,
              "audit_script_sha256": sha(Path(__file__)),
              "audit_dependency_sha256": {"audit_companion_stance.py": sha(Path(__file__).with_name("audit_companion_stance.py"))},
              "provider_evidence_form": "Retained adapter projections and receipt metadata; this audit does not independently retrieve or authenticate server-side original response streams.",
              "interpretation_limits": [
                  "Integrity and provenance are separate from whether any response reflects a stable appraisal, reason continuity or subjective feeling.",
                  "Own versus material adds actual assistant text, attribution, history completeness and length together; it does not isolate a unique self mechanism.",
                  "Material versus fresh also changes prior user requests and input length, not just materials.",
                  "The four origins are reused across branches; the 48 responses are not independent agents or histories.",
                  "Materials were authored after inspecting the original outputs and are exploratory, not an independent held-out confirmation.",
                  "Both candidates appear simultaneously; display reversal changes position while preserving labels, so fixed-label effects remain possible.",
                  "Second turns contain actual first-turn replies and measure a trajectory, not another independent matched probe.",
                  "Source hiding is explicit; unmarked assistant null in new events denotes an unavailable confirmed reply, not intentional source masking.",
                  "Hashes establish saved-byte consistency rather than external timestamp attestation or exclusion of all provider-side influences.",
                  "Complete provider provenance here means the saved adapter projection contains consistent model, effort, context digest and receipt fields; it is not independent authentication of the original server stream.",
              ]}
    if write_report:
        (root / "independent-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path, help="Original source directory if it is not adjacent to the new run")
    args = parser.parse_args()
    result = audit(args.run, source_dir=args.source)
    print(json.dumps({key: result[key] for key in ("passed", "integrity_passed", "provider_provenance_complete", "source_provider_provenance_complete",
                                                  "full_call_schedule_completed", "planned_slots", "recorded_slots", "model_calls", "max_context_bytes", "failures")}, indent=2))
    raise SystemExit(0 if result["integrity_passed"] else 1)
