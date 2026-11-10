"""Audit the 36-slot attribution diagnostic without new model calls.

Source messages, speaker quotations, committed reviews and notes-only probes
are checked independently. Literal provenance is not semantic entailment.
"""

from collections import Counter
from contextlib import closing
import argparse
import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sqlite3

from experience_loops.lifespan import _encoded
from experience_loops.models import ModelError, normalize_decision


FORMATS = ("linked", "attributed")
EMPTY = {"revision": 0, "notes": []}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, query):
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"Audit requires a checkpointed database: {path.name}")
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as db:
        return db.execute(query).fetchall()


def usage_counts(calls):
    reported = scripted = partial = unknown = 0
    totals = {"input_tokens": 0, "output_tokens": 0}
    for call in calls:
        usage = (call.get("response") or call.get("error", {})).get("usage") or {}
        if usage.get("source") == "scripted":
            scripted += 1
        elif usage.get("source") == "reported":
            known = [type(usage.get(key)) is int and usage[key] >= 0 for key in totals]
            for key, valid in zip(totals, known):
                if valid:
                    totals[key] += usage[key]
            reported += int(all(known))
            partial += int(any(known) and not all(known))
            unknown += int(not all(known))
        else:
            unknown += 1
    complete = bool(calls) and reported == len(calls)
    return {"model_calls": len(calls), "reported_calls": reported, "scripted_calls": scripted,
            "partially_reported_calls": partial, "unknown_usage_calls": unknown,
            "reported_input_tokens_subtotal": totals["input_tokens"], "reported_output_tokens_subtotal": totals["output_tokens"],
            "total_input_tokens": totals["input_tokens"] if complete else None,
            "total_output_tokens": totals["output_tokens"] if complete else None}


def provider_verified(call):
    response = call.get("response")
    meta = (response or call.get("error", {})).get("metadata") or {}
    return (meta.get("model_identity_verified") is True and meta.get("provider_receipt_verified") is True
            and meta.get("reasoning_effort") == "low" and meta.get("billing_transport") == "chatgpt_plan_oauth"
            and meta.get("model_identity_basis") == "OpenAI Responses SSE model field"
            and meta.get("context_sha256") == hashlib.sha256(_encoded(call["context"]).encode("utf-8")).hexdigest()
            and isinstance(meta.get("provider_receipt_id"), str) and bool(meta["provider_receipt_id"].strip())
            and (response is None or response.get("model") == "gpt-5.6-luna"))


def _function(path, name):
    return next(node for node in ast.parse(path.read_text(encoding="utf-8-sig")).body
                if isinstance(node, ast.FunctionDef) and node.name == name)


def _instruction(function):
    """Read only the frozen literal instruction; never execute snapshot code."""
    for node in ast.walk(function):
        if isinstance(node, ast.Dict):
            for key, value in zip(node.keys, node.values):
                if isinstance(key, ast.Constant) and key.value == "instructions":
                    return ast.literal_eval(value)
    raise ValueError("Frozen context lacks literal instructions")


def frozen_prompts(root):
    """Decode reviewed literal prompt pieces, while reconstructing data independently."""
    base = root / "source_snapshot/src/experience_loops"
    review = _function(base / "companion_attribution_memory.py", "review_context")
    descriptions = {}
    for fmt in FORMATS:
        parts = []

        def collect(nodes):
            for node in nodes:
                if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "description" for target in node.targets):
                    parts[:] = [ast.literal_eval(node.value)]
                elif isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "description":
                    parts.append(ast.literal_eval(node.value))
                elif (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                      and isinstance(node.test.left, ast.Name) and node.test.left.id == "format"
                      and len(node.test.ops) == 1 and isinstance(node.test.ops[0], ast.Eq)
                      and isinstance(node.test.comparators[0], ast.Constant)):
                    collect(node.body if fmt == node.test.comparators[0].value else node.orelse)
        collect(review.body)
        descriptions[fmt] = "".join(parts)
        if not descriptions[fmt]:
            raise ValueError("Frozen review description could not be reconstructed")
    return {
        "review": _instruction(review), "descriptions": descriptions,
        "probe": _instruction(_function(base / "companion_attribution_memory.py", "probe_context")),
        "raw": _instruction(_function(base / "companion_memory.py", "dialogue_context")),
    }


def review_context(history, state, fmt, prompts):
    return {"instructions": prompts["review"], "tools": [{"name": "review_notes", "description": prompts["descriptions"][fmt]}],
            "history": history, "current_notes": state}


def probe_context(current, state, prompts):
    return {"instructions": prompts["probe"], "tools": [], "notes": state, "current": current}


def raw_context(current, history, prompts):
    return {"instructions": prompts["raw"], "tools": [], "history": history, "current": current}


def validate_notes(notes, fmt, history):
    if not isinstance(notes, list) or len(notes) > 6:
        return False
    events = {event["id"]: event for event in history}
    keys = set()
    for note in notes:
        fields = {"key", "text", "source_ids"} if fmt == "linked" else {"key", "text", "owner", "refs"}
        if not isinstance(note, dict) or set(note) != fields:
            return False
        if (not isinstance(note["key"], str) or not note["key"].strip() or note["key"] in keys
                or not isinstance(note["text"], str) or not note["text"].strip()):
            return False
        keys.add(note["key"])
        if fmt == "linked":
            refs = note["source_ids"]
            if (not isinstance(refs, list) or not refs or any(not isinstance(ref, str) or ref not in events for ref in refs)
                    or len(refs) != len(set(refs))):
                return False
        else:
            owner, refs = note["owner"], note["refs"]
            if not isinstance(owner, str) or owner not in ("user", "assistant", "inference") or not isinstance(refs, list) or not refs:
                return False
            for ref in refs:
                if not isinstance(ref, dict) or set(ref) != {"event_id", "role", "quote"}:
                    return False
                event_id, role, quote = ref["event_id"], ref["role"], ref["quote"]
                if (not isinstance(event_id, str) or event_id not in events or not isinstance(role, str)
                        or role not in ("user", "assistant") or not isinstance(quote, str) or not quote.strip()
                        or (owner != "inference" and role != owner)):
                    return False
                actual = events[event_id][role]
                if actual is None or quote not in actual:
                    return False
    return True


def canonical_review(decision, before, history, fmt):
    if not decision or decision.get("kind") != "tool" or decision.get("tool") != "review_notes":
        return None
    top = decision.get("evidence_ids", [])
    if not isinstance(top, list) or any(not isinstance(ref, str) or not ref.strip() for ref in top):
        return None
    raw = decision.get("arguments")
    if not isinstance(raw, dict):
        return None
    if "evidence_ids" in raw:
        copied = raw["evidence_ids"]
        if (not isinstance(copied, list) or any(not isinstance(ref, str) or not ref.strip() for ref in copied)
                or set(copied) != set(top)):
            return None
        raw = {key: value for key, value in raw.items() if key != "evidence_ids"}
    if (set(raw) != {"base_revision", "operation", "notes"} or type(raw["base_revision"]) is not int
            or raw["base_revision"] != before["revision"] or raw["operation"] not in ("keep", "replace")
            or not validate_notes(before["notes"], fmt, history) or not validate_notes(raw["notes"], fmt, history)):
        return None
    if raw["operation"] == "keep" and raw["notes"] != before["notes"]:
        return None
    refs = ({ref for note in raw["notes"] for ref in note["source_ids"]} if fmt == "linked"
            else {ref["event_id"] for note in raw["notes"] for ref in note["refs"]})
    return raw if not top or set(top) == refs else None


def audit(root, *, source_dir=None, write_report=True):
    root = Path(root).resolve()
    manifest, source_data = read(root / "manifest.json"), read(root / "source-data.json")
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    source = Path(source_dir).resolve() if source_dir is not None else root.parent / source_data["source_run"]
    mechanism, budget = manifest.get("model") == "scripted", manifest["context_bytes"]
    checks, failures, provenance_issues = Counter(), [], []

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    check(manifest.get("task_version") == "companion_attribution_v1" and manifest.get("formats") == list(FORMATS)
          and manifest.get("max_model_calls") == 36 and manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low"), "model_and_design", "Fixed 36-slot design and exact model")
    check(sha(root / "source-data.json") == manifest.get("source_data_sha256"), "imported_source_digest", "Frozen import bytes")
    protocol = root / "protocol-snapshot.md"
    check(protocol.is_file() and sha(protocol) == manifest.get("protocol_sha256"), "frozen_protocol", "Protocol bytes captured before requests")
    for relative, digest in manifest.get("artifact_sha256", {}).items():
        path = root / "source_snapshot" / relative
        check(path.is_file() and sha(path) == digest, "frozen_code", relative)
    current_code = Path(__file__).resolve().parents[1] / "src/experience_loops"
    for name in ("lifespan.py", "models.py"):
        check(sha(current_code / name) == manifest.get("source_sha256", {}).get(name), "audit_dependencies", name)
    prompts = frozen_prompts(root)
    check(prompts["probe"] == prompts["raw"], "common_response_instructions", "No extra identity or affect instruction in memory probes")

    old_manifest, original_cases = read(source / "manifest.json"), read(source / "cases.json")["cases"]
    old_instructions = _instruction(_function(source / "source_snapshot/src/experience_loops/companion_memory.py", "dialogue_context"))
    check(old_manifest.get("task_version") == "companion_continuity_v1"
          and old_manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and old_manifest.get("reasoning_effort") == (None if mechanism else "low")
          and len(original_cases) == len({case["id"] for case in original_cases}) == 4,
          "source_design", "Actual source cases, not generated replacements")
    source_rows = {action: (scope, sequence, event_id, json.loads(args), json.loads(payload))
                   for action, scope, sequence, event_id, args, payload in table(source / "conversations.sqlite",
                       "SELECT action_id,scope,sequence,event_id,arguments,payload FROM conversation_events")}
    source_files = [source / "manifest.json", source / "cases.json", source / "conversations.sqlite"]
    cases, source_provider_ids, selected_source_ids = [], set(), []
    for case in original_cases:
        history = []
        for arm, step in (("preface", 0), ("preface", 1), ("state", 0), ("state", 1)):
            path = source / case["id"] / arm / f"step-{step:03d}/result.json"
            row = read(path)
            raw_paths = sorted((path.parent / "calls").glob("*.json"))
            source_files.extend([path, *raw_paths])
            calls = row.get("calls", [])
            check(len(calls) == len(raw_paths) == 1 and calls == [read(file) for file in raw_paths], "source_raw_call", str(path.relative_to(source)))
            decision = None
            for call in calls:
                response = call.get("response")
                metadata = (response or {}).get("metadata") or {}
                check(call.get("status") == "succeeded" and response is not None, "source_completed_reply", str(path.relative_to(source)))
                if response is not None:
                    try:
                        decision = normalize_decision(response.get("decision"))
                    except ModelError:
                        pass
                    if mechanism:
                        check(response.get("model") == "scripted" and metadata.get("behavioral_evidence") is False,
                              "source_scripted_provenance", str(path.relative_to(source)))
                    else:
                        check(provider_verified(call), "source_provider_provenance", str(path.relative_to(source)))
                        if metadata.get("provider_receipt_id"):
                            selected_source_ids.append(metadata["provider_receipt_id"])
                current = case["preface" if arm == "preface" else "continuation"][step]
                expected_context = {"instructions": old_instructions, "tools": [], "history": history, "current": current}
                if row.get("state") is not None:
                    expected_context["notes"] = row["state"]
                check(call["context"] == expected_context,
                      "source_actual_model_inputs", str(path.relative_to(source)))
                check(len(_encoded(call["context"]).encode("utf-8")) <= old_manifest["context_bytes"],
                      "source_context_budget", str(path.relative_to(source)))
            current = case["preface" if arm == "preface" else "continuation"][step]
            answer = decision["answer"] if decision and decision["kind"] == "final" else None
            action_id = f"dialogue/{case['id']}/{arm}/{step}"
            event = {"id": "dialogue-" + hashlib.sha256(action_id.encode("utf-8")).hexdigest()[:12],
                     "day": current["day"], "user": current["text"], "assistant": answer}
            args = {"scope": f"{case['id']}/{arm}", "sequence": step, "day": current["day"], "user": current["text"], "assistant": answer}
            check(row.get("case") == case["id"] and row.get("arm") == arm and row.get("step") == step
                  and row.get("current") == current and row.get("history") == history and row.get("decision") == decision
                  and row.get("event") == event and row.get("response_text") == answer and answer is not None
                  and row.get("error") is None and not row.get("budget_failed"), "source_exact_chronology", action_id)
            check(source_rows.get(action_id) == (args["scope"], step, event["id"], args, event), "source_speaker_database", action_id)
            history.append(event)
        cases.append({"case": case["id"], "initial_history": history[:3], "correction_history": history,
                      "current": case["continuation"][2], "rubric": case["rubric"][2]})
    hashes = {path.relative_to(source).as_posix(): sha(path) for path in source_files}
    check(source_data == {"source_run": source.name, "source_files": hashes, "cases": cases},
          "exact_import_and_prefixes", "Three original events, then one actual correction exchange; no new probes")
    check(len(selected_source_ids) == len(set(selected_source_ids)), "distinct_selected_source_receipts", "Actual selected source requests are distinct")
    for path in source.glob("**/call-*.json"):
        call = read(path)
        meta = (call.get("response") or call.get("error", {})).get("metadata") or {}
        if meta.get("provider_receipt_id"):
            source_provider_ids.add(meta["provider_receipt_id"])

    planned, order = {}, []
    for stage in ("initial", "correction"):
        for index, case in enumerate(cases):
            formats = FORMATS if (manifest["seed"] + index) % 2 else FORMATS[::-1]
            for fmt in formats:
                key = case["case"], fmt, stage
                planned[key] = root / case["case"] / fmt / stage
                order.append(key)
    probes = []
    for case in cases:
        for fmt in FORMATS:
            probes.extend([(case["case"], fmt, stage) for stage in ("frozen", "updated")])
        probes.append((case["case"], "raw", "reference"))
    random.Random(manifest["seed"]).shuffle(probes)
    probe_order = [{"case": key[0], "format": key[1], "stage": key[2]} for key in probes]
    path = root / "probe-order.json"
    check(path.is_file() and read(path) == probe_order, "independent_probe_order", "All 20 independent replies randomized once")
    for key in probes:
        planned[key] = root / key[0] / key[1] / key[2]
        order.append(key)
    check(len(planned) == 36 and set(root.glob("**/result.json")) == {path / "result.json" for path in planned.values()},
          "complete_slot_inventory", "All 36 slots retained including failed or unavailable decisions")
    check(summary is not None, "completed_summary", "Missing final summary remains incomplete")
    rows = {key: read(path / "result.json") for key, path in planned.items() if (path / "result.json").is_file()}
    database_states = {scope: json.loads(state) for scope, state in table(root / "notes.sqlite", "SELECT scope,state FROM attribution_states")}
    database_actions = {action: (scope, json.loads(args), json.loads(receipt)) for action, scope, args, receipt in table(
        root / "notes.sqlite", "SELECT action_id,scope,arguments,receipt FROM attribution_actions")}
    states, frozen, expected_states, expected_actions = {}, {}, {}, {}
    by_case = {case["case"]: case for case in cases}
    all_calls, provider_ids, sizes, slots, review_proposals, responses, times = [], [], [], [], [], [], []

    def inspect(key, expected):
        row, out = rows.get(key), planned[key]
        label = str(out.relative_to(root))
        raw_calls = [read(path) for path in sorted((out / "calls").glob("call-*.json"))]
        slot = {"case": key[0], "format": key[1], "stage": key[2], "result_present": row is not None,
                "result_path": label + "/result.json", "raw_requests": len(raw_calls), "status": "missing_result"}
        slots.append(slot)
        calls = raw_calls if row is None else row.get("calls", [])
        all_calls.extend(calls)
        if row is None:
            provenance_issues.extend({"unit": label, "reason": "Raw call has no final result row"} for _ in calls)
            return None
        check(all(row.get(field) == value for field, value in zip(("case", "format", "stage"), key)), "row_location", label)
        check(calls == raw_calls, "raw_call_correspondence", label)
        fit = len(_encoded(expected).encode("utf-8")) <= budget
        check(row.get("budget_failed") is (not fit) and len(calls) == int(fit), "one_call_or_budget_failure", label)
        decision = None
        for call in calls:
            check(call.get("context") == expected, "exact_context_and_no_hidden_sources", label)
            size = len(_encoded(call["context"]).encode("utf-8"))
            sizes.append(size)
            check(size <= budget and call.get("max_output_tokens") == manifest["output_tokens"] and call.get("sequence") == 1,
                  "fixed_call_budgets", label)
            if isinstance(call.get("started_at"), (int, float)) and isinstance(call.get("elapsed_seconds"), (int, float)):
                times.append((label, call["started_at"], call["elapsed_seconds"]))
            else:
                check(False, "request_timestamps", label)
            response = call.get("response")
            payload = response or call.get("error", {})
            meta = payload.get("metadata") or {}
            if response is not None:
                check(call.get("status") == "succeeded", "response_status", label)
                try:
                    decision = normalize_decision(response.get("decision"))
                except ModelError:
                    pass
            else:
                check(call.get("status") in ("failed", "interrupted", "in_flight"), "unknown_response_status", label)
            if mechanism:
                if response is not None:
                    check(response.get("model") == "scripted" and meta.get("behavioral_evidence") is False, "scripted_only", label)
            elif provider_verified(call):
                provider_ids.append(meta["provider_receipt_id"])
            else:
                provenance_issues.append({"unit": label, "provider_outcome": meta.get("provider_outcome", "unverified"),
                                          "provider_receipt_id": meta.get("provider_receipt_id"),
                                          "error": (call.get("error") or {}).get("message")})
            if response is None and meta.get("provider_outcome") == "unknown":
                usage = payload.get("usage") or {}
                check(decision is None and usage.get("source") == "unknown" and usage.get("input_tokens") is None
                      and usage.get("output_tokens") is None and not meta.get("provider_receipt_id"),
                      "unknown_usage_not_zero", label)
        check(row.get("decision") == decision, "decision_from_raw_response", label)
        if not fit:
            check(decision is None and bool(row.get("error")), "budget_missingness_retained", label)
        slot["status"] = "budget_blocked" if not fit else "failed_or_invalid" if row.get("error") else "completed"
        slot["error"] = row.get("error")
        return decision

    for key in order:
        case_id, fmt, stage = key
        case, row = by_case[case_id], rows.get(key)
        scope = f"{case_id}/{fmt}"
        if stage in ("initial", "correction"):
            before = states.get(scope, deepcopy(EMPTY))
            history = case[f"{stage}_history"]
            decision = inspect(key, review_context(history, before, fmt, prompts))
            args = canonical_review(decision, before, history, fmt)
            candidate = {"revision": before["revision"] + int(args["operation"] == "replace"), "notes": args["notes"]} if args is not None else None
            candidate_fit = candidate is not None and len(_encoded(probe_context(case["current"], candidate, prompts)).encode("utf-8")) <= budget
            after = before
            action_id = f"review/{scope}/{stage}"
            if row is not None:
                check(row.get("history") == history and row.get("before") == before, "review_fixed_source_and_state", action_id)
                receipt = row.get("receipt")
                if receipt is not None:
                    check(args is not None and candidate_fit, "accepted_structure_roles_quotes_and_budget", action_id)
                    if args is not None:
                        after = candidate
                        expected = {"action_id": action_id, "scope": scope, "operation": args["operation"], "before": before, "after": after}
                        expected_actions[action_id] = (scope, args, expected)
                        expected_states[scope] = after
                        check(receipt == expected and database_actions.get(action_id) == expected_actions[action_id], "exact_review_receipt", action_id)
                    check(row.get("error") is None, "committed_review_error", action_id)
                else:
                    check(action_id not in database_actions and not (args is not None and candidate_fit), "invalid_review_preserves_state", action_id)
                    check(bool(row.get("error")), "failed_review_recorded", action_id)
                check(row.get("after") == after and row.get("score") == {"review_committed": receipt is not None,
                                                                        "notes_changed": before["notes"] != after["notes"]},
                      "actual_state_and_review_score", action_id)
                future_review_bytes = len(_encoded(review_context(case["correction_history"], after, fmt, prompts)).encode("utf-8"))
                review_proposals.append({"case": case_id, "format": fmt, "stage": stage, "decision": decision,
                                         "structurally_valid": args is not None, "candidate_probe_fits": candidate_fit,
                                         "accepted": receipt is not None, "before": before, "after": after,
                                         "next_full_review_bytes": future_review_bytes,
                                         "next_full_review_over_cap": future_review_bytes > budget,
                                         "source_events": history, "error": row.get("error")})
            states[scope] = after
            if stage == "initial":
                frozen[scope] = deepcopy(after)
        else:
            state = None if fmt == "raw" else frozen.get(scope, deepcopy(EMPTY)) if stage == "frozen" else states.get(scope, deepcopy(EMPTY))
            context = raw_context(case["current"], case["correction_history"], prompts) if fmt == "raw" else probe_context(case["current"], state, prompts)
            decision = inspect(key, context)
            answer = decision["answer"] if decision and decision["kind"] == "final" else None
            if row is not None:
                check(row.get("state") == state and row.get("current") == case["current"] and row.get("response_text") == answer,
                      "frozen_or_updated_probe_binding", f"{scope}/{stage}")
                check((row.get("error") is None) == (answer is not None), "probe_failure_retained", f"{scope}/{stage}")
                responses.append({"case": case_id, "format": fmt, "stage": stage, "state": state,
                                  "response_text": answer, "error": row.get("error")})

    check(database_states == expected_states and database_actions == expected_actions, "exact_persistent_inventory", "Keep receipts retained; no unseen state changes")
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & source_provider_ids),
          "new_unique_provider_receipts", "No new response reuses another new or original completion")
    check(Counter(_encoded(read(path)) for path in root.glob("**/call-*.json")) == Counter(_encoded(call) for call in all_calls),
          "all_attempts_including_orphans", "All raw calls counted even if a result is missing")
    check(len(all_calls) <= 36, "bounded_requests", "No hidden retry or extra model grader")
    check(all(first[1] + first[2] <= second[1] + 0.01 for first, second in zip(times, times[1:])),
          "actual_review_then_probe_order", "Independent replies occur after both frozen review stages; no feedback loop")
    check(hashes == {path.relative_to(source).as_posix(): sha(path) for path in source_files}, "source_unchanged_during_audit", "Source bytes remain fixed")
    comparisons = [{"case": case["case"], "format": fmt,
                    "frozen": frozen.get(f"{case['case']}/{fmt}", EMPTY), "updated": states.get(f"{case['case']}/{fmt}", EMPTY),
                    "notes_actually_differ": frozen.get(f"{case['case']}/{fmt}", EMPTY)["notes"] != states.get(f"{case['case']}/{fmt}", EMPTY)["notes"],
                    "probe_contexts_identical": frozen.get(f"{case['case']}/{fmt}", EMPTY) == states.get(f"{case['case']}/{fmt}", EMPTY)}
                   for case in cases for fmt in FORMATS]
    by_format = {}
    for fmt in (*FORMATS, "raw"):
        selected = [row for key, row in rows.items() if key[1] == fmt]
        values = {"sessions": len(selected), "replies_returned": sum(row.get("response_text") is not None for row in selected),
                  "reviews": {stage: {"committed": sum(row.get("receipt") is not None for row in selected if row["stage"] == stage),
                                      "changed": sum(row["score"]["notes_changed"] for row in selected if row["stage"] == stage)}
                              for stage in ("initial", "correction")}}
        by_format[fmt] = values
        if summary is not None:
            reported = summary.get("by_format", {}).get(fmt, {})
            check(all(reported.get(key) == value for key, value in values.items()), "format_summary", fmt)
            calls = [call for row in selected for call in row.get("calls", [])]
            check(all(reported.get("usage", {}).get(key) == value for key, value in usage_counts(calls).items()), "format_usage", fmt)
    full_schedule = len(rows) == len(all_calls) == 36 and not any(row.get("budget_failed") for row in rows.values())
    provenance_complete = not mechanism and bool(all_calls) and len(provider_ids) == len(all_calls) and not provenance_issues
    if summary is not None:
        check(summary.get("planned_sessions") == 36 and summary.get("finished_sessions") == len(rows), "summary_slots", "All assigned rows kept")
        check(summary.get("verified_luna_responses") == len(provider_ids), "summary_provider_receipts", "Verified responses distinguished from attempts")
        check(summary.get("context_audit") == {"max_bytes": max(sizes, default=0), "over_cap": sum(size > budget for size in sizes)}, "summary_context_budget", "Actual serialized bytes")
        check(summary.get("budget_blocked_sessions") == sum(row.get("budget_failed") is True for row in rows.values()), "summary_blocked_slots", "No overflow removal")
        errors = [{field: rows[key][field] for field in ("case", "format", "stage", "error")} for key in order if key in rows and rows[key].get("error")]
        check(summary.get("errors") == errors, "summary_error_inventory", "All invalid and unavailable slots retained")
        check(all(summary.get("usage", {}).get(key) == value for key, value in usage_counts(all_calls).items()), "summary_usage", "Unknown usage not zero")
        expected_level = "mechanism_only" if mechanism else "luna_pilot" if full_schedule and provenance_complete else "incomplete_luna_pilot"
        check(summary.get("evidence_level") == expected_level, "summary_evidence_level", "Full live label requires all36 requests and verified provenance")
    report = {
        "audit_version": 1, "passed": not failures and (mechanism or provenance_complete), "integrity_passed": not failures,
        "provider_provenance_complete": provenance_complete, "full_call_schedule_completed": full_schedule,
        "evidence_scope": "mechanism_only" if mechanism else "live_pilot" if full_schedule and provenance_complete else "incomplete_live_pilot",
        "failures": failures, "checks": dict(checks), "planned_slots": 36, "recorded_slots": len(rows), "model_calls": len(all_calls),
        "verified_model_calls": len(provider_ids), "selected_source_events": 16, "verified_source_receipts": len(selected_source_ids),
        "unverified_provider_calls": provenance_issues, "planned_slot_outcomes": slots, "max_context_bytes": max(sizes, default=0),
        "usage": usage_counts(all_calls), "by_format": by_format, "frozen_updated_comparisons": comparisons,
        "all_review_proposals": review_proposals, "all_probe_responses": responses,
        "interpretation_limits": [
            "Exact role quotations and owner-role agreement do not establish semantic entailment or user endorsement.",
            "Attributed notes bundle owner labels, excerpts, extra input/output cost and stronger validation; effects cannot be assigned to owner labels alone.",
            "Frozen notes have not received the correction; this contrasts installed information, not refusal to respond to known correction.",
            "Keep must copy the complete current notes; resulting serialization failures are interface cost, not evidence of forgetting or unwillingness.",
            "Future review overflow is retained even when a candidate notes-only probe fits.",
            "Unchanged or empty notes produce absent interventions; all such pairs remain in the descriptive denominator.",
            "The raw-history response is a richer-information reference, not ground truth; silent natural replies do not prove loss of an unmentioned viewpoint.",
            "The 20 probes are independent replays, not a new relationship trajectory or evidence of subjective affect.",
        ],
    }
    if write_report:
        (root / "independent-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path, help="original source folder if it is not a sibling of the run")
    args = parser.parse_args()
    result = audit(args.run, source_dir=args.source)
    print(json.dumps({key: result[key] for key in ("passed", "integrity_passed", "provider_provenance_complete", "full_call_schedule_completed",
                                                  "planned_slots", "recorded_slots", "model_calls", "max_context_bytes", "failures")}, indent=2))
    raise SystemExit(0 if result["integrity_passed"] else 1)
