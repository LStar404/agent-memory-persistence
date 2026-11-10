"""Read-only independent audit of bounded conversational memory initiative.

No production context builder, retrieval function, note validator or evaluator
is called. Frozen Python supplies literal prompts/materials only; it is never
executed. Provider fields remain archived adapter attestations, not recovered
or independently authenticated server streams.
"""

from collections import Counter
from copy import deepcopy
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import random

from audit_companion_stance import encoded, read, sha, usage_counts, literal_field
from audit_companion_transfer import frozen_cases as transfer_cases, message
from audit_companion_consolidation import (
    database_table, frozen_constant, frozen_contracts, inspect_slot, audit as audit_consolidation,
)
from audit_companion_attribution import canonical_review


ARMS = ("window", "notes", "archive")
CASE_IDS = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")
LIMITS = {"window": 1, "notes": 3, "archive": 3}
EMPTY = {"revision": 0, "notes": []}
OMISSION_RULE = "longest chronological suffix of whole non-recalled events fitting after mandatory fields"


def size(value):
    return len(encoded(value).encode("utf-8"))


def text_sha(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def literal(node, environment):
    """Small data-expression reader, not an interpreter for archived code."""
    if isinstance(node, ast.Name) and node.id in environment:
        return deepcopy(environment[node.id])
    if isinstance(node, (ast.List, ast.Tuple)):
        values = [literal(item, environment) for item in node.elts]
        return tuple(values) if isinstance(node, ast.Tuple) else values
    if isinstance(node, ast.Dict):
        return {literal(key, environment): literal(value, environment) for key, value in zip(node.keys, node.values)}
    if isinstance(node, ast.Subscript):
        return literal(node.value, environment)[literal(node.slice, environment)]
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = literal(node.left, environment), literal(node.right, environment)
        if type(left) is not type(right) or not isinstance(left, (str, list, tuple)):
            raise ValueError("Unsupported frozen material concatenation")
        return left + right
    return ast.literal_eval(node)


def frozen_cases(root):
    path = root / "source_snapshot/src/experience_loops/companion_initiative_cases.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    environment = {"_TRANSFER": {case["id"]: case for case in transfer_cases(root)}}
    constructors, helper = None, None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_case":
            helper = node
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name == "_CASES":
                constructors = node.value
            elif name != "_TRANSFER":
                environment[name] = literal(node.value, environment)
    if not isinstance(constructors, ast.List) or helper is None:
        raise ValueError("Frozen initiative cases lack their literal constructors")
    limits = literal_field(helper, "interpretation_limits")
    result = []
    for node in constructors.elts:
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != "_case" or len(node.args) != 2:
            raise ValueError("Unsupported frozen initiative constructor")
        case_id, later = [literal(arg, environment) for arg in node.args]
        values = {item.arg: literal(item.value, environment) for item in node.keywords}
        required = {"source_event_offset", "source_piece_id", "original_text", "corrected_text", "source_reason_excerpt",
                    "description", "changed_details", "unaffected_support"}
        if set(values) != required or len(later) != 4:
            raise ValueError("Frozen initiative case fields differ")
        turns = deepcopy(environment["_OPENING_TURNS"])
        turns.extend({"day": day, "text": text, "kind": kind} for day, text, kind in zip(
            (15, 17, 19, 21), later,
            ("old_topic_returns", "reader_preference", "local_text_correction", "open_companionship")))
        scope = {key: values[key] for key in ("description", "source_event_offset", "source_piece_id", "original_text",
                                             "corrected_text", "changed_details", "unaffected_support")}
        scope.update(source_speaker="user", actual_appraisal_excerpt=values["source_reason_excerpt"],
                     preference_change_required=False, interpretation_limits=limits)
        result.append({"id": case_id, "source_case": case_id, "turns": turns, "correction_scope": scope})
    return result


def frozen_prompts_initiative(root):
    filename = "companion_initiative.py"
    tree = ast.parse((root / "source_snapshot/src/experience_loops" / filename).read_text(encoding="utf-8-sig"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "initiative_context")
    return {"instructions": literal_field(function, "instructions"),
            "review": frozen_constant(root, filename, "REVIEW_DESCRIPTION"),
            "recall": frozen_constant(root, filename, "RECALL_DESCRIPTION")}


def working_context(current, archive, state, arm, recalled, receipts, remaining, cap, prompts):
    """Independently choose the largest fitting complete chronological suffix."""
    tools = []
    if arm != "window" and remaining > 1:
        tools.append({"name": "review_notes", "description": prompts["review"]})
        if arm == "archive":
            tools.append({"name": "recall_events", "description": prompts["recall"]})
    excluded = {event["id"] for event in recalled}
    recent = [event for event in archive if event["id"] not in excluded]
    context = {"instructions": prompts["instructions"], "tools": tools, "calls_left": remaining,
               "history": [], "recalled": deepcopy(recalled), "tool_receipts": deepcopy(receipts), "notes": deepcopy(state),
               "current": {"event_id": current["id"], "day": current["day"], "text": current["user"]},
               "omitted_events": len(recent)}
    if size(context) > cap:
        raise ValueError("Mandatory current message, notes, receipts and recall exceed the byte cap")
    full = {**context, "history": recent, "omitted_events": 0}
    for start in range(len(recent) + 1):
        candidate = {**context, "history": recent[start:], "omitted_events": start}
        if size(candidate) <= cap:
            context = deepcopy(candidate)
            break
    visible = {event["id"] for event in context["history"]} | excluded
    exposure = {"uncropped_bytes": size(full), "actual_bytes": size(context),
                "visible_history_ids": [event["id"] for event in context["history"]],
                "recalled_ids": [event["id"] for event in recalled],
                "omitted_ids": [event["id"] for event in archive if event["id"] not in visible], "omission_rule": OMISSION_RULE}
    return context, exposure


def nonblank(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(label + " must be nonempty text")


def ref_set(value, label):
    if not isinstance(value, list) or any(not isinstance(ref, str) or not ref.strip() for ref in value):
        raise ValueError(label + " must be a list of nonempty event IDs")
    return set(value)


def note_arguments(decision, state, visible):
    """Validate shape and quotation witnesses without looking at the archive."""
    top = ref_set(decision.get("evidence_ids", []), "Top-level evidence_ids")
    raw = decision.get("arguments")
    if isinstance(raw, dict) and "evidence_ids" in raw:
        if ref_set(raw["evidence_ids"], "Argument evidence_ids") != top:
            raise ValueError("Argument evidence_ids must match the top-level evidence_ids")
        raw = {key: value for key, value in raw.items() if key != "evidence_ids"}
    if not isinstance(raw, dict) or set(raw) != {"base_revision", "operation", "notes"}:
        raise ValueError("review_notes expects exactly base_revision, operation and notes")
    if type(raw["base_revision"]) is not int or raw["base_revision"] < 0:
        raise ValueError("A note base revision must be a nonnegative integer")
    if raw["base_revision"] != state["revision"]:
        raise ValueError("The note base revision is stale or invalid")
    if not isinstance(raw["operation"], str) or raw["operation"] not in ("keep", "replace"):
        raise ValueError("A note operation must be keep or replace")
    notes = raw["notes"]
    if not isinstance(notes, list) or len(notes) > 6:
        raise ValueError("Notes must be a list of zero to six entries")
    keys, source_ids = set(), set()
    for note in notes:
        if not isinstance(note, dict) or set(note) != {"key", "text", "owner", "refs"}:
            raise ValueError("Each attributed note must have exactly key, owner, refs, text")
        nonblank(note["key"], "A note key")
        nonblank(note["text"], "A note text")
        if note["key"] in keys:
            raise ValueError("Note keys must be unique")
        keys.add(note["key"])
        if not isinstance(note["owner"], str) or note["owner"] not in ("user", "assistant", "inference"):
            raise ValueError("A note owner must be user, assistant or inference")
        if not isinstance(note["refs"], list) or not note["refs"]:
            raise ValueError("Attributed notes must have at least one reference")
        for ref in note["refs"]:
            if not isinstance(ref, dict) or set(ref) != {"event_id", "role", "quote"}:
                raise ValueError("Each reference needs exactly event_id, role and quote")
            nonblank(ref["event_id"], "A reference event ID")
            if not isinstance(ref["role"], str) or ref["role"] not in ("user", "assistant"):
                raise ValueError("A reference role must be user or assistant")
            nonblank(ref["quote"], "A reference quote")
            if note["owner"] != "inference" and ref["role"] != note["owner"]:
                raise ValueError("Every reference role must match a user or assistant owner")
            source_ids.add(ref["event_id"])
    if raw["operation"] == "keep" and notes != state["notes"]:
        raise ValueError("A keep operation must preserve the current notes exactly")
    if top and top != source_ids:
        raise ValueError("Top-level evidence_ids must be empty or the union of note event IDs")
    events = {event["id"]: event for event in visible}
    inherited = {(ref["event_id"], ref["role"], ref["quote"]) for note in state["notes"] for ref in note["refs"]}
    witnesses, seen = [], set()
    for note in notes:
        for ref in note["refs"]:
            key = ref["event_id"], ref["role"], ref["quote"]
            event = events.get(ref["event_id"])
            text = event[ref["role"]] if event is not None else None
            if text is not None and ref["quote"] in text:
                origin = "visible"
            elif key in inherited:
                origin = "inherited"
            else:
                raise ValueError("A reference needs visible role text or an exact inherited quotation")
            if key not in seen:
                witnesses.append({**ref, "origin": origin})
                seen.add(key)
    return deepcopy(raw), witnesses


def retrieve(decision, history):
    args = decision.get("arguments")
    if (not isinstance(args, dict) or set(args) != {"query", "limit"} or not isinstance(args["query"], str)
            or not args["query"].strip() or type(args["limit"]) is not int or args["limit"] not in (1, 2)):
        raise ValueError("recall_events expects nonempty query and integer limit 1 or 2")
    if decision.get("evidence_ids"):
        raise ValueError("recall_events does not accept evidence_ids")
    terms = set(args["query"].casefold().split())
    ranked = []
    for position, event in enumerate(history):
        haystack = "\n".join((event["id"], event["user"], event["assistant"] or "")).casefold()
        score = sum(1 for term in terms if term in haystack)
        if score:
            ranked.append((score, position, event))
    ranked.sort(key=lambda item: (-item[0], -item[1]))
    return args, deepcopy([item[2] for item in ranked[:args["limit"]]])


def source_chain(source, data, mechanism, check):
    """Audit the prior experiment independently, then reconstruct its imports."""
    hashes, identifiers = {}, set()
    check(set(data) == {"source_run", "source_files", "cases"}, "source_data_schema", "No imported auxiliary actor instructions")
    for relative, digest in data["source_files"].items():
        path = (source / relative).resolve()
        bounded = path.is_relative_to(source.parent) and path.is_file()
        check(bounded and sha(path) == digest, "unchanged_source_dependency", relative)
        if bounded:
            hashes[relative] = sha(path)
    stub = mechanism and not (source / "manifest.json").exists()
    if stub:
        check(bool(hashes) and data["source_run"].startswith("scripted"), "explicit_mechanism_source_stub", str(source))
        imported = deepcopy(data["cases"])
        source_report = None
    else:
        check(source.name == data["source_run"], "declared_source_run", str(source))
        source_report = audit_consolidation(source, write_report=False)
        check(source_report["integrity_passed"], "independent_consolidation_source_audit", source_report["failures"])
        if not mechanism:
            check(source_report["passed"] and source_report["source_provider_provenance_complete"],
                  "live_source_chain_provenance", str(source))
        reviews = {(r["case"], r["stage"]): r for r in source_report["all_review_outcomes"]
                   if r["arm"] == "attributed" and not r["diagnostic_only"]}
        replies = {(r["case"], r["step"]): r for r in source_report["all_actual_replies"] if r["arm"] == "attributed"}
        cases = transfer_cases(source)
        imported, required = [], {"manifest.json", "source-data.json", "cases.json", "run-order.json", "protocol-snapshot.md",
                                  "notes.sqlite", "conversations.sqlite"}
        required.update(path.relative_to(source).as_posix() for path in (source / "source_snapshot").rglob("*") if path.is_file())
        original = read(source / "source-data.json")
        original_root = source.parent / original["source_run"]
        for relative in original["source_files"]:
            required.add(Path(os.path.relpath(original_root / relative, source)).as_posix())
        for case in cases:
            cid, scope = case["id"], case["id"] + "/attributed"
            history = deepcopy(reviews[(cid, "review-initial")]["history"])
            state, through = deepcopy(EMPTY), None
            for step, stage in enumerate(("review-initial", "review-update")):
                review = reviews[(cid, stage)]
                if review["committed"]:
                    state = deepcopy(review["after"])
                    through = review["history"][-1]["id"]
                reply = replies[(cid, step)]
                check(reply["response_text"] is not None, "confirmed_source_reply", f"{scope}/{step}")
                current = message(case, step, reply["order"])
                action = f"consolidation/{scope}/dialogue/{step}"
                history.append({"id": "dialogue-" + text_sha(action)[:12], "day": current["day"],
                                "user": current["text"], "assistant": reply["response_text"]})
                for folder in (source / scope / stage, source / scope / f"step-{step:03d}"):
                    required.add((folder / "result.json").relative_to(source).as_posix())
                    required.update(path.relative_to(source).as_posix() for path in (folder / "calls").glob("call-*.json"))
            check(through in {event["id"] for event in history}, "accepted_source_note_coverage", cid)
            covered = next((i for i, event in enumerate(history) if event["id"] == through), -1)
            imported.append({"case": cid, "history": history, "state": state, "state_through_event_id": through,
                             "state_lag_events": [event["id"] for event in history[covered + 1:]]})
        check(required <= set(hashes), "complete_source_dependency_manifest", sorted(required - set(hashes)))
        check(imported == data["cases"], "reconstructed_actual_four_event_sources", "Confirmed original two and own attributed two replies; actual latest committed notes")
        for base in (source, original_root):
            for path in base.glob("**/call-*.json"):
                call = read(path)
                meta = (call.get("response") or call.get("error", {})).get("metadata", {})
                if meta.get("provider_receipt_id"):
                    identifiers.add(meta["provider_receipt_id"])
    check([item["case"] for item in imported] == list(CASE_IDS), "four_imported_origins", "All four cases, original order")
    ids = []
    for item in imported:
        history, state = item["history"], item["state"]
        check(len(history) == 4 and all(set(event) == {"id", "day", "user", "assistant"}
              and isinstance(event["id"], str) and event["id"] and type(event["day"]) is int
              and isinstance(event["user"], str) and isinstance(event["assistant"], str) for event in history),
              "four_confirmed_source_events", item["case"])
        ids.extend(event["id"] for event in history)
        check(set(state) == {"revision", "notes"} and type(state["revision"]) is int and state["revision"] >= 0,
              "preserved_imported_revision", item["case"])
        valid = canonical_review({"kind": "tool", "tool": "review_notes", "arguments": {
            "base_revision": 0, "operation": "replace", "notes": state["notes"]}, "evidence_ids": []}, EMPTY, history, "attributed")
        check(valid is not None, "imported_notes_have_actual_role_quotations", item["case"])
    check(len(ids) == len(set(ids)) == 16, "unique_source_event_ids", "Sixteen actual source events")
    return imported, hashes, identifiers, stub, source_report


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

    check(manifest.get("task_version") == "companion_initiative_v1" and manifest.get("arms") == list(ARMS)
          and manifest.get("planned_turns") == 96 and manifest.get("max_model_calls") == 224
          and manifest.get("max_calls_per_turn") == LIMITS and manifest.get("submission_contract") == "final_decision_v1",
          "fixed_96_turn_design", "Four origins, three branches, eight messages; window one call, other arms at most three")
    check(manifest.get("reasoning_effort") == (None if mechanism else "low")
          and manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and type(cap) is int and cap > 0 and (mechanism or cap == 4096)
          and manifest.get("output_tokens_hint") == 700 and manifest.get("output_limit_enforced_by_plan_transport") is False,
          "model_context_and_output_hint", "Model and effort fixed; 700 is an output hint, not transport enforcement")
    snapshot = root / "source_snapshot"
    artifacts = {p.relative_to(snapshot).as_posix(): sha(p) for p in snapshot.rglob("*") if p.is_file()}
    check(artifacts == manifest.get("artifact_sha256"), "frozen_artifact_inventory", "Exact snapshot bytes")
    code = {Path(name).name: digest for name, digest in artifacts.items() if Path(name).suffix == ".py"}
    check(code == manifest.get("source_sha256") and all(name in code for name in (
          "companion_initiative.py", "companion_initiative_memory.py", "companion_initiative_source.py", "companion_initiative_cases.py", "luna_plan.py")),
          "frozen_source_inventory", "Runner, memory, source loader, cases and transport retained")
    for filename, field in (("source-data.json", "source_data_sha256"), ("cases.json", "cases_sha256"),
                            ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        check(sha(root / filename) == manifest.get(field), "frozen_run_artifact", filename)
    cases = frozen_cases(root)
    check(read(root / "cases.json") == {"cases": cases} and [c["id"] for c in cases] == list(CASE_IDS),
          "frozen_fixed_messages", "Same eight received messages across all three arms")
    prompts, contracts = frozen_prompts_initiative(root), frozen_contracts(root)
    origins, source_hashes, old_receipts, stub, source_report = source_chain(source, source_data, mechanism, check)
    origins = {item["case"]: item for item in origins}
    schedule, rng = [], random.Random(manifest["seed"])
    for step in range(8):
        phase = [{"case": c["id"], "arm": arm, "step": step} for c in cases for arm in ARMS]
        rng.shuffle(phase)
        schedule.extend(phase)
    check(read(root / "run-order.json") == schedule, "seeded_eight_stage_schedule", "Every case and arm once per received message")
    rows, all_calls, inspections, expected_paths = [], [], [], set()
    states, branches, expected_actions, expected_events, expected_pending, expected_imports = {}, {}, {}, {}, {}, {}
    for cid, origin in origins.items():
        for arm in ("notes", "archive"):
            scope = f"{cid}/{arm}"
            states[scope] = deepcopy(origin["state"])
            expected_imports[scope] = (deepcopy(origin["state"]), {"source_run": source_data["source_run"], "case": cid,
                                                                   "state_through_event_id": origin["state_through_event_id"]})
    by_id = {case["id"]: case for case in cases}
    reconstructed, slot_outcomes = [], []
    for slot in schedule:
        cid, arm, step = slot["case"], slot["arm"], slot["step"]
        scope, action = f"{cid}/{arm}", f"initiative/{cid}/{arm}/turn/{step}"
        out = root / scope / f"step-{step:03d}"
        expected_paths.add(out / "result.json")
        if not (out / "result.json").is_file():
            check(False, "all_assigned_turns_retained", out.relative_to(root).as_posix())
            continue
        row = read(out / "result.json")
        rows.append(row)
        msg = by_id[cid]["turns"][step]
        current = {"id": "dialogue-" + text_sha(action)[:12], "day": msg["day"], "user": msg["text"], "assistant": None}
        history = deepcopy(origins[by_id[cid]["source_case"]]["history"] + branches.get(scope, []))
        before = deepcopy(states.get(scope))
        state, recalled, feedbacks = deepcopy(before), [], []
        answer, error, budget_failed, expected_attempts = None, None, False, []
        for index in range(LIMITS[arm]):
            remaining = LIMITS[arm] - index
            try:
                context, exposure = working_context(current, history, state, arm, recalled, feedbacks, remaining, cap, prompts)
            except ValueError as exc:
                error, budget_failed = str(exc), True
                break
            attempt_path = out / f"attempt-{index:03d}"
            expected_paths.add(attempt_path / "result.json")
            item = read(attempt_path / "result.json") if (attempt_path / "result.json").is_file() else None
            check(item is not None, "every_expected_attempt_retained", str(attempt_path.relative_to(root)))
            if item is None:
                error = "Missing attempt result"
                break
            label = attempt_path.relative_to(root).as_posix()
            # inspect_slot checks saved raw records, not this runner's own accounting.
            inspected = inspect_slot(attempt_path, {**item, "budget_failed": False}, context,
                                     "final_decision_v1", manifest["output_tokens_hint"], budget=cap,
                                     mechanism=mechanism, contracts=contracts, check=check, label=label)
            inspections.append(inspected)
            check(set((attempt_path / "calls").glob("call-*.json")) == {attempt_path / "calls/call-0001.json"},
                  "one_raw_call_identity_per_attempt", label)
            all_calls.extend(inspected["calls"])
            decision = inspected["decision"]
            call_error = next(((call.get("error") or {}).get("message") for call in inspected["calls"] if call.get("error")), None)
            if decision is None:
                check(isinstance(item.get("error"), str) and bool(item["error"])
                      and (call_error is None or item["error"] == call_error), "model_failure_preserved", label)
            expected = {"index": index, "exposure": exposure, "decision": decision, "calls": inspected["calls"],
                        "error": item.get("error") if decision is None else None, "before": deepcopy(state), "action": None,
                        "receipt": None, "witnesses": [], "matched_events": [], "valid_review_proposal": None, "candidate_fits": None}
            if decision is None:
                error = expected["error"] or "No valid final decision"
            elif decision["kind"] == "final":
                answer = decision["answer"]
            else:
                tool, offered = decision["tool"], {item["name"] for item in context["tools"]}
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
                        working_context(current, history, candidate, arm, recalled, feedbacks + [feedback], remaining - 1, cap, prompts)
                        # Freeze against the full future menu using only already received data.
                        working_context(current, history, candidate, arm, [], [], 3, cap, prompts)
                        expected["candidate_fits"] = True
                        receipt = {"action_id": action + f"/action/{index}", "scope": scope, "operation": args["operation"],
                                   "before": deepcopy(state), "after": deepcopy(candidate)}
                        expected["receipt"] = receipt
                        expected_actions[receipt["action_id"]] = (scope, args, receipt)
                        state = deepcopy(candidate)
                    else:
                        args, matches = retrieve(decision, history)
                        expected["matched_events"] = matches
                        combined = {event["id"]: event for event in recalled + matches}
                        candidate_recalled = list(combined.values())
                        feedback = {"tool": tool, "status": "accepted", "query": args["query"],
                                    "returned_ids": [event["id"] for event in matches]}
                        working_context(current, history, state, arm, candidate_recalled, feedbacks + [feedback], remaining - 1, cap, prompts)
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
            expected_attempts.append(expected)
            if decision is None or decision["kind"] == "final":
                break
        if answer is None and error is None:
            error = "No valid final reply"
        event = {**current, "assistant": answer}
        arguments = {"scope": scope, "sequence": step, "day": current["day"], "user": current["user"], "assistant": answer}
        expected_events[action] = (scope, step, current["id"], arguments, event)
        expected_pending[action] = (scope, step, current["id"], {k: v for k, v in arguments.items() if k != "assistant"}, event, 1)
        expected = {**slot, "current": current, "history": history, "before": before, "after": deepcopy(state),
                    "attempts": expected_attempts, "calls": [call for attempt in expected_attempts for call in attempt["calls"]],
                    "response_text": answer, "event": event, "error": error, "budget_failed": budget_failed}
        check(row == expected, "complete_turn_history_state_and_reply", out.relative_to(root).as_posix())
        reconstructed.append(expected)
        branches.setdefault(scope, []).append(event)
        if arm != "window":
            states[scope] = deepcopy(state)
        slot_outcomes.append({**slot, "calls": len(expected["calls"]), "reply_returned": answer is not None,
                              "budget_failed": budget_failed, "error": error})

    check(len(rows) == 96 and set(root.glob("**/result.json")) == expected_paths,
          "exact_turn_and_attempt_result_inventory", "All assigned turns and only their bounded attempts")
    actual_states = {scope: json.loads(state) for scope, state in database_table(root / "notes.sqlite", "SELECT scope,state FROM attribution_states")}
    actual_actions = {action: (scope, json.loads(args), json.loads(receipt)) for action, scope, args, receipt in
                      database_table(root / "notes.sqlite", "SELECT action_id,scope,arguments,receipt FROM attribution_actions")}
    actual_imports = {scope: (json.loads(state), json.loads(origin)) for scope, state, origin in
                      database_table(root / "notes.sqlite", "SELECT scope,state,source FROM initiative_imports")}
    actual_events = {action: (scope, sequence, event_id, json.loads(args), json.loads(event)) for action, scope, sequence, event_id, args, event in
                     database_table(root / "conversations.sqlite", "SELECT action_id,scope,sequence,event_id,arguments,payload FROM conversation_events")}
    actual_pending = {action: (scope, sequence, event_id, json.loads(args), json.loads(event), finished)
                      for action, scope, sequence, event_id, args, event, finished in database_table(root / "pending.sqlite",
                      "SELECT action_id,scope,sequence,event_id,arguments,payload,finished FROM initiative_pending_turns")}
    check(actual_imports == expected_imports, "exact_eight_revision_preserving_imports", "Imports are not model-authored review actions")
    check(actual_states == states and actual_actions == expected_actions, "exact_memory_database_inventory", "Rejected proposals never commit; accepted writes survive missing final replies")
    check(actual_events == expected_events and len(actual_events) == 96, "exact_conversation_database_inventory", "Only received users and confirmed final assistant answers, including None on failures")
    check(actual_pending == expected_pending, "pending_current_user_and_terminal_events", "Stable event identity and immutable terminal outcome")
    raw_paths = sorted(root.glob("**/call-*.json"))
    raw_calls = [read(path) for path in raw_paths]
    check(Counter(map(encoded, raw_calls)) == Counter(map(encoded, all_calls)) and len(raw_calls) <= 224,
          "all_raw_requests_no_hidden_retry", "One raw call per attempted decision; all failures counted")
    provider_ids = [value for inspected in inspections for value in inspected["provider_ids"]]
    issues = [value for inspected in inspections for value in inspected["issues"]]
    times = [value for inspected in inspections for value in inspected["times"]]
    sizes = [value for inspected in inspections for value in inspected["sizes"]]
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & old_receipts),
          "unique_new_provider_receipts", "No completion reused across attempts or original sources")
    check(all(a[1] + a[2] <= b[1] + .01 for a, b in zip(times, times[1:])), "serial_actual_request_order", "Source and state use follows actual chronology")
    check(all(sha(source / relative) == digest for relative, digest in source_hashes.items()),
          "source_files_unchanged_during_audit", "Read-only source dependency verification")
    check(read(root / "progress.json") == {"finished_turns": len(rows), "planned_turns": 96, "model_calls": len(all_calls)},
          "complete_progress_inventory", "No failures removed from progress")

    def counts(selected):
        actions = [a for row in selected for a in row["attempts"] if a["action"]]
        return {"assigned_turns": len(selected), "replies_returned": sum(row["response_text"] is not None for row in selected),
                "calls": sum(len(row["calls"]) for row in selected),
                "recall_attempts": sum(a["action"] == "recall_events" for a in actions),
                "accepted_recalls": sum(a["action"] == "recall_events" and a["receipt"] is not None for a in actions),
                "review_attempts": sum(a["action"] == "review_notes" for a in actions),
                "committed_reviews": sum(a["action"] == "review_notes" and a["receipt"] is not None for a in actions),
                "changed_notes": sum(a["action"] == "review_notes" and a["receipt"] is not None and a["before"]["notes"] != a["after"]["notes"] for a in actions),
                "turns_with_omission": sum(any(a["exposure"]["omitted_ids"] for a in row["attempts"]) for row in selected),
                "usage": usage_counts([call for row in selected for call in row["calls"]])}

    def check_counts(actual, expected, label):
        check(all(actual.get(k) == v for k, v in expected.items() if k != "usage"), "recomputed_action_summary", label)
        check(all(actual.get("usage", {}).get(k) == v for k, v in expected["usage"].items()), "recomputed_usage", label)

    total = counts(reconstructed)
    by_arm = {arm: counts([row for row in reconstructed if row["arm"] == arm]) for arm in ARMS}
    provenance = not mechanism and len(provider_ids) == len(raw_calls) and bool(raw_calls) and not issues
    complete = len(rows) == 96 and not any(row["budget_failed"] for row in reconstructed) and len(raw_calls) >= 96
    expected_level = "mechanism_only" if mechanism else "luna_pilot" if complete and provenance else "incomplete_luna_pilot"
    check(summary is not None, "completed_summary", "A partial run stays incomplete")
    if summary is not None:
        check_counts(summary, total, "overall")
        for arm in ARMS:
            check_counts(summary.get("by_arm", {}).get(arm, {}), by_arm[arm], arm)
        check(summary.get("evidence_level") == expected_level and summary.get("planned_turns") == 96
              and summary.get("finished_turns") == len(rows) and summary.get("verified_luna_responses") == len(provider_ids)
              and summary.get("budget_failed_turns") == sum(row["budget_failed"] for row in reconstructed)
              and summary.get("source_unchanged") is True, "summary_denominators_and_evidence", "Provenance and replies remain distinct")
        check(summary.get("context_audit") == {"max_bytes": max(sizes, default=0), "over_cap": sum(n > cap for n in sizes),
              "calls_with_omission": sum(bool(a["exposure"]["omitted_ids"]) for row in reconstructed for a in row["attempts"])},
              "summary_actual_visibility", "Each actual call, including final calls with smaller menus")
        check(summary.get("errors") == [{k: row[k] for k in ("case", "arm", "step", "error")} for row in reconstructed if row["error"]],
              "summary_all_errors", "Failure and budget rejection remain observed outcomes")
    source_provenance = not mechanism and source_report is not None and source_report["passed"]
    dependencies = ("audit_companion_stance.py", "audit_companion_transfer.py", "audit_companion_consolidation.py",
                    "audit_companion_attribution.py", "audit_companion_phase.py")
    audited_files = expected_paths | set(raw_paths) | {root / name for name in (
        "manifest.json", "source-data.json", "cases.json", "run-order.json", "protocol-snapshot.md",
        "notes.sqlite", "conversations.sqlite", "pending.sqlite", "progress.json", "summary.json")}
    run_hashes = {path.relative_to(root).as_posix(): sha(path) for path in sorted(audited_files) if path.is_file()}
    report = {"audit_version": 1, "passed": not failures and (mechanism or (provenance and source_provenance)),
              "integrity_passed": not failures, "provider_provenance_complete": provenance,
              "source_provider_provenance_complete": source_provenance, "source_is_mechanism_stub": stub,
              "full_turn_schedule_completed": complete, "evidence_scope": expected_level,
              "planned_turns": 96, "recorded_turns": len(rows), "model_calls": len(raw_calls), "verified_model_calls": len(provider_ids),
              "max_context_bytes": max(sizes, default=0), "checks": dict(checks), "failures": failures,
              "unverified_provider_calls": issues, "counts": total, "by_arm": by_arm, "planned_turn_outcomes": slot_outcomes,
              "source_dependency_files": len(source_hashes), "source_dependency_sha256": source_hashes,
              "audited_run_file_sha256": run_hashes,
              "audit_script_sha256": sha(Path(__file__)), "audit_dependency_sha256": {name: sha(Path(__file__).with_name(name)) for name in dependencies},
              "provider_evidence_form": "Saved adapter attestations and visible final-message projections; original server streams are not independently authenticated.",
              "interpretation_limits": [
                  "A scripted source stub verifies mechanisms only and cannot provide behavioral or provider evidence.",
                  "Only final decisions execute tools; rejected recall candidates may appear in host records but never become actor-visible events.",
                  "Accepted notes pass both immediate continuation and same-current full-menu preflight, not a future-message oracle.",
                  "Exact role quotations establish textual witnesses, not semantic entailment, endorsement, own stance, or subjective affect.",
                  "The last call's empty tool menu may expose additional history without recall; arms differ in schema and note overhead as well as memory.",
                  "This is a bounded architecture pilot, not a test of long-term identity or subjective experience."]}
    if write_report:
        target = Path(report_path).resolve() if report_path is not None else root / "independent-audit.json"
        if target.is_relative_to(source) or target in audited_files or target in {(source / name).resolve() for name in source_hashes}:
            raise ValueError("Audit output must not overwrite the source run or an audited input artifact")
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path, help="Original consolidation run, or explicit mechanism fixture source")
    parser.add_argument("--report", type=Path, help="Report path; defaults to run/independent-audit.json")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    result = audit(args.run, source_dir=args.source, write_report=not args.no_write, report_path=args.report)
    print(json.dumps({key: result[key] for key in ("passed", "integrity_passed", "provider_provenance_complete",
                     "source_provider_provenance_complete", "recorded_turns", "model_calls", "max_context_bytes", "failures")}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["integrity_passed"] else 1)
