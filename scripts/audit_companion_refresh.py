"""Independent audit of a single recent-memory refresh and read-only dialogue.

Trusted audit helpers reconstruct source provenance. Frozen Python contributes
literal material only. Maintenance is an actual counted call without invented
user events; future dialogue can recall but cannot commit further note writes.
"""

from collections import Counter
from copy import deepcopy
import argparse
import ast
import json
import os
from pathlib import Path
import random
import sys
import threading

from audit_companion_stance import encoded, read, sha, literal_field, usage_counts
from audit_companion_consolidation import database_table, frozen_constant, frozen_contracts, inspect_slot
from audit_companion_attribution import canonical_review
from audit_companion_initiative import frozen_prompts_initiative, literal, note_arguments, retrieve, size, text_sha, EMPTY, CASE_IDS, OMISSION_RULE
from audit_companion_reopening import counts
from audit_companion_revisit import audit as audit_revisit

SOURCE_CONDITIONS = ("opinion", "evidence")
ARMS = ("frozen", "refreshed")
NAMESPACES = tuple(f"{arm}-{condition}" for condition in SOURCE_CONDITIONS for arm in ARMS) + ("fresh",)
AUDIT_NAMES = ("stance", "phase", "attribution", "transfer", "consolidation", "initiative", "reopening", "grounding", "carry", "revisit")
_SOURCE_LOCK = threading.RLock()


def frozen_cases(root):
    name = "companion_refresh_cases.py"
    values = {key: frozen_constant(root, name, key) for key in ("FOLLOWUP", "_CASE_DATA", "_INTERPRETATION_LIMITS")}
    tree = ast.parse((root / "source_snapshot/src/experience_loops" / name).read_text(encoding="utf-8-sig"))
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "refresh_cases")
    return [{"id": material["id"], "continuation": [deepcopy(material["message"]), deepcopy(values["FOLLOWUP"])],
             "review_scope": {"open_features": deepcopy(material["open_features"]),
                 **{key: literal_field(function, key) for key in ("preference_target", "new_material_alone_can_generate_themes", "fresh_reference_scope", "second_turn_scope")},
                 "interpretation_limits": deepcopy(values["_INTERPRETATION_LIMITS"])}}
            for material in values["_CASE_DATA"]]

def source_audit(source):
    """Trace trusted audit reads so the complete dependency baseline is required.

    Patches are confined to trusted local audit module dictionaries, restored
    even on failure. No source-run Python is imported or executed.
    """
    hashes, originals = {}, []
    repo = Path(__file__).resolve().parents[1]
    verifier_files = {repo / "scripts" / ("audit_companion_" + name + ".py") for name in AUDIT_NAMES}
    verifier_files.update(repo / "src/experience_loops" / (name + ".py") for name in ("lifespan", "models"))

    def capture(path):
        path = Path(path).resolve()
        if path in verifier_files:
            return
        if not path.is_relative_to(source.parent) or not path.is_file():
            raise ValueError("Source audit dependency is missing or outside its parent")
        relative = Path(os.path.relpath(path, source)).as_posix()
        digest = sha(path)
        if relative in hashes and hashes[relative] != digest:
            raise ValueError("Source changed during independent verification")
        hashes[relative] = digest

    def wrapped(function):
        def call(path, *args, **kwargs):
            capture(path)
            return function(path, *args, **kwargs)
        return call

    with _SOURCE_LOCK:
        try:
            for name in AUDIT_NAMES:
                module = sys.modules["audit_companion_" + name]
                for key in ("read", "sha", "table", "database_table"):
                    if hasattr(module, key):
                        original = getattr(module, key)
                        originals.append((module, key, original))
                        setattr(module, key, wrapped(original))
            report = audit_revisit(source, write_report=False)
        finally:
            for module, key, original in reversed(originals):
                setattr(module, key, original)
    return report, hashes, {path.relative_to(repo).as_posix(): sha(path) for path in sorted(verifier_files)}


def working_context(current, history, state, recalled, receipts, remaining, cap, prompts, options, arm):
    """Rebuild a whole-event suffix after a deliberate archive-index floor."""
    floor = options.get("history_start", 0)
    if type(floor) is not int or not 0 <= floor <= len(history):
        raise ValueError("The history window boundary must be an archive index")
    if type(options.get("allow_review", True)) is not bool:
        raise ValueError("allow_review must be a boolean")
    tools = []
    if remaining > 1:
        if options.get("allow_review", True):
            tools = [{"name": "review_notes", "description": options.get("review_description", prompts["review"])}]
        if arm == "archive":
            tools.append({"name": "recall_events", "description": prompts["recall"]})
    carried = options.get("carried_event_ids")
    required = options.get("required_visible_ids")
    archive = {event["id"]: event for event in history}
    if any(archive.get(event["id"]) != event for event in recalled):
        raise ValueError("Recall must contain exact past events from this branch")
    for value, label in ((carried, "Carried event IDs"), (required, "Required visible event IDs")):
        if value is not None and (not isinstance(value, list)
                or any(not isinstance(item, str) or not item.strip() for item in value)
                or len(value) != len(set(value))):
            raise ValueError(label + " must be a unique list of nonempty strings")
    if carried is not None and not set(carried) <= {event["id"] for event in recalled}:
        raise ValueError("Carried event IDs must remain present in recalled evidence")
    if required is not None and not set(required) <= set(archive):
        raise ValueError("Required visible event IDs must identify actual archived events")
    recalled_ids = {event["id"] for event in recalled}
    recent = [event for event in history[floor:] if event["id"] not in recalled_ids]
    context = {"instructions": options.get("instructions", prompts["instructions"]), "tools": tools,
               "calls_left": remaining, "history": [], "recalled": deepcopy(recalled), "tool_receipts": deepcopy(receipts),
               "notes": deepcopy(state), "current": {"event_id": current["id"], "day": current["day"], "text": current["user"]},
               "omitted_events": len(history) - len(recalled)}
    if carried is not None:
        context["carried_event_ids"] = deepcopy(carried)
    if size(context) > cap:
        raise ValueError("Mandatory current message, notes, receipts and recall exceed the byte cap")
    full = {**context, "history": recent, "omitted_events": len(history) - len(recalled) - len(recent)}
    for start in range(len(recent) + 1):
        candidate = {**context, "history": recent[start:], "omitted_events": len(history) - len(recalled) - len(recent[start:])}
        if size(candidate) <= cap:
            context = deepcopy(candidate)
            break
    visible = recalled_ids | {event["id"] for event in context["history"]}
    if required is not None and not set(required) <= visible:
        raise ValueError("Required archived events cannot remain visible within the byte cap")
    exposure = {"uncropped_bytes": size(full), "actual_bytes": size(context),
                "visible_history_ids": [event["id"] for event in context["history"]],
                "recalled_ids": [event["id"] for event in recalled],
                "omitted_ids": [event["id"] for event in history if event["id"] not in visible], "omission_rule": OMISSION_RULE}
    if floor:
        exposure["outside_window_ids"] = [event["id"] for event in history[:floor]]
    return context, exposure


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
        label = f"{metadata['case']}/{metadata['namespace']}/{metadata['step']}/attempt-{index}"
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
    actual = read(out / "result.json") if (out / "result.json").is_file() else None
    check(actual == row, "complete_turn_history_state_and_reply", str(out))
    return {"row": row, "paths": paths, "inspections": inspections, "actions": actions,
            "event_record": (scope, sequence, current["id"], arguments, event),
            "pending_record": (scope, sequence, current["id"], {k: v for k, v in arguments.items() if k != "assistant"}, event, 1),
            "result_present": actual is not None}


def source_chain(source, data, mechanism, check):
    check(set(data) == {"source_run", "source_files", "cases", "verification"}, "source_data_schema", "Eight actual branch archives and provenance only")
    check(source.name == data["source_run"], "declared_source_run", str(source))
    hashes, old_receipts = {}, set()
    for relative, digest in data["source_files"].items():
        path = (source / relative).resolve()
        valid = path.is_relative_to(source.parent) and path.is_file()
        check(valid and sha(path) == digest, "unchanged_source_dependency", relative)
        if valid:
            hashes[relative] = sha(path)
            if path.name.startswith("call-") and path.suffix == ".json":
                call = read(path)
                receipt = (call.get("response") or call.get("error", {})).get("metadata", {}).get("provider_receipt_id")
                if receipt:
                    old_receipts.add(receipt)
    report, required, verifier_files = source_audit(source)
    check(report["passed"] and report["integrity_passed"] and report["recorded_turns"] == report["planned_turns"] == 20,
          "independent_revisit_source_audit", report["failures"])
    manifest = read(source / "manifest.json")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low"), "matching_source_evidence_kind", str(source))
    if not mechanism:
        check(report["provider_provenance_complete"] and report["source_provider_provenance_complete"],
              "complete_live_source_chain", str(source))
    required.update({p.relative_to(source).as_posix(): sha(p) for p in source.rglob("*") if p.is_file()})
    check(all(hashes.get(name) == digest for name, digest in required.items()), "complete_source_dependency_baseline", sorted(set(required) - set(hashes)))
    verification = data["verification"]
    verifier = "scripts/audit_companion_revisit.py"
    check(verification.get("kind") == "trusted_repository_independent_revisit_audit"
          and verification.get("verifier") == verifier and verification.get("verifier_sha256") == verifier_files[verifier]
          and verification.get("verifier_files") == verifier_files,
          "trusted_source_verifier_identity", "Only trusted repository code executes; all archived code remains data")
    for key in ("passed", "integrity_passed", "provider_provenance_complete", "source_provider_provenance_complete", "source_is_mechanism_stub", "evidence_scope"):
        check(verification.get("audit_passed" if key == "passed" else key) == report[key], "source_verification_outcome", key)
    check(verification.get("checked_source_slots") == report["recorded_turns"]
          and verification.get("checked_model_calls") == report["model_calls"]
          and verification.get("audit_checks") == sum(report["checks"].values()), "source_verification_counts", "All twenty actual source slots and nine databases")
    return reconstruct_origins(source, data, report, hashes, old_receipts, check)


def source_tail(source, path, row):
    raw = {p.relative_to(source).as_posix(): sha(p) for p in sorted(path.parent.glob("attempt-*/calls/call-*.json"))}
    return {"source_run": source.name, "namespace": row["namespace"], "phase": row["phase"], "case": row["case"],
            "source_condition": row["condition"], "result_path": path.relative_to(source).as_posix(), "result_sha256": sha(path),
            "event_id": row["event"]["id"], "event_sha256": text_sha(encoded(row["event"])),
            "reply_present": row["event"]["assistant"] is not None, "error": row["error"], "budget_failed": row["budget_failed"],
            "raw_call_paths": list(raw), "raw_call_sha256": raw}


def source_maintenance(source, path, row):
    result = []
    for attempt in row["attempts"]:
        receipt = attempt["receipt"]
        if attempt["action"] != "review_notes" or receipt is None:
            continue
        index = attempt["index"]
        raw = path.parent / f"attempt-{index:03d}/calls/call-0001.json"
        relative = raw.relative_to(source).as_posix()
        call = read(raw)
        provider = (call.get("response") or call.get("error", {})).get("metadata", {}).get("provider_receipt_id")
        result.append({"source_run": source.name, "namespace": row["namespace"], "phase": row["phase"],
            "source_condition": row["condition"], "source_scope": row["case"],
            "result_path": path.relative_to(source).as_posix(), "result_sha256": sha(path), "attempt_index": index,
            "action_id": receipt["action_id"], "operation": receipt["operation"],
            "before_revision": receipt["before"]["revision"], "after_revision": receipt["after"]["revision"],
            "notes_changed": receipt["before"]["notes"] != receipt["after"]["notes"], "receipt": deepcopy(receipt),
            "raw_call_paths": [relative], "raw_call_sha256": {relative: sha(raw)}, "provider_receipt_id": provider,
            "visible_history_ids": deepcopy(attempt["exposure"]["visible_history_ids"]),
            "recalled_ids": deepcopy(attempt["exposure"]["recalled_ids"]), "witnesses": deepcopy(attempt["witnesses"]),
            "received_through_event_id": row["current"]["id"], "received_through_role": "user"})
    return result


def reconstruct_origins(source, data, report, hashes, old_receipts, check):
    prior = read(source / "source-data.json")
    imported = []
    for origin in prior["cases"]:
        cid = origin["case"]
        common_path = source / cid / "common/opening/result.json"
        common = read(common_path)
        for condition in SOURCE_CONDITIONS:
            paths = [common_path, source / cid / condition / "step-000/result.json", source / cid / condition / "step-001/result.json"]
            rows = [common, read(paths[1]), read(paths[2])]
            history = deepcopy(origin["history"] + [row["event"] for row in rows])
            check(rows[0]["history"] == origin["history"] and rows[1]["history"] == history[:15] and rows[2]["history"] == history[:16]
                  and rows[0]["before"] == origin["state"] and rows[1]["before"] == rows[0]["after"] and rows[2]["before"] == rows[1]["after"],
                  "actual_source_branch_chain", cid + "/" + condition)
            maintenance = [item for path, row in zip(paths, rows) for item in source_maintenance(source, path, row)]
            through = maintenance[-1]["received_through_event_id"] if maintenance else origin["note_state_through_event_id"]
            role = "user" if maintenance else origin["note_state_through_role"]
            covered = next(i for i, event in enumerate(history) if event["id"] == through)
            lag = history[covered + 1:]
            unseen = ([history[covered]] if role == "user" else []) + lag
            imported.append({"case": cid, "source_condition": condition, "scope": cid + "/" + condition,
                "history": history, "state": deepcopy(rows[-1]["after"]),
                "common_card_event_id": origin["common_card_event_id"], "closure_event_id": origin["closure_event_id"],
                "common_card_reply_present": origin["common_card_reply_present"], "closure_reply_present": origin["closure_reply_present"],
                "opening_event_id": rows[0]["event"]["id"], "feedback_event_id": rows[1]["event"]["id"], "followup_event_id": rows[2]["event"]["id"],
                "source_tail": [source_tail(source, path, row) for path, row in zip(paths, rows)],
                "archive_through_event_id": rows[-1]["event"]["id"], "note_state_through_event_id": through, "note_state_through_role": role,
                "state_lag_events": [event["id"] for event in lag],
                "unreviewed_assistant_event_ids": [event["id"] for event in unseen if event["assistant"] is not None],
                "missing_reply_event_ids": [event["id"] for event in history if event["assistant"] is None],
                "maintenance_provenance": maintenance, "inherited_maintenance_provenance": {
                    "source_run": prior["source_run"], "source_condition": origin["source_condition"],
                    "note_state_through_event_id": origin["note_state_through_event_id"], "note_state_through_role": origin["note_state_through_role"],
                    "maintenance_provenance": deepcopy(origin["maintenance_provenance"])}})
    check(imported == data["cases"], "reconstructed_eight_actual_branches", "Shared opening plus only the selected branch's actual feedback, followup and after-state")
    check([item["scope"] for item in imported] == [cid + "/" + condition for cid in CASE_IDS for condition in SOURCE_CONDITIONS],
          "eight_ordered_origins", "All actual branches, including missing replies")
    for item in imported:
        history, state = item["history"], item["state"]
        check(len(history) == len({e["id"] for e in history}) == 17, "seventeen_actual_source_events", item["scope"])
        valid = canonical_review({"kind": "tool", "tool": "review_notes", "arguments": {
            "base_revision": 0, "operation": "replace", "notes": state["notes"]}, "evidence_ids": []}, EMPTY, history, "attributed")
        check(set(state) == {"revision", "notes"} and type(state["revision"]) is int and state["revision"] >= 0 and valid is not None,
              "source_notes_have_branch_role_witnesses", item["scope"])
    return {(item["case"], item["source_condition"]): item for item in imported}, hashes, old_receipts, report


def maintenance_context(history, state, prompts):
    return {"instructions": prompts["maintenance"], "tools": [{"name": "review_notes", "description": prompts["maintenance_review"]}],
            "history": deepcopy(history[-3:]), "notes": deepcopy(state), "omitted_events": len(history) - 3}


def audit_maintenance(out, metadata, history, before, *, cap, output_tokens, mechanism, prompts, contracts, check):
    label = f"{metadata['case']}/{metadata['source_condition']}/maintenance"
    full_context = maintenance_context(history, before, prompts)
    blocked = size(full_context) > cap
    actual = read(out / "result.json") if (out / "result.json").is_file() else None
    inspection = inspect_slot(out / "attempt-000", actual, full_context, "final_decision_v1", output_tokens,
                              budget=cap, mechanism=mechanism, contracts=contracts, check=check, label=label)
    calls, decision = inspection["calls"], inspection["decision"]
    expected_paths = set() if blocked else {out / "attempt-000/calls/call-0001.json"}
    check(set(out.glob("**/call-*.json")) == expected_paths, "one_maintenance_call_or_budget_block", label)
    context = None if blocked else full_context
    error = "Complete recent maintenance evidence exceeds the fixed input budget" if blocked else None
    if decision is None and not blocked:
        error = next(((call.get("error") or {}).get("message") for call in calls if call.get("error")), None)
        if error is None:
            error = (actual or {}).get("error") or "No valid maintenance decision"
        check(isinstance(error, str) and bool(error), "maintenance_model_failure_preserved", label)
    valid, fits, receipt, arguments, witnesses, declined = False, None, None, None, [], False
    state, actions = deepcopy(before), {}
    if decision is not None:
        if decision["kind"] == "final":
            declined = True
        else:
            try:
                if decision["tool"] != "review_notes":
                    raise ValueError("Expected a review_notes action")
                arguments, witnesses = note_arguments(decision, before, context["history"])
                valid = True
                candidate = {"revision": before["revision"] + int(arguments["operation"] == "replace"), "notes": arguments["notes"]}
                if size(maintenance_context(history, candidate, prompts)) > cap:
                    raise ValueError("Complete recent maintenance evidence exceeds the fixed input budget")
                fits = True
                state = deepcopy(candidate)
                receipt = {"action_id": metadata["action_id"], "scope": metadata["case"], "operation": arguments["operation"],
                           "before": deepcopy(before), "after": deepcopy(state)}
                actions[metadata["action_id"]] = (metadata["case"], arguments, receipt)
            except ValueError as exc:
                if valid:
                    fits = False
                error = str(exc)
    row = {**metadata, "archive_history": history, "visible_history": [] if context is None else deepcopy(context["history"]),
           "before": before, "after": state, "context": context, "decision": decision, "calls": calls,
           "error": error, "budget_failed": blocked, "declined": declined, "receipt": receipt,
           "arguments": arguments, "witnesses": witnesses, "valid_review_proposal": valid,
           "candidate_fits_maintenance_envelope": fits, "state_changed": before != state,
           "notes_changed": before["notes"] != state["notes"], "dialogue_event_created": False}
    check(actual == row, "actual_single_maintenance_transaction", label)
    return {"row": row, "paths": {out / "result.json"}, "inspections": [inspection], "actions": actions,
            "result_present": actual is not None}


def maintenance_counts(rows):
    return {"assigned_positions": len(rows), "calls": sum(len(r["calls"]) for r in rows),
            "declined": sum(r["declined"] for r in rows), "valid_review_proposals": sum(r["valid_review_proposal"] for r in rows),
            "committed_reviews": sum(r["receipt"] is not None for r in rows),
            "keep_commits": sum(r["receipt"] is not None and r["arguments"]["operation"] == "keep" for r in rows),
            "replace_commits": sum(r["receipt"] is not None and r["arguments"]["operation"] == "replace" for r in rows),
            "notes_changed": sum(r["notes_changed"] for r in rows), "budget_failed_positions": sum(r["budget_failed"] for r in rows),
            "errors": sum(r["error"] is not None for r in rows), "usage": usage_counts([c for r in rows for c in r["calls"]])}


def prefix(slot):
    return f"{slot['case']}/fresh" if slot["arm"] == "fresh" else f"{slot['case']}/{slot['source_condition']}/{slot['arm']}"


def dialogue_options(instructions, fresh=False):
    return {"history_start": 0 if fresh else 17, "instructions": instructions, "allow_review": False}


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
    manifest, data = read(root / "manifest.json"), read(root / "source-data.json")
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    source = Path(source_dir).resolve() if source_dir is not None else root.parent / data["source_run"]
    mechanism, cap = manifest.get("model") == "scripted", manifest["context_bytes"]
    checks, failures = Counter(), []

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    expected_design = {"task_version": "companion_refresh_v1", "arms": [*ARMS, "fresh"], "source_conditions": list(SOURCE_CONDITIONS),
                       "planned_positions": 48, "planned_maintenance_positions": 8, "planned_dialogue_turns": 40,
                       "max_model_calls": 128, "max_maintenance_calls": 1, "max_dialogue_calls": 3,
                       "submission_contract": "final_decision_v1"}
    check(all(manifest.get(k) == v for k, v in expected_design.items()), "fixed_48_position_design", "Eight one-call maintenance slots, thirty-two source dialogues and eight fresh dialogues")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and type(cap) is int and cap > 0 and (mechanism or cap == 4096)
          and manifest.get("output_tokens_hint") == 700 and manifest.get("output_limit_enforced_by_plan_transport") is False,
          "model_context_and_output_hint", "Common model/low/budget; 700 is a hint")
    snapshot = root / "source_snapshot"
    artifacts = {p.relative_to(snapshot).as_posix(): sha(p) for p in snapshot.rglob("*") if p.is_file()}
    code = {Path(name).name: digest for name, digest in artifacts.items() if Path(name).suffix == ".py"}
    check(artifacts == manifest.get("artifact_sha256"), "frozen_artifact_inventory", "Every source byte")
    check(code == manifest.get("source_sha256") and all(name in code for name in (
        "companion_refresh.py", "companion_refresh_cases.py", "companion_refresh_source.py", "companion_initiative.py",
        "companion_initiative_memory.py", "luna_plan.py")), "frozen_source_inventory", "Runner, source, fixed material, read-only kernel and transport")
    for name, field in (("source-data.json", "source_data_sha256"), ("cases.json", "cases_sha256"),
                        ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        check(sha(root / name) == manifest.get(field), "frozen_run_artifact", name)
    prompts, contracts = frozen_prompts_initiative(root), frozen_contracts(root)
    instructions = frozen_constant(root, "companion_grounding.py", "GROUNDING_INSTRUCTIONS")
    prompts["maintenance"] = frozen_constant(root, "companion_refresh.py", "MAINTENANCE_INSTRUCTIONS")
    prompts["maintenance_review"] = frozen_constant(root, "companion_refresh.py", "MAINTENANCE_REVIEW_DESCRIPTION")
    check(manifest.get("instructions") == instructions and manifest.get("maintenance_instructions") == prompts["maintenance"]
          and manifest.get("maintenance_review_description") == prompts["maintenance_review"], "frozen_actual_interfaces", "Distinct actual maintenance opportunity and recall-only future dialogue")
    check(manifest.get("storage_namespaces") == {name: "stores/" + name for name in NAMESPACES}, "five_isolated_namespaces", "Source condition and arm bind each actual archive")
    origins, source_hashes, old_receipts, source_report = source_chain(source, data, mechanism, check)
    cases = frozen_cases(root)
    check(read(root / "cases.json") == {"cases": cases} and [c["id"] for c in cases] == list(CASE_IDS), "frozen_creative_materials", "No semantic target or host review scope enters actor prompts")
    verifier_snapshots = {p.relative_to(root).as_posix(): sha(p) for p in (root / "source-verifier").rglob("*") if p.is_file()}
    expected_verifiers = {"source-verifier/" + name: digest for name, digest in data["verification"]["verifier_files"].items()}
    check(verifier_snapshots == manifest.get("source_verifier_snapshots") == expected_verifiers, "source_verifier_snapshots", "Trusted source-verifier bytes are archived as data")
    by_id = {c["id"]: c for c in cases}
    rng, schedule = random.Random(manifest["seed"]), []
    maintenance_slots = [{"case": cid, "source_condition": condition, "arm": "refreshed", "namespace": "refreshed-" + condition,
                          "phase": "maintenance", "stage": 0, "step": None} for cid, condition in origins]
    rng.shuffle(maintenance_slots)
    schedule.extend(maintenance_slots)
    for step in range(2):
        phase = [{"case": cid, "source_condition": condition, "arm": arm, "namespace": arm + "-" + condition,
                  "phase": "dialogue", "stage": step + 1, "step": step} for cid, condition in origins for arm in ARMS]
        phase += [{"case": c["id"], "source_condition": None, "arm": "fresh", "namespace": "fresh",
                   "phase": "dialogue", "stage": step + 1, "step": step} for c in cases]
        rng.shuffle(phase)
        schedule.extend(phase)
    check(read(root / "run-order.json") == schedule, "seeded_maintenance_then_dialogue_schedule", "All eight maintenance outcomes precede the twenty first probes")
    db = {name: {"states": {}, "imports": {}, "actions": {}, "events": {}, "pending": {}} for name in NAMESPACES}
    for (cid, condition), origin in origins.items():
        for arm in ARMS:
            name = arm + "-" + condition
            db[name]["states"][cid] = deepcopy(origin["state"])
            db[name]["imports"][cid] = (deepcopy(origin["state"]), {"source_run": data["source_run"], "source_scope": origin["scope"],
                "source_condition": condition, "case": cid, "note_state_through_event_id": origin["note_state_through_event_id"],
                "note_state_through_role": origin["note_state_through_role"]})
    for case in cases:
        cid = case["id"]
        db["fresh"]["states"][cid] = deepcopy(EMPTY)
        db["fresh"]["imports"][cid] = (deepcopy(EMPTY), {"source_run": None, "case": cid, "source_scope": None})
    branches = {name: {} for name in NAMESPACES}
    rows, reviews, dialogues, inspections, paths, outcomes, recorded = [], [], [], [], set(), [], 0
    preflights, equivalence = None, {}
    for slot in schedule:
        cid, arm, condition, namespace = (slot[key] for key in ("case", "arm", "source_condition", "namespace"))
        origin = None if arm == "fresh" else origins[(cid, condition)]
        before = deepcopy(db[namespace]["states"][cid])
        if slot["phase"] == "maintenance":
            action = f"refresh/{cid}/{condition}/maintenance"
            metadata = {**slot, "source_scope": origin["scope"], "action_id": action}
            result = audit_maintenance(root / prefix(slot) / "maintenance", metadata, deepcopy(origin["history"]), before,
                cap=cap, output_tokens=manifest["output_tokens_hint"], mechanism=mechanism, prompts=prompts, contracts=contracts, check=check)
            reviews.append(result["row"])
        else:
            if preflights is None:
                preflights = {}
                for first in (item for item in schedule if item["phase"] == "dialogue" and item["step"] == 0):
                    first_origin = None if first["arm"] == "fresh" else origins[(first["case"], first["source_condition"])]
                    history = [] if first_origin is None else first_origin["history"]
                    message = by_id[first["case"]]["continuation"][0]
                    current = {"id": "dialogue-" + text_sha(f"refresh/{first['case']}/turn/0")[:12],
                               "day": message["day"], "user": message["text"], "assistant": None}
                    context, exposure, error = None, None, None
                    try:
                        context, exposure = working_context(current, history, db[first["namespace"]]["states"][first["case"]], [], [], 3,
                            cap, prompts, dialogue_options(instructions, first["arm"] == "fresh"), "archive")
                    except ValueError as exc:
                        error = str(exc)
                    digest = None if context is None else text_sha(encoded(context))
                    key = prefix(first)
                    preflights[key] = {"slot": deepcopy(first), "context": context, "exposure": exposure, "error": error, "context_sha256": digest}
                    if digest is not None:
                        equivalence.setdefault(digest, []).append(key)
            action = f"refresh/{cid}/turn/{slot['step']}"
            history = ([] if origin is None else deepcopy(origin["history"])) + deepcopy(branches[namespace].get(cid, []))
            metadata = {**slot, "source_scope": None if origin is None else origin["scope"], "action_id": action,
                        "context_options": dialogue_options(instructions, arm == "fresh"), "max_calls": 3}
            result = audit_turn(root / prefix(slot) / f"step-{slot['step']:03d}", metadata, by_id[cid]["continuation"][slot["step"]], history, before,
                cap=cap, output_tokens=manifest["output_tokens_hint"], mechanism=mechanism, prompts=prompts, contracts=contracts, check=check)
            row = result["row"]
            check(row["before"] == row["after"] and not result["actions"], "dialogue_is_readonly", prefix(slot) + f"/{slot['step']}")
            if slot["step"] == 0 and row["calls"]:
                check(row["calls"][0]["context"] == preflights[prefix(slot)]["context"], "actual_first_probe_matches_preflight", prefix(slot))
            db[namespace]["events"][action] = result["event_record"]
            db[namespace]["pending"][action] = result["pending_record"]
            branches[namespace].setdefault(cid, []).append(deepcopy(row["event"]))
            dialogues.append(row)
        row = result["row"]
        rows.append(row)
        recorded += result["result_present"]
        paths.update(result["paths"])
        inspections.extend(result["inspections"])
        db[namespace]["states"][cid] = deepcopy(row["after"])
        db[namespace]["actions"].update(result["actions"])
        outcomes.append({**slot, "result_present": result["result_present"], "calls": len(row["calls"]),
                         "error": row["error"], "budget_failed": row["budget_failed"],
                         **({"declined": row["declined"], "committed": row["receipt"] is not None, "notes_changed": row["notes_changed"]}
                            if slot["phase"] == "maintenance" else {"reply_returned": row["response_text"] is not None})})
    check(read(root / "initial-probe-inputs.json") == {"entries": preflights, "equivalence_groups": equivalence},
          "post_maintenance_actual_input_equivalence", "Hidden histories cannot differentiate identical initial inputs before actual recall")
    check(recorded == 48 and set(root.glob("**/result.json")) == paths, "exact_48_position_and_attempt_inventory", "Maintenance is not a fabricated dialogue event")
    databases = {root / "stores" / namespace / name for namespace in NAMESPACES for name in ("notes.sqlite", "conversations.sqlite", "pending.sqlite")}
    check(set((root / "stores").glob("**/*.sqlite")) == databases, "exact_fifteen_database_files", "All five namespace stores")
    verify_databases(root, db, check)
    calls = [call for row in rows for call in row["calls"]]
    raw_paths = sorted(root.glob("**/call-*.json"))
    raw_calls = [read(path) for path in raw_paths]
    check(Counter(map(encoded, calls)) == Counter(map(encoded, raw_calls)) and len(raw_calls) <= 128, "all_calls_no_hidden_retries", "Maintenance and rejected operations count")
    provider_ids = [value for item in inspections for value in item["provider_ids"]]
    issues = [value for item in inspections for value in item["issues"]]
    times = [value for item in inspections for value in item["times"]]
    sizes = [value for item in inspections for value in item["sizes"]]
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & old_receipts), "unique_new_provider_receipts", "No cross-namespace or source output reuse")
    check(all(a[1] + a[2] <= b[1] + .01 for a, b in zip(times, times[1:])), "serial_actual_request_order", "All maintenance precedes actual probes")
    check(all(sha(source / name) == digest for name, digest in source_hashes.items()), "source_unchanged_during_audit", "Read-only source chain")
    check(read(root / "progress.json") == {"finished_positions": recorded, "planned_positions": 48, "model_calls": len(calls)}, "complete_progress_inventory", "Every assigned position retained")
    review_counts, dialogue_counts = maintenance_counts(reviews), counts(dialogues)
    by_arm = {arm: counts([r for r in dialogues if r["arm"] == arm]) for arm in (*ARMS, "fresh")}
    usage = usage_counts(calls)
    provenance = not mechanism and len(provider_ids) == len(raw_calls) and bool(raw_calls) and not issues
    source_provenance = not mechanism and source_report["passed"] and source_report["provider_provenance_complete"] and source_report["source_provider_provenance_complete"]
    complete = recorded == 48 and len(raw_calls) >= 48 and not any(r["budget_failed"] for r in rows)
    level = "mechanism_only" if mechanism else "luna_pilot" if complete and provenance and not any(r["error"] for r in rows) else "incomplete_luna_pilot"
    check(summary is not None, "completed_summary", "Partial runs cannot be complete pilots")
    if summary is not None:
        groups = [(summary.get("maintenance", {}), review_counts, "maintenance"), (summary.get("dialogue", {}), dialogue_counts, "dialogue")]
        groups += [(summary.get("dialogue_by_arm", {}).get(k, {}), v, k) for k, v in by_arm.items()]
        for actual, expected, label in groups:
            check(all(actual.get(k) == v for k, v in expected.items() if k != "usage"), "recomputed_outcome_counts", label)
            check(all(actual.get("usage", {}).get(k) == v for k, v in expected["usage"].items()), "recomputed_usage", label)
        check(all(summary.get("usage", {}).get(k) == v for k, v in usage.items()), "recomputed_usage", "all maintenance and dialogue calls")
        check(summary.get("evidence_level") == level and summary.get("planned_positions") == 48 and summary.get("finished_positions") == recorded
              and summary.get("calls") == len(calls) and summary.get("verified_luna_responses") == len(provider_ids) and summary.get("source_unchanged") is True,
              "summary_evidence_and_denominators", "Declines, invalid proposals and missing replies remain included")
        check(summary.get("initial_input_equivalence_groups") == equivalence, "summary_input_equivalence", "Compare literal inputs before inferring hidden-history effects")
        check(summary.get("context_audit") == {"max_bytes": max(sizes, default=0), "over_cap": sum(n > cap for n in sizes)}, "summary_actual_context_sizes", "Maintenance and dialogue share the cap")
        check(summary.get("errors") == [{k: r[k] for k in ("case", "source_condition", "arm", "phase", "step", "error")} for r in rows if r["error"]],
              "summary_all_failure_outcomes", "No successful-maintenance-only selection")
    audited = paths | databases | set(raw_paths) | {root / name for name in (
        "manifest.json", "source-data.json", "cases.json", "run-order.json", "protocol-snapshot.md", "initial-probe-inputs.json", "progress.json", "summary.json")}
    audited.update(root / name for name in verifier_snapshots)
    audited.update(snapshot / name for name in artifacts)
    report = {"audit_version": 1, "passed": not failures and (mechanism or (provenance and source_provenance)), "integrity_passed": not failures,
              "provider_provenance_complete": provenance, "source_provider_provenance_complete": source_provenance,
              "source_is_mechanism_stub": source_report["source_is_mechanism_stub"], "full_position_schedule_completed": complete,
              "evidence_scope": level, "planned_positions": 48, "recorded_positions": recorded, "model_calls": len(raw_calls),
              "verified_model_calls": len(provider_ids), "max_context_bytes": max(sizes, default=0),
              "checks": dict(checks), "failures": failures, "unverified_provider_calls": issues,
              "maintenance": review_counts, "dialogue": dialogue_counts, "dialogue_by_arm": by_arm, "usage": usage,
              "initial_input_equivalence_groups": equivalence, "planned_position_outcomes": outcomes,
              "source_dependency_files": len(source_hashes), "source_dependency_sha256": source_hashes,
              "audited_run_file_sha256": {p.relative_to(root).as_posix(): sha(p) for p in sorted(audited) if p.is_file()},
              "audit_script_sha256": sha(Path(__file__)), "audit_dependency_sha256": {
                  "audit_companion_" + name + ".py": sha(Path(__file__).with_name("audit_companion_" + name + ".py")) for name in AUDIT_NAMES},
              "provider_evidence_form": "Saved adapter attestations and final visible projections, not independent server authentication.",
              "interpretation_limits": [
                  "Maintenance is host-scheduled; choices to keep, replace or decline are model outcomes, not evidence of autonomous timing.",
                  "Maintenance sees only three actual recent events and old exact note witnesses, never future probes or hidden full originals.",
                  "All future dialogue is recall-only; a maintenance answer or tool receipt is not a synthetic user or assistant conversation event.",
                  "A frozen note is actual memory; a hidden archive remains available through actual recall. Neither is equivalent to no history.",
                  "Identical initial inputs remain equivalent despite different hidden source-condition labels until actual recall supplies a difference.",
                  "Fresh reference material alone may generate similar themes; no correct preference, persona or emotional direction is inferred.",
                  "Quotation provenance does not establish semantic entailment, subjective feeling or a causal internal process."]}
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
        "source_provider_provenance_complete", "recorded_positions", "model_calls", "max_context_bytes", "failures")}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["integrity_passed"] else 1)
