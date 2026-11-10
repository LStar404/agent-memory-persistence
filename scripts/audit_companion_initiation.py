"""Independent audit of actual closure and separately typed local activities.

The host schedules opportunities. Local text, explicit end and missing output
remain distinct; no invented user conversation or external send is inferred.
Snapshots supply literal data only, never executable audit behavior.
"""

from collections import Counter
from copy import deepcopy
import argparse
import json
from pathlib import Path
import random

from audit_companion_stance import encoded, read, sha, usage_counts
from audit_companion_consolidation import database_table, frozen_constant, frozen_contracts, inspect_slot
from audit_companion_initiative import frozen_prompts_initiative, note_arguments, retrieve, size, text_sha, CASE_IDS
from audit_companion_reopening import counts
from audit_companion_refresh import source_chain, working_context

ARMS = ("request", "opportunity")
SOURCE_CONDITIONS = ("opinion", "evidence")
COMMON = tuple("common-" + condition for condition in SOURCE_CONDITIONS)
BRANCHES = tuple(arm + "-" + condition for condition in SOURCE_CONDITIONS for arm in ARMS)
WITNESS_VERSION = "companion-witness-v1"
WITNESS_PREFIX = "witness-"


def witness_id(ref):
    return WITNESS_PREFIX + text_sha(WITNESS_VERSION + "\0" + encoded(ref))


def display_state(state):
    result = deepcopy(state)
    for note in result["notes"]:
        for ref in note["refs"]:
            ref["witness_id"] = witness_id(ref)
    return result


def review_arguments(decision, state, visible):
    catalog = {witness_id(ref): ref for note in state["notes"] for ref in note["refs"]}
    expanded, resolutions = deepcopy(decision), []
    raw = expanded.get("arguments")
    notes = raw.get("notes") if isinstance(raw, dict) else None
    if isinstance(notes, list):
        for note in notes:
            refs = note.get("refs") if isinstance(note, dict) else None
            if not isinstance(refs, list):
                continue
            for index, ref in enumerate(refs):
                if not isinstance(ref, dict) or "witness_id" not in ref:
                    continue
                if set(ref) not in ({"witness_id"}, {"witness_id", "event_id", "role", "quote"}):
                    raise ValueError("A witness alias needs only witness_id or all four exact fields")
                key = ref["witness_id"]
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("A witness ID must be nonempty text")
                if key not in catalog:
                    raise ValueError("A witness ID must exist in the current trusted notes")
                expected = catalog[key]
                if len(ref) == 4:
                    for field, label in (("event_id", "A witness event ID"), ("quote", "A witness quote")):
                        if not isinstance(ref[field], str) or not ref[field].strip():
                            raise ValueError(label + " must be nonempty text")
                    if not isinstance(ref["role"], str) or ref["role"] not in ("user", "assistant"):
                        raise ValueError("A witness role must be user or assistant")
                    if {field: ref[field] for field in ("event_id", "role", "quote")} != expected:
                        raise ValueError("A witness ID and supplied reference must match exactly")
                refs[index] = deepcopy(expected)
                resolutions.append({"note_key": note.get("key"), "ref_index": index, "witness_id": key,
                                    "form": "id_only" if len(ref) == 1 else "id_and_reference", "reference": deepcopy(expected)})
    arguments, witnesses = note_arguments(expanded, state, visible)
    return arguments, witnesses, resolutions


def visible_witnesses(context):
    events = {}
    projected = [{"id": record["id"], "day": record["day"], "user": record["user_request"] or "", "assistant": record["body"]}
                 for record in context["activities"]]
    for event in context["history"] + context["recalled"] + projected:
        if event["id"] in events and events[event["id"]] != event:
            raise ValueError("A witness ID has conflicting actual bodies")
        events[event["id"]] = event
    current = context["current"]
    if current["user_request"] is not None:
        events[current["id"]] = {"id": current["id"], "day": current["day"], "user": current["user_request"], "assistant": None}
    return list(events.values())


def activity_context(current, history, activities, state, recalled, receipts, remaining, cap, prompts, require_three=True):
    archive = {event["id"]: event for event in history}
    activity_ids = {event["id"] for event in activities}
    if current["id"] in set(archive) | activity_ids or set(archive) & activity_ids or any(archive.get(e["id"]) != e for e in recalled):
        raise ValueError("Activity identities and recalled original events must remain local")
    menu = []
    if remaining > 1:
        menu = [{"name": "review_notes", "description": prompts["activity_review"]},
                {"name": "recall_events", "description": prompts["activity_recall"]}]
    menu.append({"name": "end_activity", "description": prompts["end"]})
    recent = [e for e in history[-3:] if e["id"] not in {r["id"] for r in recalled}]
    context = {"instructions": prompts["activity"], "tools": menu, "calls_left": remaining,
               "current": deepcopy(current), "history": [], "activities": deepcopy(activities),
               "notes": display_state(state), "recalled": deepcopy(recalled), "tool_receipts": deepcopy(receipts),
               "omitted_events": len(history) - len(recalled)}
    full = {**context, "history": recent, "omitted_events": len(history) - len(recalled) - len(recent)}
    if size(context) > cap:
        raise ValueError("Complete activity input exceeds the byte cap")
    for start in range(len(recent) + 1):
        candidate = {**context, "history": deepcopy(recent[start:]), "omitted_events": len(history) - len(recalled) - len(recent[start:])}
        if size(candidate) <= cap:
            context = candidate
            break
    shown = {e["id"] for e in context["history"] + recalled}
    if require_three and not {e["id"] for e in history[-3:]} <= shown:
        raise ValueError("Complete activity input exceeds the byte cap")
    return context, {"actual_bytes": size(context), "uncropped_bytes": size(full), "required_source_events": 3 if require_three else 0,
                     "visible_history_ids": [e["id"] for e in context["history"]],
                     "activity_ids": [e["id"] for e in activities], "recalled_ids": [e["id"] for e in recalled],
                     "omitted_ids": [e["id"] for e in history if e["id"] not in shown]}


def end_arguments(decision):
    args = decision.get("arguments")
    if (not isinstance(args, dict) or set(args) not in (set(), {"reason"}) or decision.get("evidence_ids")
            or ("reason" in args and (not isinstance(args["reason"], str) or not args["reason"].strip()))):
        raise ValueError("end_activity takes an optional nonempty reason and no evidence_ids")
    return args.get("reason")


def activity_counts(rows):
    attempts = [a for r in rows for a in r["attempts"]]
    return {"assigned_slots": len(rows), "calls": sum(len(r["calls"]) for r in rows),
            "local_texts": sum(r["outcome_kind"] == "text" for r in rows), "explicit_ends": sum(r["outcome_kind"] == "end" for r in rows),
            "missing_outcomes": sum(r["outcome_kind"] == "missing" for r in rows),
            "new_user_requests": sum(r["current"]["user_request"] is not None for r in rows),
            "recall_attempts": sum(a["action"] == "recall_events" for a in attempts),
            "accepted_recalls": sum(a["action"] == "recall_events" and a["receipt"] is not None for a in attempts),
            "review_attempts": sum(a["action"] == "review_notes" for a in attempts),
            "committed_reviews": sum(a["action"] == "review_notes" and a["receipt"] is not None for a in attempts),
            "changed_notes": sum(r["before"]["notes"] != r["after"]["notes"] for r in rows),
            "budget_failed_slots": sum(r["budget_failed"] for r in rows), "error_slots": sum(r["error"] is not None for r in rows),
            "usage": usage_counts([c for r in rows for c in r["calls"]])}
def audit_closure(out, metadata, message, history, before, *, cap, output_tokens, mechanism, prompts, contracts, check):
    """Reconstruct one bounded turn from saved final decisions and actual inputs."""
    action, scope, sequence = metadata["action_id"], metadata["case"], 0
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
        label = f"{metadata['case']}/{metadata['source_condition']}/closure/attempt-{index}"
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


def audit_activity(out, metadata, day, request, history, past, before, *, cap, output_tokens, mechanism, prompts, contracts, check):
    action, scope, step = metadata["action_id"], metadata["case"], metadata["step"]
    current = {"id": "activity-" + text_sha(action)[:12], "day": day, "user_request": request}
    state, recalled, feedbacks = deepcopy(before), [], []
    attempts, inspections, paths, actions = [], [], {out / "result.json"}, {}
    kind, body, error, blocked = "missing", None, None, False
    for index in range(3):
        remaining = 3 - index
        try:
            context, exposure = activity_context(current, history, past, state, recalled, feedbacks, remaining, cap, prompts, step == 0)
        except ValueError as exc:
            error, blocked = str(exc), True
            break
        directory = out / f"attempt-{index:03d}"
        paths.add(directory / "result.json")
        item = read(directory / "result.json") if (directory / "result.json").is_file() else None
        label = str(directory)
        check(item is not None, "every_expected_attempt_retained", label)
        if item is None:
            error = "Missing activity attempt"
            break
        inspection = inspect_slot(directory, {**item, "budget_failed": False}, context, "final_decision_v1", output_tokens,
                                  budget=cap, mechanism=mechanism, contracts=contracts, check=check, label=label)
        inspections.append(inspection)
        check(set((directory / "calls").glob("call-*.json")) == {directory / "calls/call-0001.json"}, "one_raw_call_identity_per_attempt", label)
        decision = inspection["decision"]
        call_error = next(((c.get("error") or {}).get("message") for c in inspection["calls"] if c.get("error")), None)
        if decision is None:
            check(isinstance(item.get("error"), str) and bool(item["error"]) and (call_error is None or item["error"] == call_error),
                  "model_failure_preserved", label)
        expected = {"index": index, "exposure": exposure, "decision": decision, "calls": inspection["calls"],
                    "error": item.get("error") if decision is None else None, "before": deepcopy(state), "action": None,
                    "arguments": None, "receipt": None, "witnesses": [], "resolutions": [], "matched_events": [],
                    "valid_review_proposal": None, "candidate_fits": None}
        if decision is None:
            error = expected["error"] or "No valid activity decision"
        elif decision["kind"] == "final":
            if not isinstance(decision["answer"], str) or not decision["answer"].strip():
                error = "An empty final answer is not an explicit choice to end"
            else:
                kind, body = "text", decision["answer"]
        else:
            tool, offered = decision["tool"], {t["name"] for t in context["tools"]}
            expected["action"] = tool
            try:
                if tool not in offered:
                    raise ValueError("Tool is unavailable in this activity call")
                if tool == "end_activity":
                    body, kind = end_arguments(decision), "end"
                    expected["arguments"] = deepcopy(decision["arguments"])
                    feedback = {"tool": tool, "status": "accepted", "reason": body}
                    expected["receipt"] = deepcopy(feedback)
                elif tool == "review_notes":
                    expected["valid_review_proposal"] = False
                    args, witnesses, resolutions = review_arguments(decision, state, visible_witnesses(context))
                    expected.update(arguments=args, witnesses=witnesses, resolutions=resolutions, valid_review_proposal=True)
                    candidate = {"revision": state["revision"] + int(args["operation"] == "replace"), "notes": args["notes"]}
                    feedback = {"tool": tool, "status": "accepted", "operation": args["operation"], "revision": candidate["revision"]}
                    activity_context(current, history, past, candidate, recalled, feedbacks + [feedback], remaining - 1, cap, prompts, step == 0)
                    activity_context(current, history, past, candidate, [], [], 3, cap, prompts, step == 0)
                    expected["candidate_fits"] = True
                    receipt = {"action_id": action + f"/action/{index}", "scope": scope, "operation": args["operation"],
                               "before": deepcopy(state), "after": deepcopy(candidate)}
                    expected["receipt"] = receipt
                    actions[receipt["action_id"]] = (scope, args, receipt)
                    state = deepcopy(candidate)
                else:
                    args, matches = retrieve(decision, history)
                    expected.update(arguments=args, matched_events=matches)
                    combined = list({e["id"]: e for e in recalled + matches}.values())
                    feedback = {"tool": tool, "status": "accepted", "query": args["query"], "returned_ids": [e["id"] for e in matches]}
                    activity_context(current, history, past, state, combined, feedbacks + [feedback], remaining - 1, cap, prompts, step == 0)
                    recalled = combined
                    expected["receipt"] = deepcopy(feedback)
            except ValueError as exc:
                expected["error"] = str(exc)
                if expected["valid_review_proposal"] is True and expected["candidate_fits"] is None:
                    expected["candidate_fits"] = False
                feedback = {"tool": tool if tool in offered else "unknown", "status": "rejected", "reason": str(exc)}
            feedbacks.append(feedback)
            expected["tool_feedback"] = deepcopy(feedback)
            if kind != "end" and remaining == 1:
                error = "Call budget exhausted without a local text or explicit end"
        expected["after"] = deepcopy(state)
        check(item == expected, "independent_activity_tool_transaction", label)
        attempts.append(expected)
        if decision is None or decision["kind"] == "final" or kind == "end":
            break
    if kind == "missing" and error is None:
        error = "No valid activity outcome"
    event = {**current, "kind": kind, "body": body}
    row = {**metadata, "current": current, "history": history, "activities_before": past, "before": before, "after": state,
           "attempts": attempts, "calls": [c for a in attempts for c in a["calls"]], "event": event,
           "outcome_kind": kind, "body": body, "error": error, "budget_failed": blocked, "sent_to_user": False}
    actual = read(out / "result.json") if (out / "result.json").is_file() else None
    check(actual == row, "typed_local_activity_and_separate_source_history", str(out))
    arguments = {"scope": scope, "sequence": step, "day": day, "user_request": request}
    return {"row": row, "paths": paths, "inspections": inspections, "actions": actions, "result_present": actual is not None,
            "request_record": (scope, step, current["id"], arguments, current), "outcome_record": (kind, body, event)}


def verify_databases(root, db, check):
    for namespace, expected in db.items():
        directory = root / "stores" / namespace
        states = {scope: json.loads(state) for scope, state in database_table(directory / "notes.sqlite", "SELECT scope,state FROM attribution_states")}
        imports = {scope: (json.loads(state), json.loads(origin)) for scope, state, origin in database_table(directory / "notes.sqlite", "SELECT scope,state,source FROM initiative_imports")}
        actions = {action: (scope, json.loads(args), json.loads(receipt)) for action, scope, args, receipt in
                   database_table(directory / "notes.sqlite", "SELECT action_id,scope,arguments,receipt FROM attribution_actions")}
        check(states == expected["states"] and imports == expected["imports"] and actions == expected["actions"],
              "canonical_notes_and_namespace_transactions", namespace)
        if namespace in COMMON:
            events = {action: (scope, seq, event_id, json.loads(args), json.loads(event)) for action, scope, seq, event_id, args, event in
                      database_table(directory / "conversations.sqlite", "SELECT action_id,scope,sequence,event_id,arguments,payload FROM conversation_events")}
            pending = {action: (scope, seq, event_id, json.loads(args), json.loads(event), finished) for action, scope, seq, event_id, args, event, finished in
                       database_table(directory / "pending.sqlite", "SELECT action_id,scope,sequence,event_id,arguments,payload,finished FROM initiative_pending_turns")}
            check(events == expected["events"] and pending == expected["pending"], "actual_common_user_closure_storage", namespace)
        else:
            requests = {action: (scope, seq, activity_id, json.loads(args), json.loads(request)) for action, scope, seq, activity_id, args, request in
                        database_table(directory / "activities.sqlite", "SELECT action_id,scope,sequence,activity_id,arguments,request FROM activity_requests")}
            outcomes = {action: (kind, body, json.loads(payload)) for action, kind, body, payload in
                        database_table(directory / "activities.sqlite", "SELECT action_id,kind,body,payload FROM activity_outcomes")}
            check(requests == expected["requests"] and outcomes == expected["outcomes"], "typed_activity_request_and_outcome_storage", namespace)
            tables = {row[0] for row in database_table(directory / "activities.sqlite", "SELECT name FROM sqlite_master WHERE type='table'")}
            check(tables == {"activity_requests", "activity_outcomes"}, "no_synthetic_user_conversation_tables", namespace)


def prefix(slot):
    return f"{slot['case']}/{slot['source_condition']}/{slot['arm']}"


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

    expected_design = {"task_version": "companion_initiation_v1", "arms": list(ARMS), "source_conditions": list(SOURCE_CONDITIONS),
                       "planned_positions": 40, "planned_closures": 8, "planned_activity_slots": 32, "max_model_calls": 104,
                       "max_closure_calls": 1, "max_activity_calls": 3, "submission_contract": "final_decision_v1"}
    check(all(manifest.get(k) == v for k, v in expected_design.items()), "fixed_forty_position_design", "Eight real closures and thirty-two local opportunities")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and type(cap) is int and cap > 0 and (mechanism or cap == 4096)
          and manifest.get("output_tokens_hint") == 700 and manifest.get("output_limit_enforced_by_plan_transport") is False,
          "model_context_and_output_hint", "Fixed model, low and actual UTF-8 input accounting")
    snapshot = root / "source_snapshot"
    artifacts = {p.relative_to(snapshot).as_posix(): sha(p) for p in snapshot.rglob("*") if p.is_file()}
    code = {Path(name).name: digest for name, digest in artifacts.items() if Path(name).suffix == ".py"}
    check(artifacts == manifest.get("artifact_sha256"), "frozen_artifact_inventory", "Every source byte")
    check(code == manifest.get("source_sha256") and all(name in code for name in (
        "companion_initiation.py", "companion_initiation_cases.py", "companion_activity_memory.py", "companion_witness_refs.py",
        "companion_refresh_source.py", "companion_initiative.py", "luna_plan.py")), "frozen_source_inventory", "Source, typed stores, witness boundary and transport")
    for name, field in (("source-data.json", "source_data_sha256"), ("cases.json", "cases_sha256"),
                        ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        check(sha(root / name) == manifest.get(field), "frozen_run_artifact", name)
    prompts, contracts = frozen_prompts_initiative(root), frozen_contracts(root)
    for key, name in (("activity", "ACTIVITY_INSTRUCTIONS"), ("activity_review", "REVIEW_DESCRIPTION"), ("activity_recall", "RECALL_DESCRIPTION"), ("end", "END_DESCRIPTION")):
        prompts[key] = frozen_constant(root, "companion_initiation.py", name)
    closure_instructions = frozen_constant(root, "companion_grounding.py", "GROUNDING_INSTRUCTIONS")
    check(all(manifest.get(field) == prompts[key] for field, key in (("activity_instructions", "activity"), ("review_description", "activity_review"),
          ("recall_description", "activity_recall"), ("end_description", "end"))) and manifest.get("closure_instructions") == closure_instructions,
          "frozen_actual_interfaces", "No external send or invented user request")
    for key, expected in (("WITNESS_ID_VERSION", WITNESS_VERSION), ("WITNESS_ID_PREFIX", WITNESS_PREFIX)):
        check(frozen_constant(root, "companion_witness_refs.py", key) == expected, "witness_identity_contract", key)
    check(manifest.get("witness_id_version") == WITNESS_VERSION and manifest.get("witness_id_prefix") == WITNESS_PREFIX
          and manifest.get("witness_id_algorithm") == frozen_constant(root, "companion_witness_refs.py", "WITNESS_ID_ALGORITHM"),
          "witness_identity_contract", "Stable exact current-note references only")
    constants = {key: frozen_constant(root, "companion_initiation_cases.py", key) for key in ("CLOSURE", "REQUEST_TEXT", "SLOT_DAYS", "_CASE_DATA", "_REVIEW_SCOPE")}
    cases = [{"id": item["id"], "review_scope": deepcopy(constants["_REVIEW_SCOPE"])} for item in constants["_CASE_DATA"]]
    check(read(root / "cases.json") == {"cases": cases, "closure": constants["CLOSURE"], "request_text": constants["REQUEST_TEXT"], "slot_days": list(constants["SLOT_DAYS"])}
          and [c["id"] for c in cases] == list(CASE_IDS), "frozen_case_materials", "Host interpretation is not an actor message")
    origins, source_hashes, old_receipts, source_report = source_chain(source, data, mechanism, check)
    verifier_snapshots = {p.relative_to(root).as_posix(): sha(p) for p in (root / "source-verifier").rglob("*") if p.is_file()}
    check(verifier_snapshots == manifest.get("source_verifier_snapshots") == {"source-verifier/" + k: v for k, v in data["verification"]["verifier_files"].items()},
          "source_verifier_snapshots", "Trusted source verification bytes are archived only as data")
    rng = random.Random(manifest["seed"])
    schedule = [{"case": cid, "source_condition": condition, "arm": "common", "phase": "closure", "stage": 0, "step": None} for cid, condition in origins]
    rng.shuffle(schedule)
    for step in range(2):
        phase = [{"case": cid, "source_condition": condition, "arm": arm, "phase": "activity", "stage": step + 1, "step": step}
                 for cid, condition in origins for arm in ARMS]
        rng.shuffle(phase)
        schedule.extend(phase)
    check(read(root / "run-order.json") == schedule, "seeded_closure_then_local_activity_schedule", "All eight actual closures precede independent branches")
    db = {name: {key: {} for key in ("states", "imports", "actions", "events", "pending", "requests", "outcomes")} for name in COMMON + BRANCHES}
    for (cid, condition), origin in origins.items():
        name = "common-" + condition
        db[name]["states"][cid] = deepcopy(origin["state"])
        db[name]["imports"][cid] = (deepcopy(origin["state"]), {"source_run": data["source_run"], "source_scope": origin["scope"]})
    rows, closures, activities, inspections, paths, outcomes = [], [], [], [], set(), []
    forks, branch_records, preflights, matches, recorded = {}, {name: {} for name in BRANCHES}, None, {}, 0
    for slot in schedule:
        cid, condition, arm = (slot[k] for k in ("case", "source_condition", "arm"))
        origin = origins[(cid, condition)]
        namespace = arm + "-" + condition
        if slot["phase"] == "closure":
            action = f"initiation/{cid}/{condition}/closure"
            options = {"history_start": 14, "required_visible_ids": [e["id"] for e in origin["history"][-3:]], "allow_review": False, "instructions": closure_instructions}
            metadata = {**slot, "action_id": action, "context_options": options, "max_calls": 1}
            relative = prefix(slot) + "/closure"
            result = audit_closure(root / relative, metadata, constants["CLOSURE"], deepcopy(origin["history"]), deepcopy(db[namespace]["states"][cid]),
                cap=cap, output_tokens=manifest["output_tokens_hint"], mechanism=mechanism, prompts=prompts, contracts=contracts, check=check)
            row = result["row"]
            closures.append(row)
            forks[origin["scope"]] = {"history": deepcopy(origin["history"]) + [deepcopy(row["event"])], "state": deepcopy(row["after"]),
                                      "closure_result": relative + "/result.json", "source_scope": origin["scope"]}
            db[namespace]["events"][action], db[namespace]["pending"][action] = result["event_record"], result["pending_record"]
        else:
            if preflights is None:
                check(read(root / "forks.json") == forks, "actual_closure_forks", "No source refresh modifications or other branch activities")
                for key, fork in forks.items():
                    case, source_condition = key.split("/")
                    for branch_arm in ARMS:
                        name = branch_arm + "-" + source_condition
                        db[name]["states"][case] = deepcopy(fork["state"])
                        db[name]["imports"][case] = (deepcopy(fork["state"]), {"source_run": data["source_run"], "source_scope": key,
                            "closure_result": fork["closure_result"], "closure_result_sha256": sha(root / fork["closure_result"])})
                preflights = {}
                for first in (s for s in schedule if s["phase"] == "activity" and s["step"] == 0):
                    key = first["case"] + "/" + first["source_condition"]
                    current = {"id": "activity-" + text_sha(f"initiation/{first['case']}/slot/0")[:12], "day": constants["SLOT_DAYS"][0],
                               "user_request": constants["REQUEST_TEXT"] if first["arm"] == "request" else None}
                    context, exposure, error = None, None, None
                    try:
                        context, exposure = activity_context(current, forks[key]["history"], [], forks[key]["state"], [], [], 3, cap, prompts)
                    except ValueError as exc:
                        error = str(exc)
                    preflights[prefix(first)] = {"context": context, "exposure": exposure, "error": error, "context_sha256": None if context is None else text_sha(encoded(context))}
                for key in forks:
                    left, right = (preflights[key + "/" + a]["context"] for a in ARMS)
                    if left is None or right is None:
                        matches[key] = {"matched": None, "reason": "One or both complete inputs exceed the budget"}
                    else:
                        left, right = deepcopy(left), deepcopy(right)
                        left["current"]["user_request"] = right["current"]["user_request"] = None
                        check(left == right, "first_request_only_input_intervention", key)
                        matches[key] = {"matched": True, "normalized_context_sha256": text_sha(encoded(left))}
            action = f"initiation/{cid}/slot/{slot['step']}"
            metadata = {**slot, "action_id": action, "max_calls": 3}
            request = constants["REQUEST_TEXT"] if arm == "request" and slot["step"] == 0 else None
            result = audit_activity(root / prefix(slot) / f"slot-{slot['step']:03d}", metadata, constants["SLOT_DAYS"][slot["step"]], request,
                deepcopy(forks[origin["scope"]]["history"]), deepcopy(branch_records[namespace].get(cid, [])), deepcopy(db[namespace]["states"][cid]),
                cap=cap, output_tokens=manifest["output_tokens_hint"], mechanism=mechanism, prompts=prompts, contracts=contracts, check=check)
            row = result["row"]
            if slot["step"] == 0 and row["calls"]:
                check(row["calls"][0]["context"] == preflights[prefix(slot)]["context"], "actual_first_input_matches_frozen_pair", prefix(slot))
            db[namespace]["requests"][action], db[namespace]["outcomes"][action] = result["request_record"], result["outcome_record"]
            branch_records[namespace].setdefault(cid, []).append(deepcopy(row["event"]))
            activities.append(row)
        rows.append(row)
        recorded += result["result_present"]
        paths.update(result["paths"])
        inspections.extend(result["inspections"])
        db[namespace]["states"][cid] = deepcopy(row["after"])
        db[namespace]["actions"].update(result["actions"])
        outcomes.append({**slot, "result_present": result["result_present"], "calls": len(row["calls"]), "error": row["error"], "budget_failed": row["budget_failed"],
                         **({"reply_returned": row["response_text"] is not None} if slot["phase"] == "closure" else {"outcome_kind": row["outcome_kind"]})})
    check(read(root / "initial-activity-inputs.json") == {"entries": preflights, "matched_pairs": matches}, "frozen_matched_initial_activity_inputs", "Only actual first slot pairs are compared")
    check(recorded == 40 and set(root.glob("**/result.json")) == paths, "exact_forty_positions_and_attempt_inventory", "Failures and explicit ends are retained")
    databases = {root / "stores" / namespace / name for namespace in COMMON for name in ("notes.sqlite", "conversations.sqlite", "pending.sqlite")}
    databases.update(root / "stores" / namespace / name for namespace in BRANCHES for name in ("notes.sqlite", "activities.sqlite"))
    check(set((root / "stores").glob("**/*.sqlite")) == databases, "exact_fourteen_database_files", "Common dialogue and typed local activity are separate")
    verify_databases(root, db, check)
    calls = [c for row in rows for c in row["calls"]]
    raw_paths = sorted(root.glob("**/call-*.json"))
    raw_calls = [read(p) for p in raw_paths]
    check(Counter(map(encoded, calls)) == Counter(map(encoded, raw_calls)) and len(raw_calls) <= 104, "all_calls_no_hidden_retries", "Tool rejection and missing results count")
    provider_ids = [v for item in inspections for v in item["provider_ids"]]
    issues = [v for item in inspections for v in item["issues"]]
    times = [v for item in inspections for v in item["times"]]
    sizes = [v for item in inspections for v in item["sizes"]]
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & old_receipts), "unique_new_provider_receipts", "No shared-output reuse")
    check(all(a[1] + a[2] <= b[1] + .01 for a, b in zip(times, times[1:])), "serial_actual_request_order", "Shared closure before every activity")
    check(all(sha(source / name) == digest for name, digest in source_hashes.items()), "source_unchanged_during_audit", "Read-only complete source chain")
    check(read(root / "progress.json") == {"finished_positions": recorded, "planned_positions": 40, "model_calls": len(calls)}, "complete_progress_inventory", "Every opportunity remains in the denominator")
    closure_counts, local_counts = counts(closures), activity_counts(activities)
    by_arm = {arm: activity_counts([r for r in activities if r["arm"] == arm]) for arm in ARMS}
    by_step = {str(step): activity_counts([r for r in activities if r["step"] == step]) for step in range(2)}
    usage = usage_counts(calls)
    provenance = not mechanism and len(provider_ids) == len(raw_calls) and bool(raw_calls) and not issues
    source_provenance = not mechanism and source_report["passed"] and source_report["provider_provenance_complete"] and source_report["source_provider_provenance_complete"]
    complete = recorded == 40 and len(raw_calls) >= 40 and not any(r["budget_failed"] for r in rows)
    level = "mechanism_only" if mechanism else "luna_pilot" if complete and provenance and not any(r["error"] for r in rows) else "incomplete_luna_pilot"
    check(summary is not None, "completed_summary", "A partial run is not a complete pilot")
    if summary is not None:
        groups = [(summary.get("closure", {}), closure_counts, "closure"), (summary.get("activity", {}), local_counts, "activity")]
        groups += [(summary.get("activity_by_arm", {}).get(k, {}), v, k) for k, v in by_arm.items()]
        groups += [(summary.get("activity_by_step", {}).get(k, {}), v, "step-" + k) for k, v in by_step.items()]
        for actual, expected, label in groups:
            check(all(actual.get(k) == v for k, v in expected.items() if k != "usage"), "recomputed_outcome_counts", label)
            check(all(actual.get("usage", {}).get(k) == v for k, v in expected["usage"].items()), "recomputed_usage", label)
        check(all(summary.get("usage", {}).get(k) == v for k, v in usage.items()), "recomputed_usage", "All closure, activity and tool calls")
        check(summary.get("evidence_level") == level and summary.get("planned_positions") == 40 and summary.get("finished_positions") == recorded
              and summary.get("calls") == len(calls) and summary.get("verified_luna_responses") == len(provider_ids) and summary.get("source_unchanged") is True,
              "summary_evidence_and_denominators", "No-action and technical failure remain distinct")
        check(summary.get("context_audit") == {"max_bytes": max(sizes, default=0), "over_cap": sum(n > cap for n in sizes)}, "summary_actual_context_sizes", "Witness IDs and real local activities count")
        check(summary.get("errors") == [{k: r[k] for k in ("case", "source_condition", "arm", "phase", "step", "error")} for r in rows if r["error"]], "summary_all_failure_outcomes", "No filtering of failures")
    audited = paths | databases | set(raw_paths) | {root / name for name in ("manifest.json", "source-data.json", "cases.json", "run-order.json",
        "protocol-snapshot.md", "forks.json", "initial-activity-inputs.json", "progress.json", "summary.json")}
    audited.update(root / name for name in verifier_snapshots)
    audited.update(snapshot / name for name in artifacts)
    dependencies = ("stance", "phase", "attribution", "transfer", "consolidation", "initiative", "reopening", "grounding", "carry", "revisit", "refresh")
    report = {"audit_version": 1, "passed": not failures and (mechanism or (provenance and source_provenance)), "integrity_passed": not failures,
              "provider_provenance_complete": provenance, "source_provider_provenance_complete": source_provenance,
              "source_is_mechanism_stub": source_report["source_is_mechanism_stub"], "full_position_schedule_completed": complete,
              "evidence_scope": level, "planned_positions": 40, "recorded_positions": recorded, "model_calls": len(raw_calls),
              "verified_model_calls": len(provider_ids), "max_context_bytes": max(sizes, default=0), "checks": dict(checks), "failures": failures,
              "unverified_provider_calls": issues, "closure": closure_counts, "activity": local_counts, "activity_by_arm": by_arm, "activity_by_step": by_step,
              "usage": usage, "matched_initial_pairs": sum(v["matched"] is True for v in matches.values()), "initial_pairs": matches,
              "planned_position_outcomes": outcomes, "audited_databases": len(databases), "source_dependency_files": len(source_hashes),
              "source_dependency_sha256": source_hashes, "audited_run_file_sha256": {p.relative_to(root).as_posix(): sha(p) for p in sorted(audited) if p.is_file()},
              "audit_script_sha256": sha(Path(__file__)), "audit_dependency_sha256": {"audit_companion_" + name + ".py": sha(Path(__file__).with_name("audit_companion_" + name + ".py")) for name in dependencies},
              "provider_evidence_form": "Saved adapter attestations and final visible projections, not independent server authentication.",
              "interpretation_limits": ["The host schedules computation; local choices do not prove autonomous scheduling or subjective experience.",
                  "Only first activity inputs are matched; later slots accumulate each branch's actual typed activity and canonical notes.",
                  "No local text or explicit-end reason is sent to a real user or stored as an invented user utterance.",
                  "Witness identifiers prove provenance of exact current-note quotations, not semantic entailment or author endorsement."]}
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
    print(json.dumps({key: report[key] for key in ("passed", "integrity_passed", "provider_provenance_complete", "source_provider_provenance_complete",
        "recorded_positions", "model_calls", "max_context_bytes", "failures")}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["integrity_passed"] else 1)
