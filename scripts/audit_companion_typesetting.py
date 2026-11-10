"""Independently replay actual text edits, codepoint layout and all assigned slots.

No model calls, production context/transition imports, or execution of archived
Python. Provider checks concern retained adapter records, not a second server
authentication. Creative quality and subjective experience are not certified.
"""

from collections import Counter
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_companion_consolidation import database_table, frozen_constant, frozen_contracts, inspect_slot
from audit_companion_stance import encoded, provider_verified, read, sha, usage_counts


ARMS = ("process", "artifact")
CASE_IDS = ("c01", "c02", "c03", "c04")


def digest(value):
    return hashlib.sha256(encoded(value).encode("utf-8")).hexdigest()


def wrapped_lines(text, width):
    """Codepoint wrapping, preserving LF-delimited blank and trailing lines."""
    if not isinstance(text, str) or type(width) is not int or width < 1:
        raise ValueError("Text and a positive integer codepoint width are required")
    lines = []
    for paragraph in text.split("\n"):
        lines.extend(paragraph[start:start + width] for start in range(0, len(paragraph), width)) if paragraph else lines.append("")
    return lines


def snapshot_checks(root, manifest, check):
    snapshot = root / "source_snapshot"
    artifacts = {p.relative_to(snapshot).as_posix(): sha(p) for p in snapshot.rglob("*") if p.is_file()}
    code = {Path(name).name: value for name, value in artifacts.items() if Path(name).suffix == ".py"}
    check(artifacts == manifest.get("artifact_sha256") and code == manifest.get("source_sha256"),
          "frozen_inventory", "All snapshotted bytes; no archived Python is executed")
    check(all(name in code for name in ("companion_typesetting.py", "models.py", "lifespan.py", "luna_plan.py", "luna.py")),
          "required_sources", "Runtime, serialization, model and transport snapshots")
    for filename, key in (("cases.json", "cases_sha256"), ("source-data.json", "source_data_sha256"),
                          ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        check((root / filename).is_file() and sha(root / filename) == manifest.get(key), "frozen_hash", filename)


def check_usage(call, check, label):
    usage = (call.get("response") or call.get("error", {})).get("usage") or {}
    values = [usage.get(key) for key in ("input_tokens", "output_tokens")]
    valid = (usage.get("source") in ("reported", "scripted", "unknown")
             and all(value is None or (type(value) is int and value >= 0) for value in values))
    if usage.get("source") == "unknown":
        valid = valid and values == [None, None]
    check(valid, "retained_usage_schema", label)


def run_inventory(root):
    """Bind current files, including already present post-run reviews, once."""
    return {p.relative_to(root).as_posix(): sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and p.name != "independent-audit.json"}


def identity(value):
    return "e-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def position_path(slot):
    return (f"{slot['case_id']}/shared/slot-{slot['step']:03d}" if slot["phase"] == "shared" else
            f"{slot['case_id']}/{slot['arm']}/repeat-{slot['repeat']:03d}")


def current_for(cid, phase, step, state, prompts):
    return {"id": identity(f"typesetting-v1/{cid}/{phase}/{step if phase == 'shared' else 0}"), "day": 0,
        "user_request": prompts["INVITATION"] if phase == "shared" and step == 0 else None,
        "notice": None if phase == "shared" and step == 0 else prompts["NARROW_NOTICE"] if phase == "shared" else prompts["LATER_NOTICE"],
        **deepcopy(state), "layout": wrapped_lines(state["artifact"]["text"], state["width"])}


def context_for(current, memory, activity, prompts):
    return {"instructions": prompts["INSTRUCTIONS"], "setting": prompts["SETTING"], "tools": deepcopy(prompts["TOOLS"]),
            "layout_rule": prompts["LAYOUT_RULE"], "memory": deepcopy(memory), "activity": deepcopy(activity), "current": deepcopy(current)}


def exposure(context, cap):
    size = len(encoded(context).encode("utf-8"))
    return {"context": deepcopy(context), "sha256": digest(context), "bytes": size,
            "error": {"kind": "input_budget_exceeded", "bytes": size, "cap": cap} if size > cap else None}


def transition(decision, before):
    after = deepcopy(before)
    if decision["kind"] == "final":
        return after, {"kind": "final", "text": decision["answer"]}, "final"
    tool, args = decision["tool"], decision["arguments"]
    values = {key: value for key, value in args.items() if key not in ("refs", "evidence_ids")}
    error = None
    if tool == "set_text" and set(values) == {"text"}:
        text = values["text"]
        if (not isinstance(text, str) or len(text.encode("utf-8")) > 180
                or any(character in text for character in "\r\v\f\x85\u2028\u2029")):
            error = "set_text requires at most 180 UTF8 bytes and LF-only newlines"
        else:
            after["artifact"].update(text=text, revision=before["artifact"]["revision"] + 1)
            result = {"revision": after["artifact"]["revision"], "layout": wrapped_lines(text, after["width"])}
    elif tool == "preview" and not values:
        result = {"layout": wrapped_lines(after["artifact"]["text"], after["width"])}
    elif tool == "end_activity" and set(values) <= {"reason"} and isinstance(values.get("reason", ""), str):
        return after, {"kind": "tool_result", "tool": tool, "arguments": deepcopy(args), "result": {"ended": True}}, "end_activity"
    else:
        error = "Unknown action or invalid arguments"
    if error is not None:
        return deepcopy(before), {"kind": "rejected", "tool": tool, "arguments": deepcopy(args), "error": error}, None
    return after, {"kind": "tool_result", "tool": tool, "arguments": deepcopy(args), "result": result}, None


def displayed_event(event):
    kind = event["kind"]
    if kind in ("tool_result", "rejected"):
        key = "result" if kind == "tool_result" else "error"
        return {"action": {event["tool"]: deepcopy(event["arguments"])}, key: deepcopy(event[key])}
    if kind == "final":
        return {"final": event["text"]}
    if kind in ("missing", "input_budget_exceeded"):
        return {kind: deepcopy(event["error"])}
    if kind == "host_budget_end":
        return {kind: True}
    raise ValueError("Opening is not duplicated in the displayed action trace")


def count_rows(rows):
    calls = [call for row in rows for call in row["calls"]]
    events = [event for row in rows for event in row["events"]]
    changes = 0
    for row in rows:
        prior = row["state_before"]["artifact"]["text"]
        for event in row["events"]:
            if event["kind"] == "tool_result" and event.get("tool") == "set_text":
                following = event["arguments"]["text"]
                changes += following != prior
                prior = following
    return {"positions": len(rows), "calls": len(calls), "unknown_calls": sum(call.get("response") is None for call in calls),
        "terminals": {name: sum(row["terminal"] == name for row in rows) for name in
                      ("final", "end_activity", "host_budget_end", "missing", "input_budget_exceeded")},
        "set_text": sum(event.get("tool") == "set_text" and event["kind"] == "tool_result" for event in events),
        "changed_text": changes,
        "previews": sum(event.get("tool") == "preview" and event["kind"] == "tool_result" for event in events),
        "rejected": sum(event["kind"] == "rejected" for event in events), "usage": usage_counts(calls)}


def audit(root, *, write_report=True):
    root = Path(root).resolve()
    manifest, cases, source = (read(root / name) for name in ("manifest.json", "cases.json", "source-data.json"))
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    cap, mechanism = manifest["context_bytes"], manifest.get("model") == "scripted"
    checks, failures = Counter(), []

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    check(manifest.get("task_version") == "companion_typesetting_v1" and manifest.get("arms") == list(ARMS)
          and manifest.get("planned_positions") == 24 and manifest.get("max_model_calls") == 72
          and manifest.get("max_calls_per_slot") == 3 and manifest.get("independent_repeats") == 2
          and manifest.get("submission_contract") == "final_decision_v1", "fixed_design", "Eight shared slots and sixteen independent revisits")
    check(type(cap) is int and cap > 0 and type(manifest.get("seed")) is int
          and manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and (mechanism or (cap == 4096 and manifest.get("output_tokens_hint") == 500))
          and manifest.get("output_hard_limit") is False, "model_and_budget", "Exact live model/effort and actual byte cap")
    snapshot_checks(root, manifest, check)
    expected_cases = {"schema": "companion_typesetting_cases_v1", "cases": [{"id": cid, "width": 8 if index < 2 else 12}
                      for index, cid in enumerate(CASE_IDS)], "initial_width": 16}
    check(cases == expected_cases and list(frozen_constant(root, "companion_typesetting.py", "CASES")) == cases["cases"],
          "fixed_cases", "Four fresh works with prespecified host widths")
    check(source.get("source_files") == {} and source.get("external_source") is False
          and source.get("kind") == "new_prespecified_fictional_cohort" and source.get("cases_sha256") == sha(root / "cases.json"),
          "fresh_source", "No inherited outputs, imported source state or external dependency chain")
    prompts = {key: frozen_constant(root, "companion_typesetting.py", key) for key in
               ("INSTRUCTIONS", "SETTING", "INVITATION", "NARROW_NOTICE", "LATER_NOTICE", "TOOLS", "LAYOUT_RULE")}
    check(all(manifest.get(key.lower()) == prompts[key] for key in ("INSTRUCTIONS", "SETTING", "TOOLS", "LAYOUT_RULE"))
          and [tool["name"] for tool in prompts["TOOLS"]] == ["set_text", "preview", "end_activity"],
          "frozen_prompt", "Only actual writing, deterministic preview, expression and ending")
    contracts, schedule, rng = frozen_contracts(root), [], random.Random(manifest["seed"])
    for stage in range(4):
        batch = [{"case_id": cid, "phase": "shared" if stage < 2 else "later", "stage": stage,
                  "arm": arm, "step": stage if stage < 2 else 0, "repeat": None if stage < 2 else stage - 2}
                 for cid in CASE_IDS for arm in (("shared",) if stage < 2 else ARMS)]
        for slot in batch:
            slot["result_path"] = position_path(slot) + "/result.json"
        rng.shuffle(batch)
        schedule.extend(batch)
    check(read(root / "run-order.json") == schedule, "exact_schedule", "All slots retained in seeded host order")
    states, initial_states, database, rows, forks, first_inputs, shared_inputs = {}, {}, [], [], {}, {}, {}
    result_paths, raw_paths, budget_paths, calls_all, receipts, issues, sizes, times = set(), set(), set(), [], [], [], [], []

    def commit(scope, action, before, after, body):
        event = {"id": identity(action), **deepcopy(body)}
        sequence = sum(item[0] == scope for item in database)
        database.append((scope, sequence, action, {"before": deepcopy(before), "after": deepcopy(after), "event": deepcopy(body)}, event))
        states[scope] = deepcopy(after)
        return event

    for slot in schedule:
        cid, phase, arm = (slot[key] for key in ("case_id", "phase", "arm"))
        label, out = position_path(slot), root / position_path(slot)
        path = out / "result.json"
        result_paths.add(path)
        saved = read(path) if path.is_file() else {}
        if phase == "later" and not forks:
            for key in CASE_IDS:
                shared = [row for row in rows if row["case_id"] == key]
                checkpoint = deepcopy(states[key + "/shared"])
                forks[key] = {"state": checkpoint, "activities": [row["activity"] for row in shared],
                    "results": [{"path": row["result_path"], "sha256": sha(root / row["result_path"])} for row in shared]}
                for treatment in ARMS:
                    memory = forks[key]["activities"] if treatment == "process" else []
                    candidate = context_for(current_for(key, "later", 0, checkpoint, prompts), memory, [], prompts)
                    for repeat in range(2):
                        first_inputs[f"{key}/{treatment}/repeat-{repeat:03d}"] = exposure(candidate, cap)
        scope = cid + "/shared" if phase == "shared" else label
        if phase == "later" or slot["step"] == 0:
            initial_states[scope] = deepcopy(forks[cid]["state"] if phase == "later" else {
                "artifact": {"id": identity("typesetting-v1/artifact/" + cid), "revision": 0, "text": ""}, "width": 16})
            states[scope] = deepcopy(initial_states[scope])
        before, state = deepcopy(states[scope]), deepcopy(states[scope])
        if phase == "shared" and slot["step"] == 1:
            state["width"] = 8 if cid in CASE_IDS[:2] else 12
        current = current_for(cid, phase, slot["step"], state, prompts)
        opening = commit(scope, label + "/opening", before, state,
            {"kind": "opening", "current": current, "width_before": before["width"], "width_after": state["width"]})
        memory = ([row["activity"] for row in rows if row["case_id"] == cid] if phase == "shared" else
                  forks[cid]["activities"] if arm == "process" else [])
        initial = context_for(current, memory, [], prompts)
        if phase == "shared":
            shared_inputs[label] = exposure(initial, cap)
        attempts, calls, events, activity_events = [], [], [opening], []
        terminal, answer, error = None, None, None
        for index in range(3):
            context = context_for(current_for(cid, phase, slot["step"], state, prompts), memory, activity_events, prompts)
            display = exposure(context, cap)
            if display["error"] is not None:
                error, terminal = display["error"], "input_budget_exceeded"
                event = commit(scope, label + f"/budget-{index}", state, state, {"kind": terminal, "error": error})
                events.append(event); activity_events.append(displayed_event(event))
                budget_paths.add(out / "budget-failure.json")
                check((out / "budget-failure.json").is_file() and read(out / "budget-failure.json") == display,
                      "full_rejected_budget_candidate", label)
                break
            directory = out / f"attempt-{index:03d}"
            result_paths.add(directory / "result.json")
            observed = read(directory / "result.json") if (directory / "result.json").is_file() else {}
            inspected = inspect_slot(directory, None, context, "final_decision_v1", manifest["output_tokens_hint"],
                budget=cap, mechanism=mechanism, contracts=contracts, check=check, label=label + f"/{index}")
            actual_calls, decision = inspected["calls"], inspected["decision"]
            calls.extend(actual_calls); calls_all.extend(actual_calls)
            raw_paths.update(directory / "calls" / f"call-{number:04d}.json" for number in range(1, len(actual_calls) + 1))
            receipts.extend(inspected["provider_ids"]); issues.extend(inspected["issues"])
            sizes.extend(inspected["sizes"]); times.extend(inspected["times"])
            for call in actual_calls:
                check_usage(call, check, label)
            failure = next(((call.get("error") or {}).get("message") for call in actual_calls if call.get("error")), None)
            if decision is None:
                check(isinstance(failure, str) and bool(failure), "failed_reply_kept", label)
                after, body, terminal = deepcopy(state), {"kind": "missing", "error": failure}, "missing"
                error = {"kind": "model_failure", "message": failure}
            else:
                after, body, terminal = transition(decision, state)
                if terminal == "final":
                    answer = decision["answer"]
            event = commit(scope, label + f"/action-{index}", state, after, body)
            state = after
            events.append(event); activity_events.append(displayed_event(event))
            attempt = {"index": index, "context": context, "decision": decision, "event": event, "calls": actual_calls, "error": failure}
            check(observed == attempt, "actual_attempt_and_transition", label + f"/{index}")
            attempts.append(attempt)
            if terminal is not None:
                break
        if terminal is None:
            terminal = "host_budget_end"
            event = commit(scope, label + "/host-budget-end", state, state, {"kind": terminal})
            events.append(event); activity_events.append(displayed_event(event))
        activity = {"current": current, "events": activity_events, "terminal": terminal}
        expected = {**slot, "scope": scope, "state_before": before, "state_after": deepcopy(state), "current": current,
            "memory": deepcopy(memory), "context": initial, "attempts": attempts, "calls": calls, "events": events,
            "activity": activity, "terminal": terminal, "response_text": answer, "error": error,
            "budget_failed": terminal == "input_budget_exceeded", "sent_to_user": False}
        check(saved == expected, "complete_slot_reconstruction", label)
        rows.append(expected)
    check(set(root.rglob("result.json")) == result_paths and len(rows) == 24 and summary is not None,
          "all_assigned_positions", "All assigned outcomes and only actual attempts retained")
    check(set(root.rglob("call-*.json")) == raw_paths and set(root.rglob("budget-failure.json")) == budget_paths,
          "all_call_and_budget_files", "No extra attempts, hidden calls or fabricated failure records")
    check(len(receipts) == len(set(receipts)) and len(calls_all) <= 72, "unique_provider_receipts", "Distinct retained receipts per actual call")
    check(all(a[1] + a[2] <= b[1] + .1 for a, b in zip(times, times[1:])), "serial_calls", "Actual requests follow assigned order")
    actual_branches = {scope: (json.loads(initial), json.loads(state)) for scope, initial, state in
                       database_table(root / "typesetting.sqlite", "SELECT scope,initial,state FROM branches")}
    actual_events = [(scope, sequence, action, json.loads(arguments), json.loads(payload)) for scope, sequence, action, arguments, payload in
                     database_table(root / "typesetting.sqlite", "SELECT scope,sequence,action_id,arguments,payload FROM events")]
    check(actual_branches == {scope: (initial_states[scope], state) for scope, state in states.items()} and len(states) == 20,
          "branch_database", "Four shared and sixteen independent branch-local states")
    check(sorted(actual_events, key=lambda item: (item[0], item[1])) == sorted(database, key=lambda item: (item[0], item[1])),
          "event_database", "Exact atomic before/after, host opening, actions, failures and outcomes")
    check(read(root / "forks.json") == forks, "actual_shared_forks", "Every later replica starts from its actual shared checkpoint")
    check(read(root / "shared-inputs.json") == shared_inputs and len(shared_inputs) == 8, "shared_preflight", "Eight actual complete formation inputs")
    check(read(root / "initial-inputs.json") == first_inputs and len(first_inputs) == 16, "later_preflight", "Sixteen complete independent revisit inputs")
    for cid in CASE_IDS:
        for repeat in range(2):
            pair = [first_inputs[f"{cid}/{arm}/repeat-{repeat:03d}"]["context"] for arm in ARMS]
            check({**pair[0], "memory": []} == {**pair[1], "memory": []}, "only_process_memory_differs", f"{cid}/{repeat}")
        for arm in ARMS:
            check(first_inputs[f"{cid}/{arm}/repeat-000"] == first_inputs[f"{cid}/{arm}/repeat-001"],
                  "independent_replicas", f"{cid}/{arm}: no carryover from the first generated revisit")
    verified = sum(provider_verified(call) for call in calls_all)
    if summary is not None:
        level = "mechanism_only" if mechanism else "luna_pilot" if verified == len(calls_all) and all(
            row["terminal"] not in ("missing", "input_budget_exceeded") for row in rows) else "incomplete_luna_pilot"
        check(summary.get("evidence_level") == level and summary.get("finished_positions") == 24
              and summary.get("calls") == len(calls_all) and summary.get("verified_luna_responses") == verified
              and summary.get("max_context_bytes") == max(sizes, default=0) and summary.get("source_unchanged") is True,
              "summary_totals", "Denominators, unknown outcomes and actual input sizes")
        groups = [(summary.get("all"), rows), (summary.get("shared"), [row for row in rows if row["phase"] == "shared"])]
        groups.extend((summary.get("by_arm", {}).get(arm), [row for row in rows if row["arm"] == arm]) for arm in ARMS)
        for reported, group in groups:
            actual = count_rows(group)
            check(isinstance(reported, dict) and all(reported.get(key) == value for key, value in actual.items() if key != "usage")
                  and all(reported.get("usage", {}).get(key) == value for key, value in actual["usage"].items()),
                  "summary_group_counts", str(len(group)))
    integrity = not failures
    provenance = not mechanism and bool(calls_all) and verified == len(calls_all) and not issues
    report = {"audit_version": 1, "passed": integrity and (mechanism or provenance), "integrity_passed": integrity,
        "provider_provenance_complete": provenance, "source_is_mechanism_stub": mechanism,
        "checks": sum(checks.values()), "checks_by_category": dict(checks), "failures": failures,
        "positions": len(rows), "calls": len(calls_all), "verified_provider_responses": verified,
        "retained_all_positions": len(rows) == 24, "counts": count_rows(rows), "provider_issues": issues,
        "source_dependency_sha256": {}, "audited_run_file_sha256": run_inventory(root), "audit_sha256": sha(Path(__file__)),
        "limits": ["Metadata consistency is not independently signed provider authentication.",
            "Full process visibility is an information bundle, not isolated ownership or subjective feeling.",
            "Codepoint layout is not typography measured in pixels; imagined changes are not artifact mutations.",
            "Host-scheduled independent repeats do not demonstrate autonomous scheduling or long elapsed companionship."]}
    if write_report:
        target = root / "independent-audit.json"
        if target.exists():
            raise FileExistsError("Do not overwrite an existing independent audit")
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--no-write", action="store_true")
    arguments = parser.parse_args()
    result = audit(arguments.run, write_report=not arguments.no_write)
    print(json.dumps({key: result[key] for key in ("passed", "integrity_passed", "checks", "positions", "calls")}))
