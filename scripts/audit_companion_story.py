"""Offline story-formation replay; never execute frozen source or call an actor.

Story effects, selection, schedules, exports and journal are independently
reconstructed. The SHA-bound pure expression core and optional reference adapter
are reused for structural expression rules, not independently certified here.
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
import sys

WORKSPACE = Path(__file__).resolve().parents[1]
for directory in (WORKSPACE / "src", Path(__file__).resolve().parent):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from experience_loops import companion_intentions as memory
from experience_loops import companion_activity_interface as interface
from audit_companion_consolidation import frozen_constant, frozen_contracts, inspect_slot
from audit_companion_stance import encoded, provider_verified, read, sha, usage_counts

ORIGINS = tuple(f"origin-{n:02d}" for n in range(1, 5))


def initial():
    return {"memory": {"events": []}, "work": {"revision": 0, "text": ""}, "visits": []}


def append_source(state, body):
    after = deepcopy(state)
    value = {"id": f"record-{len(after['memory']['events']) + 1:06d}", **deepcopy(body)}
    after["memory"], event = memory.append_source(after["memory"], value)
    return after, event


def frozen_menu(root):
    tree = ast.parse((root / "source_snapshot/src/experience_loops/companion_story.py").read_text(encoding="utf-8-sig"))
    node = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "TOOLS" for t in n.targets))
    if not isinstance(node, ast.List):
        raise ValueError("Expected fixed tool menu")
    values = []
    for item in node.elts:
        if isinstance(item, ast.Starred):
            if ast.unparse(item.value) != "deepcopy(memory.TOOLS)":
                raise ValueError("Unsupported tool-menu construction")
            values.extend(deepcopy(frozen_constant(root, "companion_intentions.py", "TOOLS")))
        else:
            values.append(ast.literal_eval(item))
    return values


def project(world, state, opportunity, left, receipt, required, instructions, ref_types, tools):
    """Independent complete-record selection; never shorten actor text."""
    archive = state["memory"]["events"]
    lookup = {e["id"]: e for e in archive}
    pending = [e["id"] for e in archive if e["kind"] == "intention"] + list(required)
    mandatory = set()
    while pending:
        key = pending.pop()
        if key in mandatory:
            continue
        event = lookup[key]
        mandatory.add(key)
        pending.extend(event.get("arguments", {}).get("refs", []))
        if event.get("previous_id") is not None:
            pending.append(event["previous_id"])

    def candidate(ids):
        return {"instructions": instructions, "argument_types": ref_types, "tools": deepcopy(tools),
            "world": deepcopy(world["world"]), "entrances": [{"id": e["id"], "name": e["name"]} for e in world["entrances"]],
            "writing_area": deepcopy(world["writing_area"]), "work": deepcopy(state["work"]),
            "opportunity": opportunity, "calls_left": left, "archive_count": len(archive),
            "events": [deepcopy(e) for e in archive if e["id"] in ids], "last_receipt": deepcopy(receipt)}

    size = lambda c: len(encoded(c).encode("utf-8"))
    chosen = set(mandatory)
    context = candidate(chosen)
    minimum = size(context)
    if minimum <= 4096:
        for event in reversed(archive):
            if event["id"] not in chosen:
                proposed = candidate(chosen | {event["id"]})
                if size(proposed) <= 4096:
                    chosen.add(event["id"])
                    context = proposed
    return {"context": context, "bytes": size(context), "mandatory_bytes": minimum,
        "mandatory_ids": sorted(mandatory), "selected_ids": [e["id"] for e in context["events"]],
        "omitted_ids": [e["id"] for e in archive if e["id"] not in chosen],
        "error": "input_budget_exceeded" if minimum > 4096 else None}


def replay_action(world, decision, state, shown):
    """No calls to companion_story.apply_action, context_for or evaluate_story."""
    adapted = interface.normalize_proposal(decision, state["memory"], visible_events=shown)
    if adapted["status"] == "rejected":
        after, event = append_source(state, {"kind": "rejected", "proposal": decision, "error": adapted["error"]})
        return after, {"kind": "interface_rejected", "interface": adapted, "event": event}, None, []
    proposal, after = adapted["normalized_proposal"], deepcopy(state)
    if proposal["kind"] == "final":
        after, event = append_source(after, {"kind": "utterance", "text": proposal["answer"]})
        return after, {"kind": "final", "event": event, "interface": adapted}, "final", []
    tool, args = proposal["tool"], proposal["arguments"]
    if tool in {"appraise", "interpret", "intend", "revise_intention"}:
        after["memory"], receipt, status = memory.apply_expression(proposal, after["memory"], visible_events=shown)
        if status == "rejected":
            after, event = append_source(after, {"kind": "rejected", "proposal": proposal, "error": receipt["error"]})
            receipt["event"] = event
        return after, {**receipt, "interface": adapted}, None, []
    try:
        if not isinstance(args, dict):
            raise ValueError("Arguments must be a JSON object")
        if tool == "visit" and set(args) == {"entrance"}:
            matches = [e for e in world["entrances"] if e["id"] == args["entrance"]]
            if len(matches) != 1:
                raise ValueError("Unknown entrance")
            result = {"entrance": matches[0]["id"], "scene": deepcopy(matches[0]["initial"])}
            after["visits"].append(matches[0]["id"])
        elif tool == "write" and set(args) == {"text"}:
            value = args["text"]
            if not isinstance(value, str) or "\r" in value or len(value.encode("utf-8")) > 360:
                raise ValueError("Text must be a string within 360 UTF8 bytes, LF only")
            result = {"revision": after["work"]["revision"] + 1, "changed": value != after["work"]["text"]}
            after["work"] = {"revision": result["revision"], "text": value}
        elif tool == "recall" and set(args) == {"event_id"}:
            matches = [e for e in after["memory"]["events"] if e["id"] == args["event_id"]]
            if len(matches) != 1:
                raise ValueError("Unknown archive event")
            return after, {"kind": "recall", "event_id": matches[0]["id"], "interface": adapted}, None, [matches[0]["id"]]
        elif tool == "end_activity" and set(args) <= {"reason"}:
            if not isinstance(args.get("reason", ""), str):
                raise ValueError("Reason must be a string")
            after, event = append_source(after, {"kind": "end_activity", "reason": args.get("reason", "")})
            return after, {"kind": "end_activity", "event": event, "interface": adapted}, "end_activity", []
        else:
            raise ValueError("Unknown tool or argument fields")
        after, event = append_source(after, {"kind": tool, "arguments": deepcopy(args), "result": result})
        return after, {"kind": "action_applied", "tool": tool, "event": event, "result": result, "interface": adapted}, None, [event["id"]]
    except (ValueError, TypeError) as exc:
        after, event = append_source(state, {"kind": "rejected", "proposal": proposal, "error": str(exc)})
        return after, {"kind": "action_rejected", "error": str(exc), "event": event, "interface": adapted}, None, []


def work_info(state):
    data = state["work"]["text"].encode("utf-8")
    return {"revision": state["work"]["revision"], "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def audit(root, *, write_report=True):
    root = Path(root).resolve()
    checks, failures = Counter(), []

    def check(ok, category, detail):
        checks[category] += 1
        if not ok:
            failures.append({"category": category, "detail": detail})

    def export(directory, state):
        check((directory / "work.txt").read_bytes() == state["work"]["text"].encode("utf-8")
              and read(directory / "work.json") == state["work"], "actual_work_bytes", directory.relative_to(root).as_posix())
        return work_info(state)

    manifest, summary = read(root / "manifest.json"), read(root / "summary.json")
    mechanism = manifest.get("model") == "scripted"
    check(manifest.get("task_version") == "companion_story_formation_v1" and manifest.get("planned_positions") == 12
          and manifest.get("max_model_calls") == 36 and manifest.get("max_calls_per_position") == 3
          and manifest.get("origins") == list(ORIGINS) and type(manifest.get("seed")) is int,
          "fixed_design", "Four origins, three continuous opportunities each; no replacement origins")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and manifest.get("submission_contract") == "final_decision_v1" and manifest.get("context_bytes") == 4096
          and manifest.get("output_tokens_hint") == 700 and manifest.get("output_hard_limit") is False,
          "model_budget_contract", "Luna low, fixed application context cap; output hint only")
    snapshot = root / "source_snapshot"
    artifacts = {p.relative_to(snapshot).as_posix(): sha(p) for p in snapshot.rglob("*") if p.is_file()}
    code = {Path(name).name: value for name, value in artifacts.items() if name.startswith("src/experience_loops/") and name.endswith(".py")}
    check(artifacts == manifest.get("artifact_sha256") and code == manifest.get("source_sha256"),
          "frozen_inventory", "All snapshot bytes and the runtime source inventory")
    for name in ("companion_story.py", "companion_intentions.py", "companion_activity_interface.py", "lifespan.py", "luna_plan.py", "luna.py"):
        check(name in code, "required_snapshot", name)
    for module in (memory, interface):
        name = Path(module.__file__).name
        if sha(Path(module.__file__)) != code.get(name):
            raise ValueError("Current structural helper does not match frozen bytes: " + name)
    fixture = snapshot / "benchmarks/companion_story_world.json"
    world = read(fixture)
    check(sha(fixture) == manifest.get("fixture_sha256") and world.get("schema") == "companion_story_world_v1"
          and len(world.get("entrances", [])) == 3 and all(len(e["future"]) == 2 for e in world["entrances"]),
          "frozen_story_material", "Initial and two future versions remain frozen")
    instructions = frozen_constant(root, "companion_story.py", "INSTRUCTIONS")
    ref_types = frozen_constant(root, "companion_story.py", "REF_TYPES")
    menu = frozen_menu(root)
    check(manifest.get("instructions") == instructions and manifest.get("argument_types") == ref_types and manifest.get("tools") == menu,
          "frozen_menu", "Literal prompt and menu, no archived-code execution")
    contracts = frozen_contracts(root)
    schedule, rng = [], random.Random(manifest["seed"])
    for stage in range(3):
        origins = list(ORIGINS)
        rng.shuffle(origins)
        schedule.extend({"origin": origin, "stage": stage, "result_path": f"{origin}/step-{stage:03d}/result.json"} for origin in origins)
    check(read(root / "run-order.json") == schedule and sha(root / "run-order.json") == manifest.get("schedule_sha256"),
          "fixed_schedule", "Exactly twelve assigned positions")
    states = {origin: initial() for origin in ORIGINS}
    journal, expected_results, expected_calls, expected_budgets, first_inputs = {}, set(), set(), set(), {}
    rows, all_calls, provider_ids, provider_issues, times, sizes = [], [], [], [], [], []
    future_needles = [item[key] for e in world["entrances"] for item in e["future"] for key in ("id", "text")]
    for slot in schedule:
        path = root / slot["result_path"]
        row, origin, stage = read(path), slot["origin"], slot["stage"]
        expected_results.add(path)
        check(all(row.get(key) == value for key, value in slot.items()), "position_binding", slot["result_path"])
        before = deepcopy(states[origin])
        state, host_event = append_source(before, {"kind": "opportunity", "number": stage + 1})
        journal[slot["result_path"] + "/opportunity"] = (origin, before, deepcopy(state), {"kind": "opportunity", "event": host_event})
        check(row.get("state_before") == before and row.get("environment_event") == host_event,
              "actual_continuation", slot["result_path"])
        out, attempts, calls = path.parent, [], []
        initial_work = export(out / "initial-work", state)
        required, last_receipt, terminal, error = [host_event["id"]], None, None, None
        for number in range(3):
            projection = project(world, state, stage + 1, 3-number, last_receipt, required, instructions, ref_types, menu)
            if number == 0:
                first_inputs[slot["result_path"]] = projection
            if projection["error"]:
                expected_budgets.add(out / "budget-failure.json")
                check(read(out / "budget-failure.json") == projection, "whole_budget_candidate", slot["result_path"])
                terminal, error = "input_budget_exceeded", "input_budget_exceeded"
                break
            attempt_dir = out / f"attempt-{number:03d}"
            attempt_path = attempt_dir / "result.json"
            expected_results.add(attempt_path)
            actual = read(attempt_path)
            context = projection["context"]
            inspected = inspect_slot(attempt_dir, None, context, "final_decision_v1", 700,
                budget=4096, mechanism=mechanism, contracts=contracts, check=check, label=attempt_dir.relative_to(root).as_posix())
            raw_calls, decision = inspected["calls"], inspected["decision"]
            expected_calls.update((attempt_dir / "calls").glob("call-*.json"))
            provider_ids.extend(inspected["provider_ids"]); provider_issues.extend(inspected["issues"])
            times.extend(inspected["times"]); sizes.extend(inspected["sizes"])
            # Check actual raw input, not only the independently expected one.
            for call in raw_calls:
                actual_text = encoded(call.get("context"))
                check(not any(needle in actual_text for needle in future_needles), "future_unexposed", attempt_dir.relative_to(root).as_posix())
                visible = call.get("context", {}).get("events", [])
                full = {event["id"]: event for event in state["memory"]["events"]}
                check(all(full.get(event.get("id")) == event for event in visible), "displayed_archive_identity", origin)
            calls.extend(raw_calls)
            prior = deepcopy(state)
            failure = actual.get("error")
            if decision is None:
                check(bool(failure) and all(c.get("response") is not None or c.get("error", {}).get("message") == failure for c in raw_calls),
                      "missing_failure_retained", attempt_dir.relative_to(root).as_posix())
                receipt, terminal, error, next_required = {"kind": "missing", "error": failure}, "missing", failure, []
            else:
                check(failure is None, "usable_decision_error", attempt_dir.relative_to(root).as_posix())
                state, receipt, terminal, next_required = replay_action(world, decision, state, context["events"])
            expected = {"number": number, "projection": projection, "state_before": prior, "state_after": deepcopy(state),
                "decision": decision, "receipt": receipt, "calls": raw_calls, "error": failure,
                "work_export": export(attempt_dir / "export", state)}
            check(actual == expected, "independent_action_replay", attempt_dir.relative_to(root).as_posix())
            attempts.append(expected)
            journal[slot["result_path"] + f"/action-{number}"] = (origin, prior, deepcopy(state), receipt)
            last_receipt = {"kind": receipt["kind"], "event_id": receipt.get("event", {}).get("id"),
                "error": receipt.get("error", receipt.get("interface", {}).get("error"))}
            required = [host_event["id"], *next_required]
            if terminal is not None:
                break
        terminal = terminal or "host_budget_end"
        expected = {**slot, "state_before": before, "environment_event": host_event, "state_after": deepcopy(state),
            "initial_work": initial_work, "final_work": export(out / "final-work", state),
            "attempts": attempts, "calls": calls, "terminal": terminal, "error": error}
        check(row == expected, "position_result_replay", slot["result_path"])
        states[origin] = deepcopy(state)
        rows.append(expected); all_calls.extend(calls)
    check(set(root.rglob("result.json")) == expected_results, "all_results_assigned", "No missing, replacement or stray result")
    check(set(root.rglob("call-*.json")) == expected_calls and len(all_calls) <= 36, "all_raw_calls_assigned", "No hidden retries or unassigned calls")
    check(set(root.rglob("budget-failure.json")) == expected_budgets, "all_budget_failures", "No unsent candidate dropped")
    check(len(provider_ids) == len(set(provider_ids)), "unique_provider_receipts", "No completion reused")
    check(all(a[1] + a[2] <= b[1] + .1 for a,b in zip(times,times[1:])), "serial_order", "Actual calls follow host order")
    check(read(root / "initial-inputs.json") == first_inputs, "first_input_freeze", "All twelve full first candidates")
    check(read(root / "checkpoints.json") == states, "actual_checkpoints", "All origins, including null outcomes")
    db_path = root / "story.sqlite"
    check(not db_path.with_name("story.sqlite-wal").exists(), "checkpointed_database", "No omitted WAL")
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
        db.execute("PRAGMA query_only=ON")
        db_states = {origin: json.loads(payload) for origin,payload in db.execute("SELECT origin,payload FROM states")}
        db_journal = {key: (origin,json.loads(before),json.loads(after),json.loads(receipt))
            for key,origin,before,after,receipt in db.execute("SELECT action_id,origin,before_state,after_state,receipt FROM journal")}
    check(db_states == states and db_journal == journal, "sqlite_full_replay", "Exact initial states, every before/after and final states")
    exposure, submitted_exposure = {}, {}
    for origin in ORIGINS:
        local = [a for row in rows if row["origin"] == origin for a in row["attempts"]]
        views = [(i,{e["id"] for e in c["context"]["events"]}) for i,a in enumerate(local) for c in a["calls"] if provider_verified(c)]
        shown = set().union(*(ids for _,ids in views)) if views else set()
        visits = [e for e in states[origin]["memory"]["events"] if e["kind"] == "source" and e["source"]["kind"] == "visit"]
        recalls = [(i,a["receipt"]["event_id"]) for i,a in enumerate(local) if a["receipt"]["kind"] == "recall"]
        exposure[origin] = {"visit_records_acquired": len(visits), "visit_records_shown_in_verified_calls": sum(e["id"] in shown for e in visits),
            "visit_record_ids_not_shown_in_verified_calls": [e["id"] for e in visits if e["id"] not in shown],
            "distinct_scenes_shown_in_verified_calls": sorted({e["source"]["result"]["scene"]["id"] for e in visits if e["id"] in shown}),
            "recall_requests": len(recalls), "recall_results_shown_in_later_verified_calls": sum(any(j > i and key in ids for j,ids in views) for i,key in recalls)}
        all_shown = {e["id"] for a in local for c in a["calls"] for e in c["context"]["events"]}
        submitted_exposure[origin] = {"visit_records_acquired": len(visits),
            "visit_records_in_saved_request_contexts": sum(e["id"] in all_shown for e in visits),
            "visit_record_ids_not_in_any_saved_request_context": [e["id"] for e in visits if e["id"] not in all_shown]}
    verified = sum(provider_verified(c) for c in all_calls)
    events = [e for state in states.values() for e in state["memory"]["events"]]
    source_unchanged = all((WORKSPACE / name).is_file() and sha(WORKSPACE / name) == expected for name,expected in artifacts.items())
    expected_summary = {"evidence_level": "mechanism_only" if mechanism else "luna_formation_pilot", "finished_positions": 12,
        "calls": len(all_calls), "verified_luna_completions": verified, "unknown_or_unverified_calls": len(all_calls)-verified,
        "verified_calls_without_usable_decision": sum(provider_verified(c) for row in rows for a in row["attempts"] if a["decision"] is None for c in a["calls"]),
        "terminals": dict(Counter(r["terminal"] for r in rows)), "event_kinds": dict(Counter(e["kind"] for e in events)),
        "source_event_kinds": dict(Counter(e["source"]["kind"] for e in events if e["kind"] == "source")),
        "per_origin": {origin: {"visits": s["visits"], "work": s["work"], "intentions": memory.current_intentions(s["memory"])} for origin,s in states.items()},
        "exposure": exposure,
        "actual_writes": sum(a["receipt"]["kind"] == "action_applied" and a["receipt"].get("tool") == "write" for r in rows for a in r["attempts"]),
        "writes_changing_text": sum(a["receipt"]["kind"] == "action_applied" and a["receipt"].get("tool") == "write" and a["receipt"]["result"]["changed"] for r in rows for a in r["attempts"]),
        "max_context_bytes": max(sizes,default=0), "source_unchanged": source_unchanged}
    for key,value in expected_summary.items():
        check(summary.get(key) == value, "summary_recomputed", key)
    check(source_unchanged, "source_still_matches", "Current actor/artifact files match their frozen bytes at audit time")
    usage = usage_counts(all_calls)
    check(all(summary.get("usage", {}).get(k) == value for k,value in usage.items()), "usage_totals", "Reported and unknown usage retained")
    check(read(root / "progress.json") == {"status": "completed", "finished_positions": 12, "planned_positions": 12, "calls": len(all_calls)},
          "completion_denominator", "All scheduled outcomes retained")
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or (hasattr(path, "is_junction") and path.is_junction()):
            raise ValueError("Run inventory cannot follow links")
        if path.is_file() and path.name != "independent-audit.json":
            if not path.resolve().is_relative_to(root):
                raise ValueError("Run inventory escaped root")
            files[path.relative_to(root).as_posix()] = sha(path)
    integrity = not failures
    provenance = not mechanism and bool(all_calls) and verified == len(all_calls) and not provider_issues
    report = {"audit_version": 1, "passed": integrity and (mechanism or provenance), "integrity_passed": integrity,
        "provider_provenance_complete": provenance, "source_is_mechanism_stub": mechanism,
        "checks": sum(checks.values()), "checks_by_category": dict(checks), "failures": failures,
        "planned_positions": 12, "recorded_positions": len(rows), "positions": len(rows), "calls": len(all_calls),
        "verified_provider_completions": verified, "provider_issues": provider_issues, "retained_all_positions": len(rows) == 12,
        "sqlite_states": len(db_states), "sqlite_journal_entries": len(db_journal), "source_unchanged": source_unchanged,
        "exposure": exposure, "saved_request_exposure_diagnostic": submitted_exposure,
        "counts": expected_summary, "usage": usage, "audit_sha256": sha(Path(__file__)),
        "verifier_file_sha256": {"scripts/" + name: sha(WORKSPACE / "scripts" / name) for name in (
            "audit_companion_story.py", "audit_companion_consolidation.py", "audit_companion_stance.py",
            "audit_companion_transfer.py", "audit_companion_attribution.py", "audit_companion_phase.py")},
        "manifest_sha256": sha(root / "manifest.json"), "summary_sha256": sha(root / "summary.json"),
        "audited_run_file_sha256": files, "source_dependency_sha256": {},
        "limits": ["Scripted mechanism checks are not natural behavior, subjective feeling or causal evidence.",
            "Pure expression and reference adapter rules are reused only after matching their frozen SHA; this audit does not independently prove that core.",
            "Retained provider metadata are checked, not authenticated by a second provider request.",
            "A successful visit/recall is not proof of later full exposure; pending requirements reset at each opportunity.",
            "Source-unchanged also compares current workspace bytes; later legitimate source edits require an explicit historical binding, not silently passing.",
            "The file hash map binds files present at this audit, not later reports or a privacy-cleared publication copy."]}
    if write_report:
        target = root / "independent-audit.json"
        with target.open("x", encoding="utf-8", newline="\n") as handle:
            handle.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    result = audit(args.run, write_report=not args.no_write)
    print(json.dumps({key: result[key] for key in ("passed", "integrity_passed", "checks", "positions", "calls")}))
    raise SystemExit(0 if result["integrity_passed"] else 1)
