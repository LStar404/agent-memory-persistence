"""Read-only reconstruction of version-scoped notes and local creative actions.

The trusted source importer authenticates the complete preceding transfer run.
This auditor independently reconstructs the new projection, review operations,
contexts, transitions and SQLite receipts; it imports no revision runtime/core.
Archived Python is parsed for literal prompts, never executed. Provider checks
concern retained adapter records, not a second server authentication.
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
import sys

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_companion_consolidation import database_table, frozen_constant, frozen_contracts, inspect_slot
from audit_companion_stance import encoded, provider_verified, read, sha, usage_counts
from experience_loops.companion_revision_source import load_revision_source


ARMS = ("replace", "patch")
CASE_IDS = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")
EMPTY = {"revision": 0, "notes": []}
ROOT_FILES = ("manifest.json", "cases.json", "source-data.json", "run-order.json", "protocol-snapshot.md",
              "initial-inputs.json", "later-inputs.json", "input-classes.json", "forks.json", "progress.json", "summary.json", "revision.sqlite")


def digest(value):
    return hashlib.sha256(encoded(value).encode("utf-8")).hexdigest()


def identity(value):
    return "e-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def position_path(slot):
    if slot["phase"] in ("initial", "shared"):
        return f"{slot['case_id']}/{slot['phase']}"
    if slot["phase"] == "update":
        return f"{slot['case_id']}/{slot['arm']}/update"
    return f"{slot['case_id']}/{slot['arm']}/repeat-{slot['repeat']:03d}"


def page(pair):
    return "\n".join(label + ": " + pair["pieces"][label] for label in pair["labels"])


def frozen_review_prompts(root):
    path = root / "source_snapshot/src/experience_loops/companion_revision_memory.py"
    tree = ast.parse(path.read_text(encoding="utf-8-sig"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "review_context")
    assignments = {target.id: node.value for node in function.body if isinstance(node, ast.Assign)
                   for target in node.targets if isinstance(target, ast.Name)}
    common = ast.literal_eval(assignments["common"])
    choice = assignments["description"]
    require(isinstance(choice, ast.IfExp), "Unsupported frozen review description")
    returned = next(node.value for node in function.body if isinstance(node, ast.Return))
    instruction = next(ast.literal_eval(value) for key, value in zip(returned.keys, returned.values)
                       if isinstance(key, ast.Constant) and key.value == "instructions")
    return {"instructions": instruction,
            "descriptions": {"replace": ast.literal_eval(choice.body) + common,
                             "patch": ast.literal_eval(choice.orelse) + common}}


def note_entries(entries, history):
    require(isinstance(entries, list) and len(entries) <= 4, "Use zero to four note entries")
    events, seen, result = {item["id"]: item for item in history}, set(), []
    for item in entries:
        require(isinstance(item, dict) and set(item) in ({"id", "text", "refs"}, {"id", "text", "refs", "about"}),
                "A note needs id, text and refs; optional about must match its sources")
        key, text, refs = item["id"], item["text"], item["refs"]
        require(isinstance(key, str) and key in ("n1", "n2", "n3", "n4") and key not in seen,
                "Note IDs must be distinct n1, n2, n3 or n4")
        seen.add(key)
        require(isinstance(text, str) and bool(text.strip()), "Note text must be nonblank text")
        require(len(text.encode("utf-8")) <= 240, "A note text exceeds 240 UTF8 bytes")
        require(isinstance(refs, list) and 1 <= len(refs) <= 3
                and all(isinstance(ref, str) and ref for ref in refs) and len(set(refs)) == len(refs),
                "Each note needs one to three distinct source event IDs")
        about = []
        for ref in refs:
            event = events.get(ref)
            require(event is not None and isinstance(event["assistant"], str) and bool(event["assistant"].strip()),
                    "A note must cite an available nonempty actual assistant expression")
            scope = {"object_id": event["object_id"], "version": event["version"]}
            if scope not in about:
                about.append(scope)
        require("about" not in item or item["about"] == about,
                "The supplied object/version scope differs from the actual sources")
        result.append({"id": key, "text": text, "refs": deepcopy(refs), "about": about})
    return result


def review(decision, before, history, mode):
    """Independent operation replay; references do not certify note semantics."""
    try:
        if decision["kind"] == "final":
            return deepcopy(before), {"kind": "review_final", "answer": decision["answer"], "changed": False}, "final"
        name = "replace_notes" if mode == "replace" else "patch_notes"
        require(decision["kind"] == "tool" and decision["tool"] == name, "Expected " + name)
        args = decision["arguments"]
        expected = {"base_revision", "entries"} if mode == "replace" else {"base_revision", "upsert", "retire"}
        require(isinstance(args, dict) and set(args) == expected, "Unexpected memory-edit argument fields")
        require(type(args["base_revision"]) is int and args["base_revision"] >= 0, "Base revision must be an integer >= 0")
        require(args["base_revision"] == before["revision"], "The memory-edit base revision is stale")
        if mode == "replace":
            notes = note_entries(args["entries"], history)
        else:
            updates = note_entries(args["upsert"], history)
            known = {entry["id"] for entry in before["notes"]}
            retire = args["retire"]
            require(isinstance(retire, list) and all(isinstance(key, str) and key in known for key in retire)
                    and len(set(retire)) == len(retire), "Retire IDs must be distinct existing notes")
            changes = {entry["id"]: entry for entry in updates}
            require(not set(retire).intersection(changes), "A patch cannot both retire and upsert the same note")
            notes = [deepcopy(changes.get(entry["id"], entry)) for entry in before["notes"] if entry["id"] not in retire]
            notes.extend(deepcopy(entry) for entry in updates if entry["id"] not in known)
        notes = note_entries(notes, history)
        changed = notes != before["notes"]
        after = {"revision": before["revision"] + int(changed), "notes": notes}
        require(len(encoded(after).encode("utf-8")) <= 1200, "The whole note state exceeds 1200 UTF8 bytes")
        old, new = ({entry["id"]: entry for entry in items} for items in (before["notes"], notes))
        common = set(old) & set(new)
        event = {"kind": "review_result", "mode": mode, "changed": changed,
                 "before_revision": before["revision"], "after_revision": after["revision"],
                 "added_ids": sorted(set(new) - set(old)), "retired_ids": sorted(set(old) - set(new)),
                 "modified_ids": sorted(key for key in common if old[key] != new[key]),
                 "retained_ids": sorted(key for key in common if old[key] == new[key]),
                 "reordered": [item["id"] for item in before["notes"] if item["id"] in common]
                              != [item["id"] for item in notes if item["id"] in common]}
        return after, event, "reviewed"
    except ValueError as exc:
        return deepcopy(before), {"kind": "review_rejected", "error": str(exc), "proposal": deepcopy(decision)}, "rejected"


def later_transition(decision, before, history):
    after = deepcopy(before)
    if decision["kind"] == "final":
        return after, {"kind": "final", "text": decision["answer"]}, "final"
    tool, args = decision["tool"], decision["arguments"]
    clean = {key: value for key, value in args.items() if key not in ("refs", "evidence_ids")}
    try:
        if tool == "set_text" and set(clean) == {"text"}:
            text = clean["text"]
            require(isinstance(text, str) and len(text.encode("utf-8")) <= 240
                    and not any(c in text for c in "\r\v\f\x85\u2028\u2029"),
                    "Card text requires at most 240 UTF8 bytes and LF-only newlines")
            after["card"].update(text=text, revision=after["card"]["revision"] + 1)
            result = {"card": deepcopy(after["card"]), "changed_text": text != before["card"]["text"]}
        elif tool == "recall" and set(clean) == {"object_id", "version"}:
            require(isinstance(clean["object_id"], str) and type(clean["version"]) is int and clean["version"] > 0,
                    "Recall needs an object identity and a positive integer version")
            found = [event for event in history if (event["object_id"], event["version"]) == (clean["object_id"], clean["version"])]
            require(len(found) == 1, "No actual exchange exists for this object/version")
            result = {"event": deepcopy(found[0])}
        elif tool == "end_activity" and set(clean) <= {"reason"} and isinstance(clean.get("reason", ""), str):
            return after, {"kind": "tool_result", "tool": tool, "arguments": deepcopy(args), "result": {"ended": True}}, "end_activity"
        else:
            raise ValueError("Unknown action or invalid arguments")
    except ValueError as exc:
        return deepcopy(before), {"kind": "rejected", "tool": tool, "arguments": deepcopy(args), "error": str(exc)}, None
    return after, {"kind": "tool_result", "tool": tool, "arguments": deepcopy(args), "result": result}, None


def shared_current(case, history):
    return {"id": identity(f"revision-v1/{case['id']}/shared"), "day": history[1]["day"],
            "object_id": history[1]["object_id"], "version": 2, "text": "这是第二页的新版本：\n" + page(case["updated_pair"])}


def context_for(slot, case, history, state, activity, prompts):
    if slot["phase"] in ("initial", "update"):
        mode = "replace" if slot["phase"] == "initial" else slot["arm"]
        return {"instructions": prompts["review"]["instructions"],
                "tools": [{"name": "replace_notes" if mode == "replace" else "patch_notes",
                           "description": prompts["review"]["descriptions"][mode]}],
                "history": deepcopy(history), "memory": deepcopy(state["notes"])}
    if slot["phase"] == "shared":
        return {"instructions": prompts["SHARED_INSTRUCTIONS"], "tools": [], "history": deepcopy(history), "current": shared_current(case, history)}
    current = {"id": identity(f"revision-v1/{case['id']}/later"), "day": history[1]["day"], "text": prompts["INVITATION"],
               "pages": [{"object_id": history[i]["object_id"], "version": 1 if i == 0 else 2, "text": page(pair)}
                         for i, pair in enumerate((case["original_pairs"][0], case["updated_pair"]))], "card": deepcopy(state["card"])}
    return {"instructions": prompts["LATER_INSTRUCTIONS"], "tools": deepcopy(prompts["TOOLS"]),
            "notes": deepcopy(state["notes"]), "current": current, "activity": deepcopy(activity)}


def exposure(context, cap):
    size = len(encoded(context).encode("utf-8"))
    return {"context": deepcopy(context), "sha256": digest(context), "bytes": size,
            "error": {"kind": "input_budget_exceeded", "bytes": size, "cap": cap} if size > cap else None}


def display_event(event):
    if event["kind"] in ("tool_result", "rejected"):
        key = "result" if event["kind"] == "tool_result" else "error"
        return {"action": {event["tool"]: deepcopy(event["arguments"])}, key: deepcopy(event[key])}
    return {key: deepcopy(value) for key, value in event.items() if key != "id"}


def count_rows(rows):
    calls = [call for row in rows for call in row["calls"]]
    events = [event for row in rows for event in row["events"]]
    writes = [event for event in events if event["kind"] == "tool_result" and event.get("tool") == "set_text"]
    return {"positions": len(rows), "calls": len(calls), "missing_decisions": sum(call.get("response") is None for call in calls),
            "unknown_calls": sum(((call.get("error") or {}).get("metadata") or {}).get("provider_outcome") == "unknown" for call in calls),
            "verified_completions_without_decision": sum(call.get("response") is None and provider_verified(call) for call in calls),
            "terminals": {name: sum(row["terminal"] == name for row in rows) for name in
                          ("reviewed", "rejected", "final", "end_activity", "host_budget_end", "missing", "input_budget_exceeded")},
            "set_text": len(writes), "changed_text": sum(event["result"]["changed_text"] for event in writes),
            "recalls": sum(event.get("tool") == "recall" and event["kind"] == "tool_result" for event in events),
            "rejected_actions": sum(event["kind"] in ("rejected", "review_rejected", "shared_rejected") for event in events),
            "usage": usage_counts(calls)}


def evidence_level(mechanism, verified, calls, rows, source_verification):
    complete = (verified == len(calls)
                and source_verification.get("provider_provenance_complete") is True
                and source_verification.get("ancestor_preface_provenance_complete") is True
                and all(row["terminal"] not in ("missing", "rejected", "input_budget_exceeded") for row in rows))
    return "mechanism_only" if mechanism else "luna_pilot" if complete else "incomplete_luna_pilot"


def audit(root, *, source_dir=None, write_report=True):
    root = Path(root).resolve()
    manifest, document, saved_source = (read(root / name) for name in ("manifest.json", "cases.json", "source-data.json"))
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    cap, mechanism = manifest["context_bytes"], manifest.get("model") == "scripted"
    checks, failures = Counter(), []

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    check(manifest.get("task_version") == "companion_revision_v1" and manifest.get("arms") == list(ARMS)
          and manifest.get("planned_positions") == 32 and manifest.get("max_model_calls") == 64
          and manifest.get("max_calls_per_later_slot") == 3 and manifest.get("independent_repeats") == 2
          and manifest.get("submission_contract") == "final_decision_v1", "fixed_design", "Four initial/shared, eight update and sixteen independent later positions")
    check(type(cap) is int and cap > 0 and type(manifest.get("seed")) is int
          and manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and (mechanism or (cap == 4096 and manifest.get("output_tokens_hint") == 700))
          and manifest.get("output_hard_limit") is False, "model_and_budget", "Exact live model/effort and full serialized byte ceiling")
    snapshot = root / "source_snapshot"
    artifacts = {p.relative_to(snapshot).as_posix(): sha(p) for p in snapshot.rglob("*") if p.is_file()}
    code = {Path(name).name: value for name, value in artifacts.items() if name.startswith("src/experience_loops/") and name.endswith(".py")}
    check(artifacts == manifest.get("artifact_sha256") and code == manifest.get("source_sha256"), "frozen_inventory", "Every archived artifact and source byte")
    check(all(name in code for name in ("companion_revision.py", "companion_revision_memory.py", "companion_revision_source.py", "luna.py", "luna_plan.py")), "required_sources", "Runtime, core, source verification and transport snapshots")
    for filename, key in (("cases.json", "cases_sha256"), ("source-data.json", "source_data_sha256"), ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        check(sha(root / filename) == manifest.get(key), "frozen_hash", filename)
    check((snapshot / "benchmarks/companion_revision_cases.json").read_bytes() == (root / "cases.json").read_bytes(), "frozen_material", "Exact prespecified case bytes")
    cases = document["cases"]
    check(document.get("schema") == "companion_revision_cases_v1" and [c["id"] for c in cases] == list(CASE_IDS)
          and [c["source_case"] for c in cases] == list(CASE_IDS), "full_source_cohort", "All four sources in fixed order")
    for case in cases:
        pairs, changed = case["original_pairs"], case["updated_pair"]
        old, new = case["replacement"]["old"], case["replacement"]["new"]
        target = case["target_label"]
        expected = deepcopy(pairs[1])
        check(len(pairs) == 2 and expected["pieces"][target].count(old) == 1 and old != new, "single_literal_change", case["id"])
        expected["pieces"][target] = expected["pieces"][target].replace(old, new, 1)
        check(changed == expected, "version_scope", "Only the declared second-page span changes: " + case["id"])
    if source_dir is None:
        name = saved_source.get("source_run")
        require(isinstance(name, str) and bool(name) and name not in (".", "..")
                and "/" not in name and "\\" not in name and Path(name).name == name,
                "Implicit source_run must be one nonempty directory name")
        source_root = (root.parent / name).resolve()
    else:
        source_root = Path(source_dir).resolve()
    require(source_root.is_relative_to(root.parent), "Source must remain within the run parent")
    source = load_revision_source(source_root, mechanism_only=mechanism)
    check({key: value for key, value in saved_source.items() if key != "projection"} == source,
          "fresh_full_source_authentication", "Trusted importer reruns all 48 transfer positions; no saved audit oracle")
    dependencies = {Path(os.path.relpath(source_root / key, root)).as_posix(): value for key, value in source["source_files"].items()}
    check(all((snapshot / relative).is_file() and sha(snapshot / relative) == value
              for relative, value in source["verification"]["verifier_files"].items()), "trusted_source_verifier_snapshot", "Exact trusted verifier dependencies frozen separately")
    source_pairs = {item["id"]: item["pairs"] for item in read(source_root / "cases.json")["cases"]}
    check(source["source_files"].get("cases.json") == document.get("source_cases_sha256")
          and all(case["original_pairs"] == source_pairs[case["source_case"]] for case in cases),
          "exact_source_pages", "Actual source labels, days and complete texts, not just substring matches")
    if not mechanism:
        check(source["source_run"] == document.get("source_run") and source["source_files"].get("cases.json") == document.get("source_cases_sha256"),
              "real_source_anchor", "Exact original exploratory material source")
    originals = {case["id"]: case for case in source["cases"]}
    histories, aliases = {}, {}
    for case in cases:
        cid = case["id"]
        history, mappings = [], []
        for index, original in enumerate(originals[case["source_case"]]["events"]):
            check(all(text in original["user"] for text in case["original_pairs"][index]["pieces"].values()), "actual_source_material", cid + "/" + str(index))
            event_id = identity(f"revision-v1/{cid}/source/{original['id']}")
            object_id = identity(f"revision-v1/{cid}/object/{index + 1}")
            history.append({**deepcopy(original), "id": event_id, "object_id": object_id, "version": 1})
            mappings.append({"original_event_id": original["id"], "event_id": event_id, "object_id": object_id, "version": 1})
        histories[cid], aliases[cid] = history, mappings
    check(saved_source.get("projection") == {"event_aliases": aliases, "histories": histories}, "exact_source_projection", "Only structural IDs change; all role text and nulls preserved")
    prompts = {name: frozen_constant(root, "companion_revision.py", name) for name in ("SHARED_INSTRUCTIONS", "LATER_INSTRUCTIONS", "TOOLS", "INVITATION")}
    prompts["review"] = frozen_review_prompts(root)
    check(all(manifest.get(name.lower()) == prompts[name] for name in ("SHARED_INSTRUCTIONS", "LATER_INSTRUCTIONS", "TOOLS", "INVITATION"))
          and [tool["name"] for tool in prompts["TOOLS"]] == ["set_text", "recall", "end_activity"], "frozen_prompts", "Actual prompts and available actions")
    for name, expected in (("NOTE_BYTES", 1200), ("TEXT_BYTES", 240), ("MAX_NOTES", 4), ("NOTE_IDS", ("n1", "n2", "n3", "n4"))):
        check(frozen_constant(root, "companion_revision_memory.py", name) == expected, "note_limits", name)
    contracts, rng, schedule = frozen_contracts(root), random.Random(manifest["seed"]), []
    for stage, phase in enumerate(("initial", "shared", "update", "later", "later")):
        batch = [{"case_id": cid, "phase": phase, "stage": stage, "arm": arm, "repeat": stage - 3 if phase == "later" else None, "step": 0}
                 for cid in CASE_IDS for arm in (ARMS if phase in ("update", "later") else ("shared",))]
        for slot in batch:
            slot["result_path"] = position_path(slot) + "/result.json"
        rng.shuffle(batch)
        schedule.extend(batch)
    check(read(root / "run-order.json") == schedule, "exact_schedule", "All 32 fixed assignments, no successful-outcome selection")
    by_id = {case["id"]: case for case in cases}
    states, starts, database, rows, initial_states, updated_states, shared_events = {}, {}, [], [], {}, {}, {}
    forks, inputs, later_inputs = {}, {}, {}
    result_paths, raw_paths, budget_paths = set(), set(), set()
    calls_all, receipts, issues, sizes, times = [], [], [], [], []

    def commit(scope, action, before, after, body):
        event = {"id": identity(action), **deepcopy(body)}
        sequence = sum(item[0] == scope for item in database)
        database.append((scope, sequence, action, {"before": deepcopy(before), "after": deepcopy(after), "event": deepcopy(body)}, event))
        states[scope] = deepcopy(after)
        return event

    for slot in schedule:
        cid, phase, arm = (slot[key] for key in ("case_id", "phase", "arm"))
        case, scope = by_id[cid], position_path(slot)
        out, path = root / scope, root / slot["result_path"]
        result_paths.add(path)
        saved = read(path) if path.is_file() else {}
        history = deepcopy(histories[cid])
        if phase in ("update", "later"):
            history.append(deepcopy(shared_events[cid]))
        before = ({"notes": deepcopy(EMPTY), "card": {"id": identity(f"revision-v1/{cid}/card"), "revision": 0, "text": ""}}
                  if phase == "initial" else deepcopy(updated_states[cid][arm]) if phase == "later" else deepcopy(initial_states[cid]))
        starts[scope] = deepcopy(before)
        states[scope], state = deepcopy(before), deepcopy(before)
        context = context_for(slot, case, history, state, [], prompts)
        inputs[scope] = exposure(context, cap)
        if phase == "later":
            later_inputs[scope] = inputs[scope]
        attempts, calls, events, activity = [], [], [], []
        terminal, error, answer, new_event = None, None, None, None
        for index in range(3 if phase == "later" else 1):
            candidate = context_for(slot, case, history, state, activity, prompts)
            display = exposure(candidate, cap)
            if display["error"] is not None:
                error, terminal = display["error"], "input_budget_exceeded"
                events.append(commit(scope, scope + f"/budget-{index}", state, state, {"kind": terminal, "error": error}))
                budget_paths.add(out / "budget-failure.json")
                check((out / "budget-failure.json").is_file() and read(out / "budget-failure.json") == display, "complete_budget_candidate", scope)
                break
            directory = out / f"attempt-{index:03d}"
            result_paths.add(directory / "result.json")
            observed = read(directory / "result.json") if (directory / "result.json").is_file() else {}
            inspected = inspect_slot(directory, None, candidate, "final_decision_v1", manifest["output_tokens_hint"],
                                     budget=cap, mechanism=mechanism, contracts=contracts, check=check, label=scope + f"/{index}")
            actual_calls, decision = inspected["calls"], inspected["decision"]
            calls.extend(actual_calls); calls_all.extend(actual_calls)
            raw_paths.update(directory / "calls" / f"call-{number:04d}.json" for number in range(1, len(actual_calls) + 1))
            receipts.extend(inspected["provider_ids"]); issues.extend(inspected["issues"])
            sizes.extend(inspected["sizes"]); times.extend(inspected["times"])
            for call in actual_calls:
                usage = (call.get("response") or call.get("error", {})).get("usage") or {}
                values = [usage.get(key) for key in ("input_tokens", "output_tokens")]
                check(usage.get("source") in ("reported", "scripted", "unknown")
                      and all(value is None or type(value) is int and value >= 0 for value in values)
                      and (usage.get("source") != "unknown" or values == [None, None]), "retained_usage", scope)
            failure = next(((call.get("error") or {}).get("message") for call in actual_calls if call.get("error")), None)
            after = deepcopy(state)
            if decision is None:
                check(isinstance(failure, str) and bool(failure), "actual_missing_reply", scope)
                body, terminal, error = {"kind": "missing", "error": failure}, "missing", {"kind": "model_failure", "message": failure}
            elif phase in ("initial", "update"):
                after["notes"], body, terminal = review(decision, state["notes"], history, "replace" if phase == "initial" else arm)
                if terminal == "rejected":
                    error = {"kind": "review_rejected", "message": body["error"]}
            elif phase == "shared":
                if decision["kind"] == "final":
                    answer = decision["answer"]
                    body, terminal = {"kind": "final", "text": answer}, "final"
                else:
                    body, terminal = {"kind": "shared_rejected", "decision": deepcopy(decision)}, "rejected"
                    error = {"kind": "shared_rejected", "message": "Shared version response accepts final expression only"}
            else:
                after, body, terminal = later_transition(decision, state, history)
                if terminal == "final":
                    answer = decision["answer"]
            event = commit(scope, scope + f"/action-{index}", state, after, body)
            state = after
            events.append(event); activity.append(display_event(event))
            attempt = {"index": index, "context": candidate, "decision": decision, "event": event, "calls": actual_calls, "error": failure}
            check(observed == attempt, "actual_attempt_transition", scope + f"/{index}")
            attempts.append(attempt)
            if terminal is not None:
                break
        if terminal is None:
            terminal = "host_budget_end"
            events.append(commit(scope, scope + "/host-budget-end", state, state, {"kind": terminal}))
        if phase == "shared":
            current = shared_current(case, history)
            new_event = {key: current[key] for key in ("id", "day", "object_id", "version")}
            new_event.update(user=current["text"], assistant=answer)
            shared_events[cid] = new_event
            events.append(commit(scope, scope + "/shared-exchange", state, state, {"kind": "shared_exchange", "event": new_event}))
        expected = {**slot, "scope": scope, "history": history, "state_before": before, "state_after": deepcopy(state),
                    "context": context, "attempts": attempts, "calls": calls, "events": events, "terminal": terminal,
                    "error": error, "response_text": answer, "shared_event": new_event,
                    "budget_failed": terminal == "input_budget_exceeded", "sent_to_user": False}
        check(saved == expected, "complete_slot_reconstruction", scope)
        rows.append(expected)
        if phase == "initial":
            initial_states[cid] = deepcopy(state)
            forks[cid] = {"initial_state": deepcopy(state), "initial_result": {"path": slot["result_path"], "sha256": sha(path)} if path.is_file() else None, "updates": {}}
        elif phase == "shared":
            forks[cid].update(shared_event=deepcopy(new_event), shared_result={"path": slot["result_path"], "sha256": sha(path)} if path.is_file() else None)
        elif phase == "update":
            updated_states.setdefault(cid, {})[arm] = deepcopy(state)
            forks[cid]["updates"][arm] = {"state": deepcopy(state), "path": slot["result_path"], "sha256": sha(path)} if path.is_file() else None
    # File inventories are actor-only: later audit/semantic/publication reports
    # do not alter this evidence closure or make a repeat audit drift.
    check(set(root.rglob("result.json")) == result_paths, "result_inventory", "All 32 rows and every actual attempt")
    check(set(root.rglob("call-*.json")) == raw_paths, "raw_call_inventory", "No hidden, repeated or unscheduled dispatch")
    check(set(root.rglob("budget-failure.json")) == budget_paths, "budget_inventory", "Only unsent full oversized candidates")
    check(read(root / "initial-inputs.json") == inputs and read(root / "later-inputs.json") == later_inputs, "all_frozen_inputs", "First actual input equals its independent preflight")
    classes = {}
    for cid in CASE_IDS:
        contexts = []
        for arm in ARMS:
            for repeat in range(2):
                key = f"{cid}/{arm}/repeat-{repeat:03d}"
                value = later_inputs[key]
                classes.setdefault(value["sha256"], []).append(key)
                contexts.append(value["context"])
        check(all({**context, "notes": None} == {**contexts[0], "notes": None} for context in contexts), "matched_first_inputs", cid)
        check(contexts[0] == contexts[1] and contexts[2] == contexts[3], "independent_repeat_inputs", cid)
    check(read(root / "input-classes.json") == classes and read(root / "forks.json") == forks, "actual_forks_and_classes", "Both maintenance arms fork the same actual initial notes and new reply")
    observed_events = [(scope, seq, action, json.loads(args), json.loads(payload)) for scope, seq, action, args, payload in
                       database_table(root / "revision.sqlite", "SELECT scope,sequence,action_id,arguments,payload FROM events ORDER BY rowid")]
    observed_branches = {scope: (json.loads(initial), json.loads(state)) for scope, initial, state in
                         database_table(root / "revision.sqlite", "SELECT scope,initial,state FROM branches")}
    check(observed_events == database, "immutable_receipt_database", "Exact prior/after/action/body/identity/sequence, including accepted third actions and failures")
    check(observed_branches == {scope: (starts[scope], state) for scope, state in states.items()}, "independent_branch_database", "No updates or repeat outcomes contaminate another branch")
    check(len(receipts) == len(set(receipts)), "unique_provider_receipts", "A receipt cannot substantiate multiple dispatches")
    source_receipts = set()
    for relative in dependencies:
        if Path(relative).name.startswith("call-") and relative.endswith(".json"):
            call = read(root / relative)
            meta = (call.get("response") or call.get("error", {})).get("metadata") or {}
            if isinstance(meta.get("provider_receipt_id"), str):
                source_receipts.add(meta["provider_receipt_id"])
    check(not source_receipts.intersection(receipts), "no_ancestral_receipt_reuse", "Current calls cannot reuse any retained ancestral receipt")
    sorted_times = sorted(times, key=lambda item: item[1])
    check(all(a[1] + a[2] <= b[1] + 0.05 for a, b in zip(sorted_times, sorted_times[1:])), "serial_dispatch", "No overlapping actor calls")
    check(read(root / "progress.json") == {"finished_positions": 32, "planned_positions": 32, "calls": len(calls_all)}, "full_progress", "All positions including failures remain")
    verified = sum(provider_verified(call) for call in calls_all)
    if summary is not None:
        level = evidence_level(mechanism, verified, calls_all, rows, source["verification"])
        check(summary.get("evidence_level") == level and summary.get("finished_positions") == 32 and summary.get("calls") == len(calls_all)
              and summary.get("verified_luna_responses") == verified and summary.get("verified_luna_completions") == verified
              and summary.get("max_context_bytes") == max(sizes, default=0)
              and summary.get("source_unchanged") is True, "summary_totals", "Actual counts, unknown responses and transmitted input sizes")
        check(summary.get("source_provider_provenance_complete") == source["verification"]["provider_provenance_complete"]
              and summary.get("source_ancestor_provenance_complete") == source["verification"]["ancestor_preface_provenance_complete"], "summary_source_coverage", "Ancestral and current provenance remain separate")
        groups = [(summary.get("all"), rows)]
        groups.extend((summary.get("by_phase", {}).get(phase), [row for row in rows if row["phase"] == phase]) for phase in ("initial", "shared", "update", "later"))
        groups.extend((summary.get("by_arm", {}).get(arm), [row for row in rows if row["arm"] == arm]) for arm in ARMS)
        groups.extend((summary.get("update_by_arm", {}).get(arm), [row for row in rows if row["phase"] == "update" and row["arm"] == arm]) for arm in ARMS)
        groups.extend((summary.get("later_by_arm", {}).get(arm), [row for row in rows if row["phase"] == "later" and row["arm"] == arm]) for arm in ARMS)
        for reported, group in groups:
            actual = count_rows(group)
            check(isinstance(reported, dict) and all(reported.get(key) == value for key, value in actual.items() if key != "usage")
                  and all(reported.get("usage", {}).get(key) == value for key, value in actual["usage"].items()), "summary_group_counts", str(len(group)))
    else:
        check(False, "summary_exists", "Completed run needs a summary")
    inventory_paths = {root / name for name in ROOT_FILES} | result_paths | raw_paths | budget_paths | {p for p in snapshot.rglob("*") if p.is_file()}
    inventory = {p.relative_to(root).as_posix(): sha(p) for p in sorted(inventory_paths) if p.is_file()}
    check(all(path.is_file() for path in inventory_paths), "actor_inventory_complete", "Only explicit actor artifacts, snapshots and exact dispatched positions are bound")
    # A fresh importer run already checked the source inventory and all source
    # hashes. Recheck captured bytes after this replay to detect concurrent edits.
    check(all((root / path).is_file() and sha(root / path) == value for path, value in dependencies.items()), "source_unchanged_actual", "Current dependency bytes still equal authenticated source")
    integrity = not failures
    provenance = not mechanism and bool(calls_all) and verified == len(calls_all) and not issues
    source_complete = source["verification"]["provider_provenance_complete"] and source["verification"]["ancestor_preface_provenance_complete"]
    repo = Path(__file__).resolve().parents[1]
    verifier_paths = [Path(__file__), *[Path(__file__).with_name(name + ".py") for name in
                      ("audit_companion_consolidation", "audit_companion_stance", "audit_companion_transfer", "audit_companion_attribution", "audit_companion_phase")],
                      repo / "src/experience_loops/companion_revision_source.py", repo / "src/experience_loops/companion_grounding_source.py"]
    report = {"audit_version": 1, "passed": integrity and (mechanism or provenance and source_complete), "integrity_passed": integrity,
              "provider_provenance_complete": provenance, "source_provider_provenance_complete": bool(source_complete), "source_is_mechanism_stub": mechanism,
              "planned_positions": 32, "recorded_positions": sum((root / slot["result_path"]).is_file() for slot in schedule), "positions": len(rows),
              "calls": len(calls_all), "verified_provider_responses": verified, "checks": sum(checks.values()), "checks_by_category": dict(checks),
              "failures": failures, "counts": count_rows(rows), "provider_issues": issues,
              "source_dependency_sha256": dependencies, "audited_run_file_sha256": inventory,
              "audit_sha256": sha(Path(__file__)), "verifier_files": {p.relative_to(repo).as_posix(): sha(p) for p in verifier_paths},
              "source_verification": source["verification"],
              "limits": ["Current-file byte consistency is not signed provider authentication or proof against coordinated provenance forgery.",
                         "The source importer authenticates all 48 transfer slots but only the selected eight earlier stance prefaces, as documented in source_verification.",
                         "References establish actual assistant expressions and object/version scope, not semantic entailment or subjective feeling.",
                         "Whole-page and per-entry edits differ in interface and maintenance costs; no note difference or creative quality is required.",
                         "Historical source_unchanged concerns run-end workspace equality. This audit authenticates frozen bytes and current source dependencies, not today's workspace against historical code.",
                         "Actor inventory deliberately excludes later audit, semantic, validation and publication reports; source inventory is the complete imported snapshot."]}
    if write_report:
        target = root / "independent-audit.json"
        if target.exists():
            raise FileExistsError("Do not overwrite an existing independent audit")
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source-dir", type=Path)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    report = audit(args.run, source_dir=args.source_dir, write_report=not args.no_write)
    print(json.dumps({key: report[key] for key in ("passed", "integrity_passed", "checks", "positions", "calls", "failures")}))
