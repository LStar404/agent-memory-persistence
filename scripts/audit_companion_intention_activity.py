"""Independent replay of optional intentions and actual two-card activity.

No new runtime/core is imported or executed, including archived Python. Frozen
prompt literals are read as AST data. Provider validation concerns retained
adapter records; sequencing records are not external timestamp attestations.
"""

from collections import Counter
from copy import deepcopy
import argparse
import ast
import hashlib
import json
from pathlib import Path
import random
import sys

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_companion_consolidation import database_table, frozen_contracts, inspect_slot
from audit_companion_stance import encoded, provider_verified, read, sha, usage_counts


ARMS = ("linked", "chronological")
ORIGINS = tuple(f"origin-{i:02d}" for i in range(1, 5))
ROOT_FILES = ("manifest.json", "run-order.json", "checkpoints.json", "checkpoint-observation.json",
              "observation-release.json", "fork-inputs.json", "initial-inputs.json", "first-fork-comparison.json",
              "summary.json", "progress.json", "intention.sqlite")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def identity(action):
    return "e-" + hashlib.sha256(action.encode("utf-8")).hexdigest()[:16]


def initial():
    return {"memory": {"events": []}, "cards": {key: {"revision": 0, "text": ""} for key in ("a", "b")},
            "order": ["a", "b"], "copy_serial": 0}


def export(state):
    return {"order": list(state["order"]), "copy_serial": state["copy_serial"],
            "text": "\n\n".join(state["cards"][key]["text"] for key in state["order"] if state["cards"][key]["text"])}


def source_event(state, body):
    after = deepcopy(state)
    sequence = len(after["memory"]["events"])
    event = {"id": f"event-{sequence + 1:06d}", "sequence": sequence, "kind": "source",
             "source": {"id": f"record-{sequence + 1:06d}", **deepcopy(body)}}
    after["memory"]["events"].append(event)
    return after, event


def environment(state, kind, number):
    after = deepcopy(state)
    if kind == "reverse":
        after["order"].reverse()
    elif kind == "serial":
        after["copy_serial"] += 1
    else:
        require(kind == "none", "Unknown host change")
    return source_event(after, {"kind": "opportunity", "number": number, "change": kind,
        "order_before": state["order"], "order_after": after["order"],
        "copy_serial_before": state["copy_serial"], "copy_serial_after": after["copy_serial"],
        "changed_reading_text": export(state)["text"] != export(after)["text"]})


def intentions(events):
    current = {}
    for event in events:
        if event["kind"] != "intention":
            continue
        args, key = event["arguments"], event["intention_id"]
        if event["operation"] == "intend":
            item = {"id": key, "text": args["text"], "scope": args.get("scope", ""), "status": "active",
                    "text_event_id": event["id"], "scope_event_id": event["id"] if "scope" in args else None,
                    "status_event_id": event["id"]}
        else:
            item = deepcopy(current[key])
            for field in ("text", "scope", "status"):
                if field in args:
                    item[field], item[field + "_event_id"] = args[field], event["id"]
        item.update(version=event["version"], latest_event_id=event["id"], reason=args.get("reason", ""),
                    refs=deepcopy(args.get("refs", [])))
        current[key] = item
    return list(current.values())


def ordering(events, mode):
    if mode == "chronological":
        return deepcopy(events)
    by_id = {event["id"]: event for event in events}
    roots = sorted(intentions(events), key=lambda item: (item["status"] != "active", -by_id[item["latest_event_id"]]["sequence"]))
    result, seen = [], set()
    for root in [item["latest_event_id"] for item in roots] + [event["id"] for event in events]:
        pending = [root]
        while pending:
            key = pending.pop()
            if key in seen:
                continue
            seen.add(key)
            event = by_id[key]
            result.append(deepcopy(event))
            links = ([event["previous_id"]] if event.get("previous_id") is not None else []) + event.get("arguments", {}).get("refs", [])
            pending.extend(reversed(links))
    return result


def pair_for(state, receipt, left, cap, required, prompts):
    archive = state["memory"]["events"]
    by_id = {event["id"]: event for event in archive}
    pending = [event["id"] for event in archive if event["kind"] == "intention"] + list(required)
    mandatory = set()
    while pending:
        key = pending.pop()
        require(key in by_id, "Mandatory event is absent")
        if key in mandatory:
            continue
        mandatory.add(key)
        event = by_id[key]
        pending.extend(event.get("arguments", {}).get("refs", []))
        if event.get("previous_id") is not None:
            pending.append(event["previous_id"])
    orders = {mode: ordering(archive, mode) for mode in ARMS}
    def contexts(selected):
        return {mode: {"instructions": prompts["instructions"], "tools": deepcopy(prompts["tools"]),
            "cards": deepcopy(state["cards"]), "export": export(state), "archive_count": len(archive),
            "events": [event for event in orders[mode] if event["id"] in selected],
            "last_receipt": deepcopy(receipt), "calls_left": left} for mode in ARMS}
    size = lambda context: len(encoded(context).encode("utf-8"))
    selected = set(mandatory)
    candidates = contexts(selected)
    mandatory_bytes = {mode: size(value) for mode, value in candidates.items()}
    failed = max(mandatory_bytes.values()) > cap
    if not failed:
        for event in reversed(archive):
            if event["id"] in selected:
                continue
            trial = contexts(selected | {event["id"]})
            if max(size(value) for value in trial.values()) <= cap:
                selected.add(event["id"])
                candidates = trial
    ids = lambda values: [event["id"] for event in archive if event["id"] in values]
    return {"contexts": candidates, "mandatory_ids": ids(mandatory), "selected_ids": ids(selected),
            "omitted_ids": ids(set(by_id) - selected), "mandatory_bytes": mandatory_bytes,
            "bytes": {mode: size(value) for mode, value in candidates.items()},
            "same_event_fields": {e["id"]: e for e in candidates[ARMS[0]]["events"]} == {e["id"]: e for e in candidates[ARMS[1]]["events"]},
            "order_equal": candidates[ARMS[0]]["events"] == candidates[ARMS[1]]["events"],
            "error": {"kind": "input_budget_exceeded", "cap": cap, "mandatory_bytes": mandatory_bytes} if failed else None}


def text(value, name, empty=False):
    require(isinstance(value, str) and (empty or bool(value.strip())), name + " must be " + ("text" if empty else "nonblank text"))
    value.encode("utf-8")
    return value


def references(values):
    require(isinstance(values, list), "refs must be a list of distinct displayed event IDs")
    for value in values:
        text(value, "Reference ID")
    require(len(set(values)) == len(values), "refs must not repeat event IDs")
    return list(values)


def expression(state, decision, visible):
    args, operation = decision.get("arguments"), decision.get("tool")
    try:
        require(isinstance(args, dict), "Expression arguments must be an object")
        fields = set(args)
        if operation in ("appraise", "interpret"):
            required, optional = {"text"}, {"refs"}
        elif operation == "intend":
            required, optional = {"text"}, {"scope", "reason", "refs"}
        else:
            required, optional = {"id", "base_version"}, {"text", "scope", "status", "reason", "refs"}
            require(bool(fields & {"text", "scope", "status"}), "A revision must explicitly supply text, scope or status")
        require(required <= fields <= required | optional, "Unexpected or missing expression argument fields")
        if "text" in args:
            text(args["text"], "Expression text")
        for name in ("scope", "reason"):
            if name in args:
                text(args[name], name, True)
        refs = references(args.get("refs", []))
        archive = state["memory"]["events"]
        shown = references([item["id"] for item in visible])
        require(set(refs) <= set(shown), "References must locate complete events actually displayed from this archive")
        by_id = {item["id"]: item for item in archive}
        require(all(item == by_id.get(item["id"]) for item in visible), "Displayed events must exactly match their complete archived content")
        number = len(archive)
        event = {"id": f"event-{number + 1:06d}", "sequence": number,
                 "kind": {"appraise": "appraisal", "interpret": "interpretation"}.get(operation, "intention"),
                 "arguments": deepcopy(args), "shown_ids": shown,
                 "diagnostics": {"evidence_ids": deepcopy(decision.get("evidence_ids", []))}}
        prior = None
        if operation == "revise_intention":
            key = text(args["id"], "Intention ID")
            version = args["base_version"]
            require(type(version) is int and version >= 1, "Base version must be an integer >= 1")
            prior = next((item for item in intentions(archive) if item["id"] == key), None)
            require(prior is not None, "Only an existing intention can be revised")
            require(version == prior["version"], "The intention base version is stale")
            require("status" not in args or args["status"] in ("active", "paused", "dropped"), "Status must be active, paused or dropped")
        if event["kind"] == "intention":
            event.update(operation=operation, intention_id=prior["id"] if prior else event["id"],
                         version=prior["version"] + 1 if prior else 1,
                         previous_id=prior["latest_event_id"] if prior else None)
        after = deepcopy(state)
        after["memory"]["events"].append(event)
        changed = None
        if event["kind"] == "intention":
            now = next(item for item in intentions(after["memory"]["events"]) if item["id"] == event["intention_id"])
            changed = prior is None or any(prior[name] != now[name] for name in ("text", "scope", "status"))
        return after, {"kind": "expression_recorded", "event": event, "changed": changed}, None, []
    except ValueError as exc:
        after, event = source_event(state, {"kind": "rejected", "proposal": deepcopy(decision), "error": str(exc)})
        return after, {"kind": "expression_rejected", "error": str(exc), "proposal": deepcopy(decision), "event": event}, None, []


def action(state, decision, visible):
    if decision["kind"] == "final":
        after, event = source_event(state, {"kind": "utterance", "text": decision["answer"]})
        return after, {"kind": "final", "event": event}, "final", []
    tool, args = decision.get("tool"), decision.get("arguments")
    if tool in ("appraise", "interpret", "intend", "revise_intention"):
        return expression(state, decision, visible)
    after = deepcopy(state)
    try:
        require(isinstance(args, dict), "Action arguments must be an object")
        if tool == "set_card" and set(args) == {"card", "text"}:
            key, value = args["card"], args["text"]
            require(key in ("a", "b"), "Unknown card")
            require(isinstance(value, str) and len(value.encode("utf-8")) <= 240 and not any(c in value for c in "\r\v\f\x85\u2028\u2029"),
                    "Card text requires at most 240 UTF8 bytes and LF-only newlines")
            result = {"revision": state["cards"][key]["revision"] + 1, "changed": value != state["cards"][key]["text"]}
            after["cards"][key] = {"revision": result["revision"], "text": value}
        elif tool == "arrange" and set(args) == {"order"}:
            require(args["order"] in (["a", "b"], ["b", "a"]), "Order must contain a and b once")
            result = {"changed": after["order"] != args["order"]}
            after["order"] = list(args["order"])
        elif tool == "recall" and set(args) == {"event_id"}:
            found = [event for event in after["memory"]["events"] if event["id"] == args["event_id"]]
            require(len(found) == 1, "No actual event has that ID")
            return after, {"kind": "recalled", "tool": tool, "event": deepcopy(found[0])}, None, [found[0]["id"]]
        elif tool == "end_activity" and set(args) <= {"reason"} and isinstance(args.get("reason", ""), str):
            after, event = source_event(after, {"kind": tool, "arguments": deepcopy(args)})
            return after, {"kind": tool, "event": event}, tool, []
        else:
            raise ValueError("Unknown action or invalid argument fields")
        after, event = source_event(after, {"kind": tool, "arguments": deepcopy(args), "result": result})
        return after, {"kind": "action_applied", "tool": tool, "event": event, "result": result}, None, []
    except ValueError as exc:
        after, event = source_event(state, {"kind": "rejected", "proposal": deepcopy(decision), "error": str(exc)})
        return after, {"kind": "action_rejected", "tool": tool, "event": event, "error": str(exc)}, None, []


def compact(receipt):
    value = {key: deepcopy(item) for key, item in receipt.items() if key in ("kind", "tool", "changed", "error", "result")}
    if "event" in receipt:
        value["event_id"] = receipt["event"]["id"]
    return value


def frozen_prompts(root):
    base = root / "source_snapshot/src/experience_loops"
    def assignments(name):
        tree = ast.parse((base / name).read_text(encoding="utf-8-sig"))
        return {target.id: node.value for node in tree.body if isinstance(node, ast.Assign)
                for target in node.targets if isinstance(target, ast.Name)}
    core, runtime = assignments("companion_intentions.py"), assignments("companion_intention_activity.py")
    tools = []
    for node in runtime["TOOLS"].elts:
        if isinstance(node, ast.Starred):
            require(ast.dump(node) == ast.dump(ast.parse("[*deepcopy(memory.TOOLS)]", mode="eval").body.elts[0]), "Unsupported frozen tool composition")
            tools.extend(ast.literal_eval(core["TOOLS"]))
        else:
            tools.append(ast.literal_eval(node))
    return {"instructions": ast.literal_eval(runtime["INSTRUCTIONS"]), "tools": tools}


def schedule(seed):
    rng, result = random.Random(seed), []
    for stage in range(6):
        batch = []
        for number, origin in enumerate(ORIGINS):
            changes = ("reverse", "serial", "none") if number < 2 else ("serial", "reverse", "none")
            for arm in (("shared",) if stage < 3 else ARMS):
                scope = f"{origin}/{arm}"
                batch.append({"origin": origin, "phase": "formation" if stage < 3 else "later", "stage": stage,
                    "arm": arm, "scope": scope, "change": "none" if stage < 3 else changes[stage - 3],
                    "result_path": f"{scope}/step-{stage:03d}/result.json"})
        rng.shuffle(batch)
        result.extend(batch)
    return result


def counts(rows):
    calls = [call for row in rows for call in row["calls"]]
    receipts = [attempt["receipt"] for row in rows for attempt in row["attempts"]]
    expressions = [item["event"] for item in receipts if item["kind"] == "expression_recorded"]
    usage = usage_counts(calls)
    usage.update(billing_cost=None, billing_cost_status="not_measured",
                 note="Reported subtotals exclude unknown and scripted usage; null totals are not zero cost.")
    return {"positions": len(rows), "calls": len(calls), "missing_decisions": sum(call.get("response") is None for call in calls),
        "unusable_attempts": sum(attempt["decision"] is None for row in rows for attempt in row["attempts"]),
        "unknown_calls": sum((call.get("error", {}).get("metadata") or {}).get("provider_outcome") == "unknown" for call in calls),
        "verified_completions_without_decision": sum(call.get("response") is None and provider_verified(call) for call in calls),
        "terminals": {key: sum(row["terminal"] == key for row in rows) for key in ("final", "end_activity", "host_budget_end", "missing", "input_budget_exceeded")},
        "expression_records": {key: sum(event["kind"] == key for event in expressions) for key in ("appraisal", "interpretation", "intention")},
        "new_intentions": sum(event.get("operation") == "intend" for event in expressions),
        "intention_revisions": sum(event.get("operation") == "revise_intention" for event in expressions),
        "actions": {key: sum(item.get("tool") == key and item["kind"] in ("action_applied", "recalled") for item in receipts) for key in ("set_card", "arrange", "recall")},
        "rejected": sum(item["kind"] in ("expression_rejected", "action_rejected") for item in receipts), "usage": usage}


def inventory(root, assigned):
    paths = {root / name for name in ROOT_FILES}
    paths.update(path for path in (root / "source_snapshot").rglob("*") if path.is_file())
    for slot in assigned:
        directory = (root / slot["result_path"]).parent
        paths.update(path for path in directory.rglob("*") if path.is_file() and
                     (path.name in ("result.json", "budget-failure.json", "reading-page.txt", "export.json") or path.name.startswith("call-")))
    return {path.relative_to(root).as_posix(): sha(path) for path in sorted(paths) if path.is_file()}


def audit(root, *, write_report=True):
    root = Path(root).resolve()
    failures, checks, issues, receipt_ids, rows, sizes = [], Counter(), [], [], [], []
    def check(condition, category, label):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": label})
    assigned, manifest = [], {}
    try:
        manifest = read(root / "manifest.json")
        mechanism = manifest.get("model") == "scripted"
        check(manifest.get("task_version") == "companion_intention_activity_v1" and manifest.get("reasoning_effort") == (None if mechanism else "low")
              and manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna"), "manifest_provenance", "Fixed model/effort or explicit mechanism")
        check(manifest.get("planned_positions") == 36 and manifest.get("max_model_calls") == 108 and manifest.get("max_calls_per_position") == 3
              and manifest.get("submission_contract") == "final_decision_v1" and manifest.get("output_hard_limit") is False
              and (mechanism or manifest.get("context_bytes") == 4096), "fixed_design", "36 complete assigned opportunities")
        assigned = schedule(manifest["seed"])
        check(read(root / "run-order.json") == assigned and sha(root / "run-order.json") == manifest["run_order_sha256"], "complete_schedule", "All origins and both counterbalanced changes")
        snapshots = {p.relative_to(root / "source_snapshot").as_posix(): sha(p) for p in (root / "source_snapshot").rglob("*") if p.is_file()}
        check(snapshots == manifest["artifact_sha256"], "frozen_snapshot", "Every frozen source byte")
        for name, digest in manifest["source_sha256"].items():
            matches = [value for path, value in snapshots.items() if Path(path).name == name]
            check(matches == [digest], "frozen_code", name)
        required_sources = ("companion_intentions.py", "companion_intention_activity.py", "luna_plan.py", "luna.py", "models.py", "lifespan.py", "companion_revision.py")
        check(all(any(Path(name).name == item for name in snapshots) for item in required_sources), "required_frozen_sources", "Core/runtime/transport/data guards")
        prompts, contracts = frozen_prompts(root), frozen_contracts(root)
        check(manifest.get("instructions") == prompts["instructions"] and manifest.get("tools") == prompts["tools"], "frozen_actor_interface", "Literal prompts only; no archived code executed")
        cap, hint = manifest["context_bytes"], manifest["output_tokens_hint"]
        saved_checkpoints, saved_inputs = read(root / "checkpoints.json"), read(root / "initial-inputs.json")
        observation, release = read(root / "checkpoint-observation.json"), read(root / "observation-release.json")
        checkpoint_hash = sha(root / "checkpoints.json")
        check(observation.get("checkpoint_sha256") == checkpoint_hash and observation.get("later_outputs_seen") is False
              and release.get("checkpoint_sha256") == checkpoint_hash and release.get("observation_sha256") == sha(root / "checkpoint-observation.json")
              and release.get("recorded_before_later_calls") is True, "observation_gate", "Host gate record, not independent proof of reading order")
        observed_origins = observation.get("origins", {})
        check(isinstance(observed_origins, dict) and set(observed_origins) == set(ORIGINS), "observation_all_origins", "All four, including no-intention cases")
        for origin in ORIGINS:
            item = observed_origins.get(origin, {})
            checkpoint = saved_checkpoints[origin]["state"]
            expected_ids = [event["id"] for event in checkpoint["memory"]["events"] if event["kind"] != "source"]
            check(item.get("state_sha256") == hashlib.sha256(encoded(checkpoint).encode("utf-8")).hexdigest()
                  and item.get("expression_event_ids") == expected_ids and isinstance(item.get("interpretation"), str)
                  and bool(item.get("interpretation", "").strip()) and isinstance(item.get("nulls"), list),
                  "observation_state_coverage", origin)
            relevance = item.get("relevance", {})
            check(isinstance(relevance, dict) and set(relevance) == {"reverse", "serial"}
                  and all(isinstance(value, dict) and value.get("classification") in ("explicit", "not_explicit", "undetermined")
                          and isinstance(value.get("reason"), str) and bool(value["reason"].strip()) for value in relevance.values()),
                  "observation_relevance_structure", origin)
        states, initials, db_events, checkpoints, first_inputs = {}, {}, {}, {}, {}
        def journal(scope, action_id, before, after, body):
            entries = db_events.setdefault(scope, [])
            payload = {"id": identity(action_id), **deepcopy(body)}
            entries.append((scope, len(entries), action_id, encoded({"before": before, "after": after, "event": body}), encoded(payload)))
            return payload
        def exported(directory, state, recorded):
            value = export(state)
            data = value["text"].encode("utf-8")
            expected = {"file": "reading-page.txt", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "export": value}
            check(recorded == expected and (directory / "reading-page.txt").read_bytes() == data and read(directory / "export.json") == value,
                  "actual_local_export", directory.relative_to(root).as_posix())
        for slot in assigned:
            path = root / slot["result_path"]
            row = read(path)
            label, scope, stage = slot["result_path"], slot["scope"], slot["stage"]
            check(all(row.get(key) == value for key, value in slot.items()), "slot_assignment", label)
            if stage == 0:
                states[scope], initials[scope] = initial(), initial()
            if stage == 3:
                origin = slot["origin"]
                checkpoint = deepcopy(states[origin + "/shared"])
                checkpoints[origin] = {"state": checkpoint, "formation_results": [{"path": prior["result_path"], "sha256": sha(root / prior["result_path"])}
                    for prior in rows if prior["origin"] == origin and prior["phase"] == "formation"]}
                states[scope], initials[scope] = deepcopy(checkpoint), deepcopy(checkpoint)
            before = deepcopy(states[scope])
            check(row["state_before"] == before, "branch_prefix", label)
            state, host = environment(before, slot["change"], stage + 1)
            expected_journal = [journal(scope, label + "/opportunity", before, state, {"kind": "environment", "event": host})]
            check(row["environment_event"] == host, "actual_host_change", label)
            exported(path.parent / "initial-export", state, row["initial_export"])
            receipt, required, terminal, error, actual_calls, expected_attempts = None, [host["id"]], None, None, [], []
            for index in range(3):
                pair = pair_for(state, receipt, 3 - index, cap, required, prompts)
                mode = "chronological" if slot["arm"] == "shared" else slot["arm"]
                context = pair["contexts"][mode]
                if index == 0:
                    first_inputs[label] = {"context": context, "pair": pair}
                directory = path.parent / f"attempt-{index:03d}"
                if pair["error"] is not None:
                    terminal, error = "input_budget_exceeded", pair["error"]
                    expected = {"attempt_index": index, "state": state, "pair": pair, "mode": mode}
                    check(read(path.parent / "budget-failure.json") == expected and not directory.exists(), "whole_budget_failure", label)
                    expected_journal.append(journal(scope, label + f"/budget-{index}", state, state, {"kind": terminal, "error": error}))
                    break
                inspected = inspect_slot(directory, None, context, "final_decision_v1", hint,
                    budget=cap, mechanism=mechanism, contracts=contracts, check=check, label=f"{label}:{index}")
                calls, decision = inspected["calls"], inspected["decision"]
                sizes.extend(inspected["sizes"])
                issues.extend(inspected["issues"])
                receipt_ids.extend(inspected["provider_ids"])
                actual_calls.extend(calls)
                saved = read(directory / "result.json")
                prior = deepcopy(state)
                failure = saved["error"]
                if decision is None:
                    require(bool(failure), "A missing decision must preserve its failure")
                    if calls and calls[0].get("response") is None:
                        check(failure == (calls[0].get("error") or {}).get("message"), "actual_failure_message", label)
                    full_receipt, terminal, error = {"kind": "missing", "error": failure}, "missing", {"kind": "model_failure", "message": failure}
                    recalled = []
                else:
                    check(failure is None, "usable_decision_error", label)
                    state, full_receipt, terminal, recalled = action(state, decision, context["events"])
                event = journal(scope, label + f"/action-{index}", prior, state, full_receipt)
                expected_journal.append(event)
                expected = {"index": index, "state_before": prior, "state_after": deepcopy(state), "context": context, "pair": pair,
                            "decision": decision, "receipt": full_receipt, "event": event, "calls": calls, "error": failure, "export": saved["export"]}
                check(saved == expected, "attempt_replay", f"{label}:{index}")
                exported(directory / "export", state, saved["export"])
                expected_attempts.append(expected)
                receipt, required = compact(full_receipt), [host["id"], *recalled]
                if terminal is not None:
                    break
            if terminal is None:
                terminal = "host_budget_end"
                expected_journal.append(journal(scope, label + "/host-budget-end", state, state, {"kind": terminal}))
            check(row["state_after"] == state and row["attempts"] == expected_attempts and row["calls"] == actual_calls
                  and row["journal"] == expected_journal and row["terminal"] == terminal and row["error"] == error
                  and row["sent_to_user"] is False, "complete_position_replay", label)
            check(len(list(path.parent.glob("attempt-*/result.json"))) == len(expected_attempts)
                  and len(list(path.parent.glob("attempt-*/calls/call-*.json"))) == len(actual_calls), "no_extra_calls_or_attempts", label)
            exported(path.parent / "final-export", state, row["final_export"])
            states[scope] = deepcopy(state)
            rows.append({**row, "calls": actual_calls, "attempts": expected_attempts, "terminal": terminal})
        check(saved_checkpoints == checkpoints, "actual_shared_checkpoints", "All four; no intent/outcome filtering")
        check(saved_inputs == first_inputs, "all_first_inputs", "Every assigned position including budget failures")
        frozen_forks = {}
        for origin in ORIGINS:
            changed, opened = environment(checkpoints[origin]["state"], "reverse" if origin in ORIGINS[:2] else "serial", 4)
            frozen_forks[origin] = pair_for(changed, None, 3, cap, [opened["id"]], prompts)
        check(read(root / "fork-inputs.json") == frozen_forks, "frozen_fork_preflight", "Checkpoint-derived before release")
        first_pairs = {}
        for origin in ORIGINS:
            values = [first_inputs[f"{origin}/{arm}/step-003/result.json"] for arm in ARMS]
            check({**values[0]["context"], "events": None} == {**values[1]["context"], "events": None}
                  and values[0]["pair"] == values[1]["pair"], "first_fork_only_event_order", origin)
            pair = values[0]["pair"]
            check(pair == frozen_forks[origin], "actual_matches_frozen_fork", origin)
            first_pairs[origin] = {"same_event_fields": pair["same_event_fields"], "order_equal": pair["order_equal"], "bytes": pair["bytes"]}
        check(read(root / "first-fork-comparison.json") == first_pairs, "realized_ordering_report", "Identical views are retained")
        database = root / "intention.sqlite"
        expected_branches = sorted((scope, encoded(initials[scope]), encoded(state)) for scope, state in states.items())
        check(database_table(database, "SELECT scope,initial,state FROM branches ORDER BY scope") == expected_branches, "branch_database", "Twelve branch namespaces")
        expected_events = [entry for scope in sorted(db_events) for entry in db_events[scope]]
        check(database_table(database, "SELECT scope,sequence,action_id,arguments,payload FROM events ORDER BY scope,sequence") == expected_events,
              "immutable_transaction_journal", "Every actual transition, recall/no-op and failure")
        all_calls = [call for row in rows for call in row["calls"]]
        expected_raw_paths = {((root / row["result_path"]).parent / f"attempt-{index:03d}" / "calls/call-0001.json").resolve()
                              for row in rows for index in range(len(row["attempts"]))}
        actual_raw_paths = {path.resolve() for path in root.rglob("call-*.json")
                            if not path.is_relative_to(root / "source_snapshot")}
        check(actual_raw_paths == expected_raw_paths, "global_raw_call_coverage", "No extra unassigned or duplicate attempt files")
        check(len(receipt_ids) == len(set(receipt_ids)), "unique_provider_receipts", "Every observed verified completion")
        check(len(all_calls) <= 108 and len(rows) == 36, "complete_denominator", "Failures are not removed")
        summary = read(root / "summary.json")
        verified = sum(provider_verified(call) for call in all_calls)
        complete = verified == len(all_calls) and all(row["terminal"] not in ("missing", "input_budget_exceeded") for row in rows)
        expected_summary = {"evidence_level": "mechanism_only" if mechanism else "luna_pilot" if complete else "incomplete_luna_pilot",
            "finished_positions": 36, "calls": len(all_calls), "verified_luna_completions": verified,
            "all": counts(rows), "by_phase": {phase: counts([row for row in rows if row["phase"] == phase]) for phase in ("formation", "later")},
            "by_arm": {arm: counts([row for row in rows if row["arm"] == arm]) for arm in ARMS},
            "checkpoint_intentions": {key: intentions(value["state"]["memory"]["events"]) for key, value in checkpoints.items()},
            "first_fork_comparison": first_pairs, "max_context_bytes": max(sizes, default=0)}
        for key, value in expected_summary.items():
            check(summary.get(key) == value, "summary_" + key, "Independent counts/state replay")
        check(type(summary.get("source_unchanged")) is bool, "source_unchanged_flag", "Historical workspace observation is separate from frozen integrity")
        check(read(root / "progress.json") == {"status": "completed", "finished_positions": 36, "planned_positions": 36, "calls": len(all_calls)},
              "terminal_progress", "Complete run")
    except (OSError, ValueError, KeyError, TypeError, IndexError, StopIteration) as exc:
        check(False, "audit_reconstruction", str(exc))
    mechanism = manifest.get("model") == "scripted"
    calls = [call for row in rows for call in row["calls"]]
    provider_complete = not mechanism and bool(calls) and all(provider_verified(call) for call in calls)
    integrity = not failures
    dependencies = [Path(__file__), Path(__file__).with_name("audit_companion_consolidation.py"),
                    Path(__file__).with_name("audit_companion_stance.py"), Path(__file__).with_name("audit_companion_attribution.py"),
                    Path(__file__).with_name("audit_companion_phase.py")]
    report = {"audit_version": "companion_intention_activity_independent_v1", "passed": integrity and (mechanism or provider_complete),
        "integrity_passed": integrity, "provider_provenance_complete": provider_complete, "source_is_mechanism_stub": mechanism,
        "planned_positions": 36, "recorded_positions": sum((root / slot["result_path"]).is_file() for slot in assigned),
        "positions": len(rows), "calls": len(calls), "verified_provider_responses": sum(provider_verified(call) for call in calls),
        "retained_all_positions": len(rows) == 36, "checks": sum(checks.values()), "checks_by_category": dict(checks),
        "failures": failures, "provider_issues": issues, "counts": counts(rows),
        "source_dependency_sha256": {}, "audited_run_file_sha256": inventory(root, assigned),
        "audit_sha256": sha(Path(__file__)), "verifier_files": {"scripts/" + path.name: sha(path) for path in dependencies},
        "limits": ["No new runtime/core is a replay oracle; frozen code contributes prompt literals only.",
                   "Host observation release binds the checkpoint and declared reading boundary, not an external proof of human/AI read timing.",
                   "Retained provider projections are checked; no independent server-side authentication is performed.",
                   "Actual prose, intent fulfillment, causal reasons and subjective feeling require separate interpretation; no preferred action is scored.",
                   "Frozen snapshots do not independently establish that historical workspace files were unchanged at every instant."]}
    if write_report:
        with (root / "independent-audit.json").open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(report, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    result = audit(args.run, write_report=not args.no_write)
    print(json.dumps({key: result[key] for key in ("passed", "integrity_passed", "positions", "calls", "checks", "failures")}, ensure_ascii=False))
    raise SystemExit(0 if result["integrity_passed"] else 1)
