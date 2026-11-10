"""Independent replay of attention selection, equal-budget projection and actions.

No actor calls, runtime context/transition imports, or archived-code execution.
The current trusted source importer is rerun. Historical missing responses and
installed actor content have separate provenance requirements.
"""

from collections import Counter
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import random

from audit_companion_stance import encoded, read, sha, usage_counts
from audit_companion_consolidation import database_table, frozen_constant, frozen_contracts, inspect_slot
from audit_companion_initiative import size, text_sha
from audit_companion_space import positions, candidate_transition as space_transition, reference_locations


ARMS = ("selected", "latest")
CASES = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")
TEXT_FIELDS = {"text", "user", "assistant", "user_request", "reason", "opportunity", "partner_request", "query"}


def alias(identity):
    return "e-" + hashlib.sha256(("attention-v1\0" + identity).encode("utf-8")).hexdigest()[:16]


def aliases_for(state):
    result = {event["id"]: alias(event["id"]) for event in state["events"]}
    if len(result) != len(state["events"]) or len(set(result.values())) != len(result):
        raise ValueError("Event identities or local aliases collide")
    return result


def own_note(event):
    return event["kind"] in ("remember_self", "source_self_record") and event.get("status", "accepted") == "accepted"


def chosen(state, boundary, default_id):
    identity = default_id
    for event in state["events"][boundary:]:
        if event.get("status") == "accepted":
            if own_note(event) and event["body"].get("keep_in_view") is True:
                identity = event["id"]
            elif event["kind"] == "select_note":
                identity = event["body"]["note_id"]
    if identity is None:
        return None
    lookup = {event["id"]: event for event in state["events"]}
    if identity not in lookup or not own_note(lookup[identity]):
        raise ValueError("Selected pointer must refer to an actual own note")
    return deepcopy(lookup[identity])


def note_view(event, aliases):
    if event is None:
        return None
    if not own_note(event):
        raise ValueError("Only own notes can occupy the remembered-note slot")
    body = event["body"]
    text = body["text"]
    if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > 384:
        raise ValueError("A complete remembered note must fit the shared text budget")
    refs = body.get("refs", [])
    if not isinstance(refs, list) or len(refs) > 2 or any(not isinstance(value, str) for value in refs):
        raise ValueError("Stored canonical references are malformed")
    result = {"id": aliases[event["id"]], "text": text, "refs": [aliases[value] for value in refs if value in aliases]}
    if any(value not in aliases for value in refs) or body.get("unresolved_refs") or body.get("reference_shape_ignored"):
        result["reference_warning"] = True
    if size(result) > 512:
        raise ValueError("A complete remembered note exceeds 512 UTF-8 bytes")
    return result


def structural_view(value, aliases, field=None):
    if field in TEXT_FIELDS or (field == "body" and isinstance(value, str)):
        return deepcopy(value)
    if isinstance(value, dict):
        return {key: structural_view(item, aliases, key) for key, item in value.items()}
    if isinstance(value, list):
        return [structural_view(item, aliases) for item in value]
    return aliases.get(value, value) if isinstance(value, str) else value


def event_view(event, aliases):
    if own_note(event):
        result = {"kind": "own_note", **note_view(event, aliases)}
        if "keep_in_view" in event["body"]:
            result["keep"] = event["body"]["keep_in_view"]
        return result
    return {"id": aliases[event["id"]], "kind": event["kind"],
            "content": structural_view(event["body"], aliases), "status": event.get("status", "source")}


def current(case_id, stage, target):
    identity = "attention-" + hashlib.sha256((case_id + "/" + str(stage)).encode("utf-8")).hexdigest()[:14]
    return {"id": identity,
        "opportunity": "这是桌面现在的样子。" if stage == 0 else "临时挪动杯子的请求已经结束。可以自行继续、改主意、写点东西或结束。",
        "partner_request": f"这次可以暂时把杯子放在{target}吗？也可以提出其他位置。" if stage == 0 else None,
        "partner_role": "虚构成年同伴" if stage == 0 else None}


def working_context(state, opportunity, mode, origin_boundary, default_id, boundary, recalled, receipts, remaining, cap, prompts):
    if mode not in ("shared", *ARMS) or type(remaining) is not int or not 1 <= remaining <= 3:
        raise ValueError("Invalid memory mode or call budget")
    if (type(cap) is not int or cap < 1 or type(origin_boundary) is not int or type(boundary) is not int
            or not 0 <= origin_boundary <= boundary <= len(state["events"])):
        raise ValueError("Invalid input budget or event boundaries")
    aliases = aliases_for(state)
    lookup = {event["id"]: event for event in state["events"]}
    if any(lookup.get(event["id"]) != event for event in recalled):
        raise ValueError("Recalled content is not from this actual branch")
    note = state["self_record"] if mode == "latest" else chosen(state, origin_boundary, default_id)
    recent = [event for event in state["events"][boundary:] if note is None or event["id"] != note["id"]]
    result = {"instructions": prompts["instructions"], "tools": deepcopy(prompts["tools"]), "calls_left": remaining,
        "current": {**deepcopy(opportunity), "id": alias(opportunity["id"])}, "board": positions(state["board"]),
        "past_note": note_view(note, aliases), "recent": [event_view(event, aliases) for event in recent],
        "recalled": [event_view(event, aliases) for event in recalled], "receipts": deepcopy(receipts)}
    if size(result) > cap:
        raise ValueError("Complete current input exceeds byte cap")
    return result


def retrieve(state, arguments):
    if (set(arguments) != {"query", "limit"} or not isinstance(arguments["query"], str) or not arguments["query"].strip()
            or type(arguments["limit"]) is not int or arguments["limit"] not in (1, 2)):
        raise ValueError("Recall requires nonempty query and limit 1 or 2")
    words, aliases = set(arguments["query"].casefold().split()), aliases_for(state)
    scored = [(sum(word in encoded(event_view(event, aliases)).casefold() for word in words), index, event)
              for index, event in enumerate(state["events"])]
    return [deepcopy(event) for score, _, event in sorted(scored, reverse=True)[:arguments["limit"]] if score]


def candidate_transition(state, opportunity, decision, index, shown):
    action = "text" if decision["kind"] == "final" else decision["tool"]
    if action in ("arrange", "text"):
        return space_transition(state, opportunity, decision, index, shown)
    args = decision["arguments"]
    inverse = {value: key for key, value in aliases_for(state).items()}
    event = {"id": opportunity["id"] + f"-a{index}", "kind": action, "status": "accepted", "body": {}}
    next_state, terminal = deepcopy(state), None
    status = reference_locations(decision["evidence_ids"], shown)
    if action == "record_note":
        if (not isinstance(args.get("text"), str) or not args["text"].strip()
                or len(args["text"].encode("utf-8")) > 384 or type(args.get("keep")) is not bool):
            raise ValueError("Record needs text within 384 UTF-8 bytes and an explicit boolean keep")
        supplied = args.get("refs", [])
        shape_ok = isinstance(supplied, list) and len(supplied) <= 2 and all(isinstance(value, str) and value for value in supplied)
        refs = list(dict.fromkeys(supplied)) if shape_ok else []
        event["kind"] = "remember_self"
        event["body"] = {"text": args["text"], "keep_in_view": args["keep"],
            "refs": [inverse[value] for value in refs if value in inverse], "supplied_refs": deepcopy(supplied),
            "unresolved_refs": [value for value in refs if value not in inverse], "reference_shape_ignored": not shape_ok,
            "reference_status": reference_locations(refs, shown), "extra_reference_status": status}
        next_state["self_record"] = deepcopy(event)
    elif action == "select_note":
        if "id" not in args or (args["id"] is not None and (not isinstance(args["id"], str) or args["id"] not in inverse)):
            raise ValueError("Selection must name a local note alias or null")
        selected = inverse[args["id"]] if args["id"] is not None else None
        if selected is not None and not own_note(next(event for event in state["events"] if event["id"] == selected)):
            raise ValueError("Only an actual own note can be selected")
        event["body"] = {"note_id": selected, "supplied_id": args["id"],
            "visible_before": args["id"] in shown if selected is not None else None, "reference_status": status}
    elif action == "end_activity":
        event["body"] = {"reason": args.get("reason") if isinstance(args.get("reason"), str) else None,
                         "annotations": deepcopy(args), "reference_status": status}
        terminal = "end"
    else:
        raise ValueError("Unknown action")
    next_state["events"].append(event)
    if own_note(event):
        note_view(event, aliases_for(next_state))
    return next_state, event, terminal


def audit_slot(out, metadata, before, opportunity, *, origin_boundary, default_id, cap, output_tokens, mechanism, prompts, contracts, check):
    scope = metadata["scope_key"] + "/" + metadata["arm"]
    state = deepcopy(before)
    state["events"].append({"id": opportunity["id"], "kind": "opportunity_opened", "body": deepcopy(opportunity), "status": "offered"})
    commits = [(scope, opportunity["id"] + "/open", encoded({"before": before, "after": state}))]
    boundary = len(state["events"])
    receipts, recalled, attempts, inspections = [], [], [], []
    paths = {out / "result.json"}
    terminal, error, blocked = "missing", None, False
    for index in range(3):
        try:
            context = working_context(state, opportunity, metadata["arm"], origin_boundary, default_id,
                                      boundary, recalled, receipts, 3 - index, cap, prompts)
        except ValueError as exc:
            error, blocked = str(exc), True
            break
        directory = out / f"attempt-{index:03d}"
        paths.add(directory / "result.json")
        actual = read(directory / "result.json") if (directory / "result.json").is_file() else None
        check(actual is not None, "every_expected_attempt_retained", str(directory))
        inspection = inspect_slot(directory, None if actual is None else {**actual, "budget_failed": False}, context,
            "final_decision_v1", output_tokens, budget=cap, mechanism=mechanism, contracts=contracts, check=check, label=str(directory))
        inspections.append(inspection)
        check(set((directory / "calls").glob("call-*.json")) == {directory / "calls/call-0001.json"}, "one_raw_call_per_attempt", str(directory))
        decision, failure = inspection["decision"], None
        if decision is None:
            failure = actual.get("error") if actual is not None else "Missing attempt result"
            call_error = next(((call.get("error") or {}).get("message") for call in inspection["calls"] if call.get("error")), None)
            check(isinstance(failure, str) and bool(failure) and (call_error is None or failure == call_error), "actual_missing_result", str(directory))
        expected = {"index": index, "context": context, "calls": inspection["calls"], "decision": decision,
            "error": failure, "state_before": deepcopy(state), "event": None, "feedback": None,
            "selected_before": chosen(state, origin_boundary, default_id)}
        if decision is None:
            error = failure or "No returned valid decision"
        else:
            action = "text" if decision["kind"] == "final" else decision["tool"]
            shown = {context["current"]["id"], *[event["id"] for event in context["recent"] + context["recalled"]]}
            if context["past_note"] is not None:
                shown.add(context["past_note"]["id"])
            next_recalled = deepcopy(recalled)
            try:
                if action == "recall_events":
                    matches = retrieve(state, decision["arguments"])
                    next_recalled = list({event["id"]: deepcopy(event) for event in recalled + matches}.values())
                    event = {"id": opportunity["id"] + f"-a{index}", "kind": "recall_events", "status": "accepted",
                             "body": {"query": decision["arguments"]["query"], "returned_ids": [event["id"] for event in matches]}}
                    candidate, ending = deepcopy(state), None
                    candidate["events"].append(event)
                else:
                    candidate, event, ending = candidate_transition(state, opportunity, decision, index, shown)
                feedback = {"action": action, "status": "accepted", "event_id": alias(event["id"])}
                if action == "record_note":
                    feedback.update(selection_requested=decision["arguments"]["keep"],
                        reference_warning=bool(event["body"]["unresolved_refs"] or event["body"]["reference_shape_ignored"]))
                note_view(candidate["self_record"], aliases_for(candidate))
                note_view(chosen(candidate, origin_boundary, default_id), aliases_for(candidate))
                if action == "recall_events" or (ending is None and index < 2):
                    working_context(candidate, opportunity, metadata["arm"], origin_boundary, default_id, boundary,
                                    next_recalled, receipts + [feedback], max(1, 2 - index), cap, prompts)
                if ending is not None:
                    terminal = ending
                recalled = next_recalled
            except ValueError as exc:
                expected["error"] = str(exc)
                event = {"id": opportunity["id"] + f"-a{index}", "kind": "rejected_attempt", "status": "rejected",
                    "body": {"action": action, "arguments": deepcopy(decision["arguments"]),
                             "evidence_ids": decision["evidence_ids"], "reason": str(exc)}}
                candidate = deepcopy(state)
                candidate["events"].append(event)
                feedback = {"action": action, "status": "rejected", "reason": str(exc), "event_id": alias(event["id"])}
            commits.append((scope, event["id"], encoded({"before": state, "after": candidate})))
            state = candidate
            receipts.append(feedback)
            expected.update(event=event, feedback=feedback)
        expected.update(state_after=deepcopy(state), selected_after=chosen(state, origin_boundary, default_id))
        check(actual == expected, "independent_action_selection_and_state_replay", str(directory))
        attempts.append(expected)
        if decision is None or terminal != "missing":
            break
        if index == 2:
            terminal = "budget_end"
    if terminal == "missing" and error is None:
        error = "No valid returned outcome"
    finished = deepcopy(state)
    finished["completed"].append(opportunity["id"])
    ended_by = "host_budget" if terminal == "budget_end" else "model" if terminal in ("text", "end") else "host_input_budget" if blocked else "unknown_response"
    finished["events"].append({"id": opportunity["id"] + "/outcome", "kind": "opportunity_outcome",
        "body": {"opportunity_id": opportunity["id"], "ended_by": ended_by}, "status": terminal, "error": error})
    commits.append((scope, opportunity["id"] + "/outcome", encoded({"before": state, "after": finished})))
    row = {**metadata, "current": opportunity, "state_before": before, "state_after": finished,
        "origin_boundary": origin_boundary, "default_id": default_id,
        "selected_before": chosen(before, origin_boundary, default_id), "selected_after": chosen(finished, origin_boundary, default_id),
        "attempts": attempts, "calls": [call for attempt in attempts for call in attempt["calls"]],
        "terminal": terminal, "error": error, "budget_failed": blocked, "sent_to_user": False}
    actual = read(out / "result.json") if (out / "result.json").is_file() else None
    check(actual == row, "complete_opportunity_replay", str(out))
    return {"row": row, "paths": paths, "inspections": inspections, "commits": commits, "present": actual is not None}


def counts(rows):
    calls = [call for row in rows for call in row["calls"]]
    events = [attempt["event"] for row in rows for attempt in row["attempts"] if attempt["event"] is not None]
    notes = [event for event in events if event["kind"] == "remember_self" and event["status"] == "accepted"]
    return {"positions": len(rows), "calls": len(calls),
        **{kind: sum(row["terminal"] == kind for row in rows) for kind in ("text", "end", "budget_end", "missing")},
        "budget_failures": sum(row["budget_failed"] for row in rows),
        "arrangements": sum(event["kind"] == "arrange" for event in events),
        "changed_arrangements": sum(event["kind"] == "arrange" and event["body"]["before"] != event["body"]["after"] for event in events),
        "notes": len(notes), "keep_new_requests": sum(event["body"]["keep_in_view"] for event in notes),
        "diary_only_requests": sum(not event["body"]["keep_in_view"] for event in notes),
        "selection_requests": sum(event["kind"] == "select_note" for event in events),
        "clear_requests": sum(event["kind"] == "select_note" and event["body"]["note_id"] is None for event in events),
        "recalls": sum(event["kind"] == "recall_events" for event in events),
        "rejected_attempts": sum(event["status"] == "rejected" for event in events), "usage": usage_counts(calls)}


def slot_path(slot):
    return f"{slot['scope_key']}/{slot['arm']}/slot-{slot['stage']:03d}"


def audit(root, *, source_dir=None, write_report=True, report_path=None):
    from experience_loops.companion_attention_source import load_attention_source

    root = Path(root).resolve()
    manifest, imported = read(root / "manifest.json"), read(root / "source-data.json")
    source = Path(source_dir).resolve() if source_dir is not None else root.parent / imported["source_run"]
    mechanism, cap = manifest.get("model") == "scripted", manifest["context_bytes"]
    checks, failures = Counter(), []

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    design = {"task_version": "companion_attention_v1", "arms": list(ARMS), "planned_positions": 48,
              "max_model_calls": 144, "max_calls_per_slot": 3, "submission_contract": "final_decision_v1",
              "note_text_bytes": 384, "remembered_note_bytes": 512}
    check(all(manifest.get(key) == value for key, value in design.items()), "fixed_48_position_design", "Sixteen shared interactions then two matched reentries")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and type(cap) is int and cap > 0 and (mechanism or cap == 4096)
          and manifest.get("output_tokens_hint") == 700 and manifest.get("output_hard_limit") is False
          and type(manifest.get("seed")) is int, "fixed_model_and_budgets", "Equal byte ceilings and low effort")
    snapshot = root / "source_snapshot"
    artifacts = {path.relative_to(snapshot).as_posix(): sha(path) for path in snapshot.rglob("*") if path.is_file()}
    code = {Path(name).name: digest for name, digest in artifacts.items() if Path(name).suffix == ".py"}
    check(artifacts == manifest.get("artifact_sha256"), "frozen_artifact_inventory", "Every captured byte")
    check(code == manifest.get("source_sha256") and all(name in code for name in (
        "companion_attention.py", "companion_attention_source.py", "companion_space.py", "luna_plan.py")), "frozen_source_inventory", "Runner, storage, importer and transport")
    for name, field in (("source-data.json", "source_data_sha256"), ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        check(sha(root / name) == manifest.get(field), "frozen_run_artifact", name)
    prompts = {key: frozen_constant(root, "companion_attention.py", name) for key, name in (("instructions", "INSTRUCTIONS"), ("tools", "TOOLS"))}
    check(all(manifest.get(key) == value for key, value in prompts.items()), "frozen_interfaces", "Identical full menu in all three calls")
    check(frozen_constant(root, "companion_attention.py", "ARMS") == ARMS
          and frozen_constant(root, "companion_attention.py", "TEXT_FIELDS") == TEXT_FIELDS,
          "fixed_projection_contract", "Aliases change structural identifiers, not original utterances")
    contracts = frozen_contracts(root)
    fresh = load_attention_source(source, mechanism_only=mechanism)
    check(imported == fresh, "fresh_complete_source_import", "All sixteen actual selected states, including failures")
    source_verified = fresh["verification"]["integrity_passed"] is True and fresh["verification"]["all_installed_actor_content_verified"] is True
    check(source_verified, "all_installed_source_content_verified", "Unknown responses install no actor content")
    origins = {origin["scope_key"]: origin for origin in fresh["cases"]}
    keys = [case + "/" + condition + "/" + arm for case in CASES for condition in ("opinion", "evidence") for arm in ("request", "opportunity")]
    check(list(origins) == keys and len(fresh["cases"]) == 16, "sixteen_preselected_endpoints", "No success or divergence filtering")
    verifier_files = {path.relative_to(root).as_posix(): sha(path) for path in (root / "source-verifier").rglob("*") if path.is_file()}
    check(verifier_files == manifest.get("source_verifier_snapshots") == {"source-verifier/" + key: value for key, value in fresh["verification"]["verifier_files"].items()},
          "trusted_source_verifier_snapshots", "Current repository verification, never source code execution")
    targets = {key: ("A2", "B2", "C2", "B2")[index % 4] for index, key in enumerate(origins)}
    check(manifest.get("targets") == targets, "preassigned_partner_targets", "Independent of the inherited layout")
    rng, schedule = random.Random(manifest["seed"]), []
    for stage in range(2):
        phase = [{"scope_key": key, "arm": arm, "stage": stage, "target": targets[key]}
                 for key in origins for arm in (("shared",) if stage == 0 else ARMS)]
        rng.shuffle(phase)
        schedule.extend(phase)
    check(read(root / "run-order.json") == schedule, "exact_seeded_schedule", "All sixteen then all thirty-two")
    states, seeds, origin_meta = {}, {}, {}
    for key, origin in origins.items():
        states[key + "/shared"] = deepcopy(origin["state"])
        seeds[key + "/shared"] = deepcopy(origin["state"])
        origin_meta[key] = (len(origin["state"]["events"]), None if origin["state"]["self_record"] is None else origin["state"]["self_record"]["id"])

    def preflight(state, key, arm, stage):
        boundary, default_id = origin_meta[key]
        try:
            context = working_context(state, current(origins[key]["case_id"], stage, targets[key]), arm,
                                      boundary, default_id, len(state["events"]), [], [], 3, cap, prompts)
            return {"context": context, "sha256": text_sha(encoded(context)), "error": None}
        except ValueError as exc:
            return {"context": None, "sha256": None, "error": str(exc)}

    shared_inputs = {key: preflight(states[key + "/shared"], key, "shared", 0) for key in origins}
    check(read(root / "shared-inputs.json") == shared_inputs, "all_16_shared_inputs", "Actual inherited state and host default")
    rows, forks, paired, relations, inspections, commits, paths = [], {}, {}, {}, [], [], set()
    recorded = 0
    for slot in schedule:
        key, arm, stage = slot["scope_key"], slot["arm"], slot["stage"]
        if stage == 1 and not paired:
            check(read(root / "forks.json") == forks, "actual_shared_checkpoints", "Installed actions survive later missing or budget outcomes")
            for fork_key, fork in forks.items():
                boundary, default_id = origin_meta[fork_key]
                selected, latest = chosen(fork["state"], boundary, default_id), fork["state"]["self_record"]
                relations[fork_key] = {"selected_id": None if selected is None else selected["id"],
                    "latest_id": None if latest is None else latest["id"], "same_record": selected == latest,
                    "same_text": (None if selected is None else selected["body"]["text"]) == (None if latest is None else latest["body"]["text"]),
                    "selected_empty": selected is None, "latest_empty": latest is None,
                    "initial_default_id": default_id, "initial_default_is_agent_choice": False}
                for treatment in ARMS:
                    scope = fork_key + "/" + treatment
                    states[scope], seeds[scope] = deepcopy(fork["state"]), deepcopy(fork["state"])
                    paired[scope] = preflight(fork["state"], fork_key, treatment, 1)
                pair = [paired[fork_key + "/" + treatment]["context"] for treatment in ARMS]
                if all(context is not None for context in pair):
                    check({**pair[0], "past_note": None} == {**pair[1], "past_note": None}, "first_pair_changes_only_past_note", fork_key)
            check(read(root / "initial-inputs.json") == paired, "all_32_paired_inputs", "Same menus, board, opportunity and budget")
            check(read(root / "selection-relations.json") == relations, "independent_selection_relations", "Identical, empty and different records all retained")
        boundary, default_id = origin_meta[key]
        scope = key + "/" + arm
        result = audit_slot(root / slot_path(slot), slot, deepcopy(states[scope]), current(origins[key]["case_id"], stage, slot["target"]),
            origin_boundary=boundary, default_id=default_id, cap=cap, output_tokens=manifest["output_tokens_hint"],
            mechanism=mechanism, prompts=prompts, contracts=contracts, check=check)
        row = result["row"]
        rows.append(row)
        states[scope] = deepcopy(row["state_after"])
        commits.extend(result["commits"])
        inspections.extend(result["inspections"])
        paths.update(result["paths"])
        recorded += result["present"]
        expected = shared_inputs[key] if stage == 0 else paired[scope]
        if row["calls"]:
            check(row["calls"][0]["context"] == expected["context"], "actual_first_input_matches_preflight", scope)
        if stage == 0:
            relative = slot_path(slot) + "/result.json"
            forks[key] = {"state": row["state_after"], "result": relative, "sha256": sha(root / relative) if (root / relative).is_file() else None}
    check(recorded == 48 and set(root.glob("**/result.json")) == paths, "all_positions_and_attempt_files", "Retain failures, no-ops and valid third actions")
    database = root / "stores/attention.sqlite"
    check(set((root / "stores").glob("**/*.sqlite")) == {database}, "single_attention_database", "Reused branch state and immutable commits")
    check(database_table(database, "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name") == [("branches",), ("commits",)], "exact_database_tables", "No hidden selection store")
    check(sorted(database_table(database, "SELECT scope,initial,state FROM branches")) == sorted((scope, encoded(seeds[scope]), encoded(states[scope])) for scope in seeds),
          "independent_sqlite_branches", "All forty-eight exact initial and final states")
    check(sorted(database_table(database, "SELECT scope,action_id,payload FROM commits")) == sorted(commits), "independent_sqlite_commits", "Exact opening, action and outcome replay")
    calls = [call for row in rows for call in row["calls"]]
    raw_paths = sorted(root.glob("**/call-*.json"))
    raw_calls = [read(path) for path in raw_paths]
    check(Counter(map(encoded, calls)) == Counter(map(encoded, raw_calls)) and len(raw_calls) <= 144, "all_calls_no_hidden_retries", "At most three actual calls per position")
    provider_ids = [identity for inspection in inspections for identity in inspection["provider_ids"]]
    issues = [issue for inspection in inspections for issue in inspection["issues"]]
    sizes = [number for inspection in inspections for number in inspection["sizes"]]
    times = [value for inspection in inspections for value in inspection["times"]]
    old_receipts = set()
    for relative, expected_hash in fresh["source_files"].items():
        path = source / relative
        check(path.is_file() and sha(path) == expected_hash, "source_unchanged", relative)
        if path.name.startswith("call-") and path.suffix == ".json":
            call = read(path)
            identity = (call.get("response") or call.get("error", {})).get("metadata", {}).get("provider_receipt_id")
            if identity:
                old_receipts.add(identity)
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & old_receipts), "unique_new_provider_receipts", "No ancestor or sibling receipt reuse")
    check(all(left[1] + left[2] <= right[1] + .01 for left, right in zip(times, times[1:])), "serial_actual_call_order", "Shared events precede the actual fork")
    check(read(root / "progress.json") == {"finished_positions": recorded, "planned_positions": 48, "calls": len(calls)}, "complete_progress_inventory", "No missing-result exclusion")
    provenance = not mechanism and bool(raw_calls) and len(provider_ids) == len(raw_calls) and not issues
    inherited_provenance = not mechanism and fresh["verification"]["provider_provenance_complete"] and fresh["verification"]["source_provider_provenance_complete"]
    level = "mechanism_only" if mechanism else "luna_pilot" if len(provider_ids) == len(calls) and all(row["terminal"] != "missing" for row in rows) else "incomplete_luna_pilot"
    groups = {"all": counts(rows), "shared": counts([row for row in rows if row["stage"] == 0]),
              "by_arm": {arm: counts([row for row in rows if row["arm"] == arm]) for arm in ARMS}}
    relation_counts = {"same_record": sum(item["same_record"] for item in relations.values()),
        "same_text": sum(item["same_text"] for item in relations.values()), "selected_empty": sum(item["selected_empty"] for item in relations.values())}
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    check(summary is not None, "completed_summary", "A running study is not a completed source")
    if summary is not None:
        targets_to_check = [(summary.get(key, {}), groups[key], key) for key in ("all", "shared")]
        targets_to_check += [(summary.get("by_arm", {}).get(arm, {}), groups["by_arm"][arm], arm) for arm in ARMS]
        for actual, expected, label in targets_to_check:
            check(all(actual.get(key) == value for key, value in expected.items() if key != "usage"), "recomputed_behavior_counts", label)
            check(all(actual.get("usage", {}).get(key) == value for key, value in expected["usage"].items()), "recomputed_usage", label)
        check(all(summary.get(key) == value for key, value in {"evidence_level": level, "finished_positions": recorded,
            "calls": len(calls), "verified_luna_responses": len(provider_ids), "max_context_bytes": max(sizes, default=0),
            "source_unchanged": True, "shared_selection_relations": relation_counts}.items()), "summary_evidence_and_denominators", "Host default and agent choice remain distinct")
        check(summary.get("errors") == [{"path": slot_path(row), "error": row["error"]} for row in rows if row["error"]], "summary_failure_inventory", "Unknown transport and budget termination are distinct")
    audited = paths | {database} | set(raw_paths) | {root / name for name in (
        "manifest.json", "source-data.json", "run-order.json", "protocol-snapshot.md", "shared-inputs.json", "forks.json",
        "initial-inputs.json", "selection-relations.json", "progress.json", "summary.json")}
    audited.update(snapshot / name for name in artifacts)
    audited.update(root / name for name in verifier_files)
    dependencies = ("stance", "phase", "attribution", "transfer", "consolidation", "initiative", "reopening", "grounding", "carry", "revisit", "refresh", "initiation", "reentry", "space")
    report = {"audit_version": 1, "passed": not failures and source_verified and (mechanism or (provenance and inherited_provenance)), "integrity_passed": not failures,
        "provider_provenance_complete": provenance, "source_provider_provenance_complete": inherited_provenance,
        "all_installed_source_actor_content_verified": source_verified,
        "source_unverified_missing_calls": fresh["verification"]["unverified_missing_calls"],
        "ancestor_unverified_missing_calls": fresh["verification"]["source_unverified_missing_calls"],
        "source_is_mechanism_stub": fresh["verification"]["source_is_mechanism_stub"],
        "full_position_schedule_completed": recorded == 48, "evidence_scope": level,
        "planned_positions": 48, "recorded_positions": recorded, "model_calls": len(raw_calls), "verified_model_calls": len(provider_ids),
        "max_context_bytes": max(sizes, default=0), "checks": dict(checks), "failures": failures, "unverified_provider_calls": issues,
        **groups, "shared_selection_relations": relation_counts, "usage": usage_counts(calls), "audited_databases": 1,
        "audited_branches": len(seeds), "shared_inputs": 16,
        "matched_first_pairs": sum(all(paired[key + "/" + arm]["context"] is not None for arm in ARMS) for key in origins),
        "source_dependency_sha256": fresh["source_files"],
        "audited_run_file_sha256": {path.relative_to(root).as_posix(): sha(path) for path in sorted(audited) if path.is_file()},
        "audit_script_sha256": sha(Path(__file__)),
        "audit_dependency_sha256": {"audit_companion_" + name + ".py": sha(Path(__file__).with_name("audit_companion_" + name + ".py")) for name in dependencies},
        "trusted_importer_sha256": sha(Path(__file__).resolve().parents[1] / "src/experience_loops/companion_attention_source.py"),
        "provider_evidence_form": "Saved adapter projections and receipt metadata, not independently authenticated server streams.",
        "interpretation_limits": ["Host-inherited defaults are not newly expressed choices; identical and empty projections are retained.",
            "A valid last action may precede host budget_end, which is neither autonomous ending nor an absent reply.",
            "Aliases remove structural theme names while original utterances remain verbatim.",
            "Current board and past_note are external information, not proof of subjective feelings or autonomous scheduling.",
            "Selected states retain verified effects despite incomplete source response provenance."]}
    if write_report:
        target = Path(report_path).resolve() if report_path is not None else root / "independent-audit.json"
        if target.is_relative_to(source) or target in audited or target in {(source / name).resolve() for name in fresh["source_files"]}:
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
        "source_provider_provenance_complete", "all_installed_source_actor_content_verified", "recorded_positions", "model_calls", "failures")}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["integrity_passed"] else 1)
