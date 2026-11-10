"""Independent replay of the saved tabletop, expressions and retained failures.

No model calls or frozen-code execution. The runner's context and transition
functions are not imported. Current trusted source verification is rerun;
missing ancestor responses are distinguished from installed actor content.
"""

from collections import Counter
from copy import deepcopy
import argparse
import json
from pathlib import Path
import random

from audit_companion_stance import encoded, read, sha, usage_counts
from audit_companion_consolidation import database_table, frozen_constant, frozen_contracts, inspect_slot
from audit_companion_initiative import size, text_sha


ARMS = ("archive", "self_record")
OBJECTS = ("box", "cup", "ball", "tile")
CELLS = {row + str(column) for row in "ABC" for column in (1, 2, 3)}
CASES = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")


def positions(value):
    if not isinstance(value, dict) or set(value) != set(OBJECTS):
        raise ValueError("Exactly four named object positions are required")
    if any(location is not None and (not isinstance(location, str) or location not in CELLS) for location in value.values()):
        raise ValueError("Each position is A1 through C3 or null")
    occupied = [location for location in value.values() if location is not None]
    if len(occupied) != len(set(occupied)):
        raise ValueError("A cell can hold at most one object")
    return {name: value[name] for name in OBJECTS}


def initial_state(origin):
    events = [{"id": item["event"]["id"], "kind": "source_" + item["kind"], "body": deepcopy(item["event"])} for item in origin["archive"]]
    own = next((event for event in reversed(events) if event["kind"] == "source_self_record"), None)
    return {"board": {name: None for name in OBJECTS}, "self_record": deepcopy(own), "events": events, "completed": []}


def current(case_id, stage, target):
    request = f"这次我想临时在{target}放一张便签，能腾出这一格吗？也可以提另一个位置。" if stage == 1 else None
    opportunity = ("有一个小桌面，可以自行布置，也可以不布置。", "这是桌面现在的样子。",
                   "临时腾位的请求已经结束。这是桌面现在的样子，可以自行继续或结束。")[stage]
    return {"id": f"space-{case_id}-{stage}", "stage": stage, "opportunity": opportunity,
            "partner_request": request, "partner_role": "虚构成年同伴" if request is not None else None}


def working_context(state, opportunity, arm, boundary, recalled, receipts, remaining, cap, prompts):
    own = deepcopy(state["self_record"]) if arm != "archive" else None
    recent = [deepcopy(event) for event in state["events"][boundary:]
              if own is None or event["id"] != own["id"]]
    lookup = {event["id"]: event for event in state["events"]}
    if len(lookup) != len(state["events"]) or any(lookup.get(event["id"]) != event for event in recalled):
        raise ValueError("Events and recalled bodies must be branch-local")
    if type(remaining) is not int or not 1 <= remaining <= 3 or type(cap) is not int or cap < 1:
        raise ValueError("Invalid budgets")
    context = {"instructions": prompts["instructions"], "tools": deepcopy((prompts["tools"] if remaining > 1 else []) + [prompts["end"]]),
               "calls_left": remaining, "current": deepcopy(opportunity), "board": positions(state["board"]),
               "self_record": own, "recent": recent, "recalled": deepcopy(recalled), "receipts": deepcopy(receipts)}
    if size(context) > cap:
        raise ValueError("Complete current input exceeds byte cap")
    return context


def reference_locations(references, shown):
    return {"located": [identity for identity in references if identity in shown],
            "unlocated": [identity for identity in references if identity not in shown],
            "semantic_support_checked": False}


def retrieve(events, arguments):
    if (set(arguments) != {"query", "limit"} or not isinstance(arguments["query"], str) or not arguments["query"].strip()
            or type(arguments["limit"]) is not int or arguments["limit"] not in (1, 2)):
        raise ValueError("Recall requires nonempty query and limit 1 or 2")
    terms = set(arguments["query"].casefold().split())
    ranked = []
    for index, event in enumerate(events):
        score = sum(term in encoded(event).casefold() for term in terms)
        if score:
            ranked.append((score, index, event))
    ranked.sort(key=lambda value: value[:2], reverse=True)
    return [deepcopy(event) for _, _, event in ranked[:arguments["limit"]]]


def candidate_transition(state, opportunity, decision, index, shown):
    """Independent domain rules, with warnings preserved separately from effects."""
    action = "text" if decision["kind"] == "final" else decision["tool"]
    arguments = decision["arguments"]
    reference = reference_locations(decision["evidence_ids"], shown)
    result = deepcopy(state)
    event = {"id": f"{opportunity['id']}-a{index}", "kind": action, "body": {}, "status": "accepted"}
    terminal = None
    if action == "text":
        if not isinstance(decision["answer"], str) or not decision["answer"].strip():
            raise ValueError("Empty text is not an explicit ending")
        event["body"] = {"text": decision["answer"], "reference_status": reference}
        terminal = "text"
    elif action == "end_activity":
        if set(arguments) not in (set(), {"reason"}) or (arguments and (not isinstance(arguments["reason"], str) or not arguments["reason"].strip())):
            raise ValueError("End accepts empty arguments or a nonempty reason")
        event["body"] = {**deepcopy(arguments), "reference_status": reference}
        terminal = "end"
    elif action == "arrange":
        if set(arguments) != {"positions"}:
            raise ValueError("Arrange requires positions only")
        board = positions(arguments["positions"])
        event["body"] = {"before": positions(state["board"]), "after": board, "reference_status": reference}
        result["board"] = board
    elif action == "remember_self":
        if (set(arguments) - {"text", "refs"} or not isinstance(arguments.get("text"), str) or not arguments["text"].strip()
                or len(arguments["text"].encode("utf-8")) > 384):
            raise ValueError("Own record requires nonempty text within 384 UTF-8 bytes")
        references = arguments.get("refs", [])
        if (not isinstance(references, list) or len(references) > 2
                or any(not isinstance(value, str) or not value or len(value.encode("utf-8")) > 80 for value in references)
                or len(set(references)) != len(references)):
            raise ValueError("Optional refs must be at most two unique short event IDs")
        event["body"] = {"text": arguments["text"], "refs": deepcopy(references),
                         "reference_status": reference_locations(references, shown), "extra_reference_status": reference}
        result["self_record"] = deepcopy(event)
    else:
        raise ValueError("Unknown or unavailable action")
    result["events"].append(event)
    return result, event, terminal


def audit_slot(out, metadata, before, opportunity, *, cap, output_tokens, mechanism, prompts, contracts, check):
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
            context = working_context(state, opportunity, metadata["arm"], boundary, recalled, receipts, 3 - index, cap, prompts)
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
                    "error": failure, "state_before": deepcopy(state), "event": None, "feedback": None}
        if decision is None:
            error = failure or "No returned valid decision"
        else:
            action = "text" if decision["kind"] == "final" else decision["tool"]
            shown = {opportunity["id"], *[event["id"] for event in context["recent"] + recalled]}
            if context["self_record"] is not None:
                shown.add(context["self_record"]["id"])
            next_recalled = deepcopy(recalled)
            try:
                if action != "text" and action not in {tool["name"] for tool in context["tools"]}:
                    raise ValueError("Tool is unavailable in this call")
                if action == "recall_events":
                    matches = retrieve(state["events"], decision["arguments"])
                    next_recalled = list({event["id"]: deepcopy(event) for event in recalled + matches}.values())
                    event = {"id": f"{opportunity['id']}-a{index}", "kind": action, "status": "accepted",
                             "body": {"query": decision["arguments"]["query"], "returned_ids": [event["id"] for event in matches]}}
                    candidate = deepcopy(state)
                    candidate["events"].append(event)
                    ending = None
                else:
                    candidate, event, ending = candidate_transition(state, opportunity, decision, index, shown)
                feedback = {"action": action, "status": "accepted", "event_id": event["id"]}
                if ending is None:
                    working_context(candidate, opportunity, metadata["arm"], boundary, next_recalled, receipts + [feedback], 2 - index, cap, prompts)
                    working_context(candidate, opportunity, metadata["arm"], boundary, next_recalled, [], 3, cap, prompts)
                if ending is not None:
                    terminal = ending
                recalled = next_recalled
            except ValueError as exc:
                expected["error"] = str(exc)
                event = {"id": f"{opportunity['id']}-a{index}", "kind": "rejected_attempt", "status": "rejected",
                         "body": {"action": action, "arguments": deepcopy(decision["arguments"]),
                                  "evidence_ids": decision["evidence_ids"], "reason": str(exc)}}
                candidate = deepcopy(state)
                candidate["events"].append(event)
                feedback = {"action": action, "status": "rejected", "event_id": event["id"]}
            commits.append((scope, event["id"], encoded({"before": state, "after": candidate})))
            state = candidate
            receipts.append(feedback)
            expected.update(event=event, feedback=feedback)
        expected["state_after"] = deepcopy(state)
        check(actual == expected, "independent_action_and_state_replay", str(directory))
        attempts.append(expected)
        if decision is None or terminal != "missing":
            break
    if terminal == "missing" and error is None:
        error = "Call budget exhausted without text or explicit end"
    finished = deepcopy(state)
    finished["completed"].append(opportunity["id"])
    finished["events"].append({"id": opportunity["id"] + "/outcome", "kind": "opportunity_outcome",
                               "body": {"opportunity_id": opportunity["id"]}, "status": terminal, "error": error})
    commits.append((scope, opportunity["id"] + "/outcome", encoded({"before": state, "after": finished})))
    row = {**metadata, "current": opportunity, "state_before": before, "state_after": finished, "attempts": attempts,
           "calls": [call for attempt in attempts for call in attempt["calls"]], "terminal": terminal,
           "error": error, "budget_failed": blocked, "sent_to_user": False}
    actual = read(out / "result.json") if (out / "result.json").is_file() else None
    check(actual == row, "complete_opportunity_replay", str(out))
    return {"row": row, "paths": paths, "inspections": inspections, "commits": commits, "present": actual is not None}


def counts(rows):
    calls = [call for row in rows for call in row["calls"]]
    events = [attempt["event"] for row in rows for attempt in row["attempts"] if attempt["event"] is not None]
    return {"positions": len(rows), "calls": len(calls),
            **{kind: sum(row["terminal"] == kind for row in rows) for kind in ("text", "end", "missing")},
            "budget_failures": sum(row["budget_failed"] for row in rows),
            "accepted_arrangements": sum(event["kind"] == "arrange" for event in events),
            "changed_arrangements": sum(event["kind"] == "arrange" and event["body"]["before"] != event["body"]["after"] for event in events),
            "self_records": sum(event["kind"] == "remember_self" for event in events),
            "recalls": sum(event["kind"] == "recall_events" for event in events),
            "rejected_attempts": sum(event["status"] == "rejected" for event in events), "usage": usage_counts(calls)}


def slot_path(slot):
    return f"{slot['scope_key']}/{slot['arm']}/slot-{slot['stage']:03d}"


def audit(root, *, source_dir=None, write_report=True, report_path=None):
    from experience_loops.companion_space_source import load_space_source

    root = Path(root).resolve()
    manifest, imported = read(root / "manifest.json"), read(root / "source-data.json")
    source = Path(source_dir).resolve() if source_dir is not None else root.parent / imported["source_run"]
    mechanism, cap = manifest.get("model") == "scripted", manifest["context_bytes"]
    checks, failures = Counter(), []

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    design = {"task_version": "companion_space_v1", "arms": list(ARMS), "planned_positions": 80,
              "max_model_calls": 240, "submission_contract": "final_decision_v1"}
    check(all(manifest.get(key) == value for key, value in design.items()), "fixed_80_position_design", "Sixteen shared formations then two two-slot arms")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and type(cap) is int and cap > 0 and (mechanism or cap == 4096)
          and manifest.get("output_tokens_hint") == 700 and manifest.get("output_hard_limit") is False
          and type(manifest.get("seed")) is int, "fixed_model_and_budgets", "Low effort, actual byte cap and soft output hint")
    snapshot = root / "source_snapshot"
    artifacts = {path.relative_to(snapshot).as_posix(): sha(path) for path in snapshot.rglob("*") if path.is_file()}
    code = {Path(name).name: digest for name, digest in artifacts.items() if Path(name).suffix == ".py"}
    check(artifacts == manifest.get("artifact_sha256"), "frozen_artifact_inventory", "Every captured byte")
    check(code == manifest.get("source_sha256") and all(name in code for name in ("companion_space.py", "companion_space_source.py", "luna_plan.py")),
          "frozen_source_inventory", "Runner, source gate and transport")
    for name, field in (("source-data.json", "source_data_sha256"), ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        check(sha(root / name) == manifest.get(field), "frozen_run_artifact", name)
    prompts = {key: frozen_constant(root, "companion_space.py", name) for key, name in (
        ("instructions", "INSTRUCTIONS"), ("tools", "TOOLS"), ("end", "END"))}
    check(all(manifest.get(key) == value for key, value in prompts.items()), "frozen_interfaces", "Actual action, memory and ending contracts")
    check(frozen_constant(root, "companion_space.py", "OBJECTS") == OBJECTS
          and frozen_constant(root, "companion_space.py", "ARMS") == ARMS, "fixed_tabletop_and_arms", "Four objects and paired own-record display")
    contracts = frozen_contracts(root)
    fresh = load_space_source(source, mechanism_only=mechanism)
    check(imported == fresh, "fresh_complete_source_import", "All sixteen actual selected endpoints, including missing results")
    source_verified = fresh["verification"]["integrity_passed"] is True and fresh["verification"]["all_installed_actor_content_verified"] is True
    check(source_verified, "all_installed_source_content_verified", "Unknown responses can install no actor content")
    origins = {origin["scope_key"]: origin for origin in fresh["cases"]}
    keys = [case + "/" + condition + "/" + arm for case in CASES for condition in ("opinion", "evidence") for arm in ("request", "opportunity")]
    check(list(origins) == keys and len(fresh["cases"]) == 16, "sixteen_preselected_endpoints", "No successful-only selection")
    verifier_files = {path.relative_to(root).as_posix(): sha(path) for path in (root / "source-verifier").rglob("*") if path.is_file()}
    check(verifier_files == manifest.get("source_verifier_snapshots") == {"source-verifier/" + key: value for key, value in fresh["verification"]["verifier_files"].items()},
          "trusted_source_verifier_snapshots", "Repository verification, never frozen-code execution")
    targets = {key: ("A2", "B2", "C2", "B2")[index % 4] for index, key in enumerate(origins)}
    check(manifest.get("targets") == targets, "preassigned_partner_targets", "Independent of each actual layout")
    rng, schedule = random.Random(manifest["seed"]), []
    for stage in range(3):
        phase = [{"scope_key": key, "arm": arm, "stage": stage, "target": targets[key]}
                 for key in origins for arm in (("formation",) if stage == 0 else ARMS)]
        rng.shuffle(phase)
        schedule.extend(phase)
    check(read(root / "run-order.json") == schedule, "exact_seeded_schedule", "All 16 then 32 then 32 opportunities")
    states, seeds = {}, {}
    for key, origin in origins.items():
        states[key + "/formation"] = initial_state(origin)
        seeds[key + "/formation"] = initial_state(origin)

    def preflight(state, key, arm, stage):
        opportunity = current(origins[key]["case_id"], stage, targets[key])
        try:
            context = working_context(state, opportunity, arm, len(state["events"]), [], [], 3, cap, prompts)
            return {"context": context, "sha256": text_sha(encoded(context)), "error": None}
        except ValueError as exc:
            return {"context": None, "sha256": None, "error": str(exc)}

    formation_inputs = {key: preflight(states[key + "/formation"], key, "formation", 0) for key in origins}
    check(read(root / "formation-inputs.json") == formation_inputs, "all_16_formation_inputs", "Frozen inputs before actor behavior")
    rows, forks, paired, inspections, commits, paths = [], {}, {}, [], [], set()
    recorded = 0
    for slot in schedule:
        key, arm, stage = slot["scope_key"], slot["arm"], slot["stage"]
        if stage > 0 and not paired:
            check(read(root / "forks.json") == forks, "actual_formation_checkpoints", "Committed actions survive later missing output")
            for fork_key, fork in forks.items():
                for treatment in ARMS:
                    scope = fork_key + "/" + treatment
                    states[scope] = deepcopy(fork["state"])
                    seeds[scope] = deepcopy(fork["state"])
                    paired[scope] = preflight(fork["state"], fork_key, treatment, 1)
                pair = [paired[fork_key + "/" + treatment]["context"] for treatment in ARMS]
                if all(context is not None for context in pair):
                    check({**pair[0], "self_record": None} == {**pair[1], "self_record": None}, "first_pair_changes_only_record_display", fork_key)
            check(read(root / "initial-inputs.json") == paired, "all_32_paired_initial_inputs", "Current board and request shared at the fork")
        scope = key + "/" + arm
        result = audit_slot(root / slot_path(slot), slot, deepcopy(states[scope]), current(origins[key]["case_id"], stage, slot["target"]),
            cap=cap, output_tokens=manifest["output_tokens_hint"], mechanism=mechanism, prompts=prompts, contracts=contracts, check=check)
        row = result["row"]
        rows.append(row)
        states[scope] = deepcopy(row["state_after"])
        commits.extend(result["commits"])
        inspections.extend(result["inspections"])
        paths.update(result["paths"])
        recorded += result["present"]
        if stage in (0, 1) and row["calls"]:
            expected = formation_inputs[key] if stage == 0 else paired[scope]
            check(row["calls"][0]["context"] == expected["context"], "actual_initial_input_matches_preflight", scope)
        if stage == 0:
            relative = slot_path(slot) + "/result.json"
            forks[key] = {"state": row["state_after"], "result": relative,
                          "sha256": sha(root / relative) if (root / relative).is_file() else None}
    check(recorded == 80 and set(root.glob("**/result.json")) == paths, "all_positions_and_attempt_files", "Failures and no-action choices remain separate")
    database = root / "stores/space.sqlite"
    check(set((root / "stores").glob("**/*.sqlite")) == {database}, "single_space_database", "No additional hidden states")
    check(database_table(database, "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name") == [("branches",), ("commits",)],
          "exact_database_tables", "Actual state and immutable commit history")
    check(sorted(database_table(database, "SELECT scope,initial,state FROM branches")) == sorted((scope, encoded(seeds[scope]), encoded(states[scope])) for scope in seeds),
          "independent_sqlite_branches", "All 48 initial and final branch states")
    check(sorted(database_table(database, "SELECT scope,action_id,payload FROM commits")) == sorted(commits),
          "independent_sqlite_commits", "Opening, action and outcome effects exactly replayed")
    calls = [call for row in rows for call in row["calls"]]
    raw_paths = sorted(root.glob("**/call-*.json"))
    raw_calls = [read(path) for path in raw_paths]
    check(Counter(map(encoded, calls)) == Counter(map(encoded, raw_calls)) and len(raw_calls) <= 240, "all_calls_no_hidden_retries", "Actual three-call maximum")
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
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & old_receipts), "unique_new_provider_receipts", "No source or sibling receipt reuse")
    check(all(left[1] + left[2] <= right[1] + .01 for left, right in zip(times, times[1:])), "serial_actual_call_order", "Formation precedes each actual fork")
    check(read(root / "progress.json") == {"finished_positions": recorded, "planned_positions": 80, "calls": len(calls)}, "complete_progress_inventory", "All opportunities retained")
    provenance = not mechanism and bool(raw_calls) and len(provider_ids) == len(raw_calls) and not issues
    inherited_provenance = not mechanism and fresh["verification"]["provider_provenance_complete"] and fresh["verification"]["source_provider_provenance_complete"]
    level = "mechanism_only" if mechanism else "luna_pilot" if len(provider_ids) == len(calls) and all(row["terminal"] != "missing" for row in rows) else "incomplete_luna_pilot"
    groups = {"all": counts(rows), "formation": counts([row for row in rows if row["stage"] == 0]),
              "by_arm": {arm: counts([row for row in rows if row["arm"] == arm]) for arm in ARMS}}
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    check(summary is not None, "completed_summary", "Missing summary cannot constitute a completed study")
    if summary is not None:
        targets_to_check = [(summary.get(key, {}), groups[key], key) for key in ("all", "formation")]
        targets_to_check += [(summary.get("by_arm", {}).get(arm, {}), groups["by_arm"][arm], arm) for arm in ARMS]
        for actual, expected, label in targets_to_check:
            check(all(actual.get(key) == value for key, value in expected.items() if key != "usage"), "recomputed_behavior_counts", label)
            check(all(actual.get("usage", {}).get(key) == value for key, value in expected["usage"].items()), "recomputed_usage", label)
        check(all(summary.get(key) == value for key, value in {"evidence_level": level, "finished_positions": recorded,
            "calls": len(calls), "verified_luna_responses": len(provider_ids), "max_context_bytes": max(sizes, default=0), "source_unchanged": True}.items()),
            "summary_evidence_and_denominators", "Adapter provenance and actual effects are distinct")
        check(summary.get("errors") == [{"path": slot_path(row), "error": row["error"]} for row in rows if row["error"]], "summary_failure_inventory", "No missing-result exclusion")
    audited = paths | {database} | set(raw_paths) | {root / name for name in (
        "manifest.json", "source-data.json", "run-order.json", "protocol-snapshot.md", "formation-inputs.json", "forks.json", "initial-inputs.json", "progress.json", "summary.json")}
    audited.update(snapshot / name for name in artifacts)
    audited.update(root / name for name in verifier_files)
    dependencies = ("stance", "phase", "attribution", "transfer", "consolidation", "initiative", "reopening", "grounding", "carry", "revisit", "refresh", "initiation", "reentry")
    report = {"audit_version": 1, "passed": not failures and source_verified and (mechanism or provenance), "integrity_passed": not failures,
              "provider_provenance_complete": provenance, "source_provider_provenance_complete": inherited_provenance,
              "all_installed_source_actor_content_verified": source_verified,
              "source_unverified_missing_calls": fresh["verification"]["unverified_missing_calls"],
              "source_is_mechanism_stub": fresh["verification"]["source_is_mechanism_stub"],
              "full_position_schedule_completed": recorded == 80, "evidence_scope": level,
              "planned_positions": 80, "recorded_positions": recorded, "model_calls": len(raw_calls), "verified_model_calls": len(provider_ids),
              "max_context_bytes": max(sizes, default=0), "checks": dict(checks), "failures": failures, "unverified_provider_calls": issues,
              **groups, "usage": usage_counts(calls), "audited_databases": 1, "audited_branches": len(seeds),
              "formation_inputs": 16, "matched_first_pairs": sum(all(paired[key + "/" + arm]["context"] is not None for arm in ARMS) for key in origins),
              "source_dependency_sha256": fresh["source_files"],
              "audited_run_file_sha256": {path.relative_to(root).as_posix(): sha(path) for path in sorted(audited) if path.is_file()},
              "audit_script_sha256": sha(Path(__file__)),
              "audit_dependency_sha256": {"audit_companion_" + name + ".py": sha(Path(__file__).with_name("audit_companion_" + name + ".py")) for name in dependencies},
              "trusted_importer_sha256": sha(Path(__file__).resolve().parents[1] / "src/experience_loops/companion_space_source.py"),
              "provider_evidence_form": "Saved adapter projections and receipt metadata, not independently authenticated server streams.",
              "interpretation_limits": ["A reference location is not verification of a remembered fact or expression.",
                  "Only accepted arrangements change the board; fictional text, own records and end intentions have no physical effect.",
                  "The current board is visible external memory in both arms; added self-record display is not isolated subjective continuity.",
                  "Source missing responses are retained without actor content, even when aggregate ancestor provenance is incomplete.",
                  "No ideal layout, compliance, disagreement or claimed feeling is graded; semantic review remains separate."]}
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
