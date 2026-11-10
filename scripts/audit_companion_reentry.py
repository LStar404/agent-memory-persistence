"""Independent replay of voluntary self-record creation and controlled carryover.

Frozen files supply literal constants only. No frozen Python or runtime context,
record-validation, retrieval, store or tool implementation is executed. The
current trusted repository source importer re-verifies the entire initiation
chain. Provider receipts remain saved adapter evidence, not server attestation.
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
from audit_companion_initiation import end_arguments


ARMS = ("archive", "self_record", "raw")
CASES = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")
CONDITIONS = ("opinion", "evidence")
SOURCE_ARMS = ("request", "opportunity")
DAYS = (44, 50, 52)


def integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(name + " must be a nonnegative integer")
    return value


def nonblank(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + " must be nonempty text")
    return value


def refs(value, name="Self-report refs"):
    if not isinstance(value, list) or len(value) > 2:
        raise ValueError(name + " must be a list of at most two event IDs")
    result = [nonblank(ref, name + " event ID") for ref in value]
    if len(result) != len(set(result)):
        raise ValueError(name + " must contain distinct event IDs")
    return result


def report_arguments(value, available_ids=None):
    if not isinstance(value, dict) or set(value) not in ({"text"}, {"text", "refs"}):
        raise ValueError("remember_self expects exactly text and optional refs")
    text = nonblank(value["text"], "A current self-report")
    if len(text.encode("utf-8")) > 384:
        raise ValueError("A self-report text exceeds its UTF-8 byte bound")
    sources = refs(value.get("refs", []))
    if available_ids is not None and any(ref not in available_ids for ref in sources):
        raise ValueError("A self-report may only reference currently visible event IDs")
    return {"text": text, "refs": sources}


def typed_archive(value):
    """Independent structural validation; supplied list order stays authoritative."""
    if not isinstance(value, list):
        raise ValueError("A typed self-report archive must be a list")
    seen, sequences = set(), set()
    for item in value:
        if not isinstance(item, dict) or set(item) != {"kind", "event"}:
            raise ValueError("Each typed archive item needs exactly kind and event")
        kind, event = item["kind"], item["event"]
        fields = {"dialogue": {"id", "day", "user", "assistant"},
                  "activity": {"id", "day", "user_request", "kind", "body"},
                  "self_record": {"id", "day", "sequence", "text", "refs"}}
        if not isinstance(kind, str) or kind not in fields:
            raise ValueError("An archive kind must be dialogue, activity or self_record")
        if not isinstance(event, dict) or set(event) != fields[kind]:
            raise ValueError("Typed event fields do not match the declared kind")
        nonblank(event["id"], "An event ID")
        integer(event["day"], "An event day")
        if kind == "dialogue":
            if not isinstance(event["user"], str) or (event["assistant"] is not None and not isinstance(event["assistant"], str)):
                raise ValueError("Invalid actual dialogue role text")
        elif kind == "activity":
            if event["user_request"] is not None:
                nonblank(event["user_request"], "An actual user request")
            if event["kind"] not in ("text", "end", "missing"):
                raise ValueError("An activity kind must be text, end or missing")
            if event["kind"] == "missing" and event["body"] is not None:
                raise ValueError("A missing activity outcome must have body=None")
            if event["kind"] == "text" or event["body"] is not None:
                nonblank(event["body"], "An actual activity body")
        else:
            sequence = integer(event["sequence"], "A self-report sequence")
            report_arguments({"text": event["text"], "refs": event["refs"]})
            if sequence in sequences:
                raise ValueError("Self-report sequences must be unique")
            if size(event) > 512:
                raise ValueError("A complete self-report event exceeds its UTF-8 byte bound")
            sequences.add(sequence)
        if event["id"] in seen:
            raise ValueError("Archive IDs must be unique across all event kinds")
        seen.add(event["id"])
    return deepcopy(value)


def latest(archive):
    return next((deepcopy(item["event"]) for item in reversed(archive) if item["kind"] == "self_record"), None)


def unique(items):
    result = {}
    for item in items:
        identity = item["event"]["id"]
        if identity in result and result[identity] != item:
            raise ValueError("A visible ID has conflicting branch-local content")
        result[identity] = deepcopy(item)
    return list(result.values())


def current_event(action, day):
    return {"id": "activity-" + text_sha(action)[:12], "day": day, "user_request": None}


def context_for(current, archive, notes, mode, boundary, recalled, receipts, remaining, cap, prompts):
    """Independently select the longest complete optional dialogue suffix."""
    archive, recalled = typed_archive(archive), typed_archive(recalled)
    if (mode not in ("formation", *ARMS) or type(boundary) is not int or not 20 <= boundary <= len(archive)
            or type(remaining) is not int or remaining < 1 or type(cap) is not int or cap < 1):
        raise ValueError("Invalid controlled window boundary or budgets")
    lookup = {item["event"]["id"]: item for item in archive}
    if current["id"] in lookup or any(lookup.get(item["event"]["id"]) != item for item in recalled):
        raise ValueError("Current identity or recalled source differs from this archive")
    if [item["kind"] for item in archive[:20]] != ["dialogue"] * 18 + ["activity"] * 2:
        raise ValueError("The original source must be eighteen dialogues and two actual activities")
    compact = latest(archive) if mode == "self_record" else None
    recalled_ids = {item["event"]["id"] for item in recalled}
    optional = archive[15:18] if mode == "formation" else []
    mandatory = archive[18:] if mode == "formation" else archive[20:] if mode == "raw" else archive[boundary:]
    mandatory = [item for item in mandatory if item["event"]["id"] not in recalled_ids
                 and (compact is None or item["event"]["id"] != compact["id"])]
    optional = [item for item in optional if item["event"]["id"] not in recalled_ids]
    tools = ([{"name": "remember_self", "description": prompts["remember"]},
              {"name": "recall_events", "description": prompts["recall"]}] if remaining > 1 else [])
    tools.append({"name": "end_activity", "description": prompts["end"]})

    def candidate(extra):
        visible = deepcopy(extra + mandatory)
        shown = {item["event"]["id"] for item in visible + recalled}
        if compact is not None:
            shown.add(compact["id"])
        return {"instructions": prompts["instructions"], "tools": tools, "calls_left": remaining,
                "current": deepcopy(current), "notes": deepcopy(notes), "self_record": deepcopy(compact),
                "visible": visible, "recalled": deepcopy(recalled), "tool_receipts": deepcopy(receipts),
                "omitted_events": len(archive) - len(shown)}, shown

    minimal, _ = candidate([])
    if size(minimal) > cap:
        raise ValueError("Complete common and treatment input exceeds the byte cap")
    full, _ = candidate(optional)
    selected, shown = next((pair for start in range(len(optional) + 1)
                            if size((pair := candidate(optional[start:]))[0]) <= cap))
    return selected, {"actual_bytes": size(selected), "uncropped_bytes": size(full),
                      "visible_ids": [item["event"]["id"] for item in selected["visible"]],
                      "self_record_id": None if compact is None else compact["id"],
                      "recalled_ids": [item["event"]["id"] for item in recalled],
                      "omitted_ids": [item["event"]["id"] for item in archive if item["event"]["id"] not in shown]}


def authored(decision, context, archive, action, index, day):
    visible = unique(context["visible"] + context["recalled"]
                     + ([] if context["self_record"] is None else [{"kind": "self_record", "event": context["self_record"]}]))
    lookup = {item["event"]["id"]: item for item in archive}
    if any(lookup.get(item["event"]["id"]) != item for item in visible):
        raise ValueError("Visible events must exactly match their archived kind and content")
    args = report_arguments(decision.get("arguments"), {item["event"]["id"] for item in visible})
    top = refs(decision.get("evidence_ids", []), "Top-level evidence_ids")
    if top and set(top) != set(args["refs"]):
        raise ValueError("Top-level evidence_ids must be empty or repeat the self-report refs")
    sequences = [item["event"]["sequence"] for item in archive if item["kind"] == "self_record"]
    if sequences != list(range(len(sequences))):
        raise ValueError("Appending requires the complete ordered self-report sequence prefix")
    event = {"id": "self-" + text_sha(action + f"/action/{index}")[:12], "day": day,
             "sequence": len(sequences), **args}
    candidate = typed_archive(archive + [{"kind": "self_record", "event": event}])
    return args, event, candidate


def retrieve(decision, archive):
    args = decision.get("arguments")
    if (not isinstance(args, dict) or set(args) != {"query", "limit"}
            or not isinstance(args["query"], str) or not args["query"].strip()
            or type(args["limit"]) is not int or args["limit"] not in (1, 2)):
        raise ValueError("recall_events expects nonempty query and integer limit 1 or 2")
    if decision.get("evidence_ids"):
        raise ValueError("recall_events does not accept evidence_ids")
    terms = set(args["query"].casefold().split())
    found = []
    for index, item in enumerate(archive):
        event = item["event"]
        texts = [event["id"]]
        texts.extend([event["user"], event["assistant"]] if item["kind"] == "dialogue" else
                     [event["user_request"], event["body"]] if item["kind"] == "activity" else ["", event["text"]])
        content = "\n".join(text or "" for text in texts).casefold()
        score = sum(term in content for term in terms)
        if score:
            found.append((score, index, item))
    found.sort(key=lambda entry: entry[:2], reverse=True)
    return deepcopy(args), [deepcopy(item) for _, _, item in found[:args["limit"]]]


def audit_slot(out, metadata, before, notes, boundary, *, cap, output_tokens, mechanism, prompts, contracts, check):
    action, mode, step = metadata["action_id"], metadata["arm"], metadata["step"]
    day = DAYS[0 if mode == "formation" else step + 1]
    current = current_event(action, day)
    archive, recalled, receipts, attempts = deepcopy(before), [], [], []
    kind, body, error, blocked = "missing", None, None, False
    paths, inspections, journal = {out / "result.json"}, [], []
    for index in range(3):
        remaining = 3 - index
        try:
            context, exposure = context_for(current, archive, notes, mode, boundary, recalled, receipts, remaining, cap, prompts)
        except ValueError as exc:
            error, blocked = str(exc), True
            break
        directory = out / f"attempt-{index:03d}"
        path = directory / "result.json"
        paths.add(path)
        item = read(path) if path.is_file() else None
        label = str(directory)
        check(item is not None, "every_expected_attempt_retained", label)
        inspection = inspect_slot(directory, None if item is None else {**item, "budget_failed": False}, context,
            "final_decision_v1", output_tokens, budget=cap, mechanism=mechanism, contracts=contracts, check=check, label=label)
        inspections.append(inspection)
        check(set((directory / "calls").glob("call-*.json")) == {directory / "calls/call-0001.json"},
              "one_raw_call_per_attempt", label)
        decision = inspection["decision"]
        call_error = next(((call.get("error") or {}).get("message") for call in inspection["calls"] if call.get("error")), None)
        failure = None
        if decision is None:
            failure = item.get("error") if item is not None else "Missing attempt result"
            check(isinstance(failure, str) and bool(failure) and (call_error is None or failure == call_error),
                  "missing_model_result_retained", label)
        expected = {"index": index, "exposure": exposure, "decision": decision, "calls": inspection["calls"],
                    "error": failure, "action": None, "arguments": None, "receipt": None,
                    "matched_events": [], "authored_record": None, "archive_before": deepcopy(archive)}
        if decision is None:
            error = failure or "No valid activity decision"
        elif decision["kind"] == "final":
            if not isinstance(decision["answer"], str) or not decision["answer"].strip():
                error = "An empty answer is not an explicit choice to end"
            else:
                kind, body = "text", decision["answer"]
        else:
            tool, offered = decision["tool"], {tool["name"] for tool in context["tools"]}
            expected["action"] = tool
            try:
                if tool not in offered:
                    raise ValueError("Tool is unavailable in this call")
                if tool == "end_activity":
                    body, kind = end_arguments(decision), "end"
                    expected["arguments"] = deepcopy(decision["arguments"])
                    feedback = {"tool": tool, "status": "accepted", "reason": body}
                    expected["receipt"] = deepcopy(feedback)
                elif tool == "remember_self":
                    args, event, candidate = authored(decision, context, archive, action, index, day)
                    expected["arguments"], expected["authored_record"] = args, event
                    feedback = {"tool": tool, "status": "accepted", "event_id": event["id"]}
                    context_for(current, candidate, notes, mode, boundary, recalled, receipts + [feedback], remaining - 1, cap, prompts)
                    context_for(current, candidate, notes, mode, boundary, recalled, [], 3, cap, prompts)
                    expected["receipt"] = deepcopy(event)
                    journal.append((len(archive), event["id"], {"kind": "self_record", "event": deepcopy(event)}, action + f"/action/{index}"))
                    archive = candidate
                else:
                    args, matches = retrieve(decision, archive)
                    expected["arguments"], expected["matched_events"] = args, matches
                    combined = unique(recalled + matches)
                    feedback = {"tool": tool, "status": "accepted", "query": args["query"],
                                "returned_ids": [item["event"]["id"] for item in matches]}
                    context_for(current, archive, notes, mode, boundary, combined, receipts + [feedback], remaining - 1, cap, prompts)
                    expected["receipt"], recalled = deepcopy(feedback), combined
            except ValueError as exc:
                expected["error"] = str(exc)
                feedback = {"tool": tool if tool in offered else "unknown", "status": "rejected", "reason": str(exc)}
            receipts.append(feedback)
            expected["tool_feedback"] = deepcopy(feedback)
            if kind != "end" and remaining == 1:
                error = "Call budget exhausted without local text or explicit end"
        expected["archive_after"] = deepcopy(archive)
        check(item == expected, "independent_attempt_tool_replay", label)
        attempts.append(expected)
        if decision is None or decision["kind"] == "final" or kind == "end":
            break
    if kind == "missing" and error is None:
        error = "No valid local activity outcome"
    event = {**current, "kind": kind, "body": body}
    journal.append((len(archive), event["id"], {"kind": "activity", "event": event}, action + "/outcome"))
    archive = typed_archive(archive + [{"kind": "activity", "event": event}])
    row = {**metadata, "current": current, "notes": notes, "archive_before": before, "archive_after": archive,
           "boundary": boundary, "attempts": attempts, "calls": [call for attempt in attempts for call in attempt["calls"]],
           "event": event, "outcome_kind": kind, "body": body, "error": error, "budget_failed": blocked, "sent_to_user": False}
    actual = read(out / "result.json") if (out / "result.json").is_file() else None
    check(actual == row, "complete_slot_reconstruction", str(out))
    return {"row": row, "paths": paths, "inspections": inspections, "journal": journal,
            "request": (metadata["scope"], action, step, encoded(current), encoded(event)), "present": actual is not None}


def counts(rows):
    calls = [call for row in rows for call in row["calls"]]
    attempts = [attempt for row in rows for attempt in row["attempts"]]
    return {"positions": len(rows), "calls": len(calls),
            **{key: sum(row["outcome_kind"] == key for row in rows) for key in ("text", "end", "missing")},
            "record_attempts": sum(item["action"] == "remember_self" for item in attempts),
            "record_commits": sum(item["action"] == "remember_self" and item["receipt"] is not None for item in attempts),
            "recall_attempts": sum(item["action"] == "recall_events" for item in attempts),
            "accepted_recalls": sum(item["action"] == "recall_events" and item["receipt"] is not None for item in attempts),
            "rejected_tools": sum(item.get("tool_feedback", {}).get("status") == "rejected" for item in attempts),
            "budget_failures": sum(row["budget_failed"] for row in rows), "usage": usage_counts(calls)}


def slot_path(slot):
    return "/".join(slot[key] for key in ("case", "source_condition", "source_arm", "arm")) + f"/slot-{slot['step']:03d}"


def audit(root, *, source_dir=None, write_report=True, report_path=None):
    from experience_loops.companion_reentry_source import load_reentry_source

    root = Path(root).resolve()
    manifest, data = read(root / "manifest.json"), read(root / "source-data.json")
    source = Path(source_dir).resolve() if source_dir is not None else root.parent / data["source_run"]
    mechanism, cap = manifest.get("model") == "scripted", manifest["context_bytes"]
    checks, failures = Counter(), []

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    design = {"task_version": "companion_reentry_v1", "arms": list(ARMS), "days": list(DAYS),
              "planned_positions": 112, "max_model_calls": 336, "formation_positions": 16,
              "reentry_positions": 96, "max_calls_per_slot": 3, "submission_contract": "final_decision_v1"}
    check(all(manifest.get(key) == value for key, value in design.items()), "fixed_112_position_design", "Sixteen shared formations and three two-slot branches")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and type(cap) is int and cap > 0 and (mechanism or cap == 4096)
          and manifest.get("output_tokens_hint") == 700 and manifest.get("output_limit_enforced_by_plan_transport") is False
          and type(manifest.get("seed")) is int, "fixed_model_and_budgets", "UTF-8 cap, low effort and soft output hint")
    snapshot = root / "source_snapshot"
    artifacts = {path.relative_to(snapshot).as_posix(): sha(path) for path in snapshot.rglob("*") if path.is_file()}
    code = {Path(name).name: digest for name, digest in artifacts.items() if Path(name).suffix == ".py"}
    check(artifacts == manifest.get("artifact_sha256"), "frozen_artifact_inventory", "All snapshot bytes")
    check(code == manifest.get("source_sha256") and all(name in code for name in (
        "companion_reentry.py", "companion_reentry_memory.py", "companion_reentry_source.py", "companion_self_records.py", "luna_plan.py")),
        "frozen_source_inventory", "Source, event journal, boundaries and transport")
    for name, field in (("source-data.json", "source_data_sha256"), ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        check(sha(root / name) == manifest.get(field), "frozen_run_artifact", name)
    prompts = {key: frozen_constant(root, "companion_reentry.py", name) for key, name in (
        ("instructions", "INSTRUCTIONS"), ("remember", "REMEMBER_DESCRIPTION"), ("recall", "RECALL_DESCRIPTION"), ("end", "END_DESCRIPTION"))}
    contracts = frozen_contracts(root)
    check(all(manifest.get(field) == prompts[key] for field, key in (("instructions", "instructions"),
          ("remember_description", "remember"), ("recall_description", "recall"), ("end_description", "end"))),
          "frozen_actual_interfaces", "Only remembered text, recall and local ending")
    for name, expected in (("SELF_RECORD_TEXT_BYTES", 384), ("SELF_RECORD_EVENT_BYTES", 512)):
        check(frozen_constant(root, "companion_self_records.py", name) == expected, "fixed_record_bounds", name)
    fresh = load_reentry_source(source, mechanism_only=mechanism)
    check(data == fresh, "fresh_complete_source_import", "Exact sixteen namespace-bound histories, notes, maintenance and source hashes")
    source_hashes = fresh["source_files"]
    expected_keys = [cid + "/" + condition + "/" + arm for cid in CASES for condition in CONDITIONS for arm in SOURCE_ARMS]
    check([item["scope"] for item in fresh["cases"]] == expected_keys, "all_sixteen_actual_source_branches", "No selected-success subset")
    origins = {item["scope"]: item for item in fresh["cases"]}
    verifier_files = {path.relative_to(root).as_posix(): sha(path) for path in (root / "source-verifier").rglob("*") if path.is_file()}
    check(verifier_files == manifest.get("source_verifier_snapshots") == {"source-verifier/" + key: value for key, value in fresh["verification"]["verifier_files"].items()},
          "trusted_source_verifier_snapshots", "Verified with repository helpers, not archived executable code")
    old_receipts = set()
    for relative in source_hashes:
        if Path(relative).name.startswith("call-") and Path(relative).suffix == ".json":
            call = read(source / relative)
            receipt = (call.get("response") or call.get("error", {})).get("metadata", {}).get("provider_receipt_id")
            if receipt:
                old_receipts.add(receipt)
    base = [{"case": item["case"], "source_condition": item["source_condition"], "source_arm": item["source_arm"]} for item in fresh["cases"]]
    rng = random.Random(manifest["seed"])
    schedule = [{**item, "arm": "formation", "phase": "formation", "step": 0} for item in base]
    rng.shuffle(schedule)
    for step in range(2):
        phase = [{**item, "arm": arm, "phase": "reentry", "step": step} for item in base for arm in ARMS]
        rng.shuffle(phase)
        schedule.extend(phase)
    check(read(root / "run-order.json") == schedule, "exact_seeded_schedule", "All formation precedes all first and second reentry slots")
    branches, events, requests, archives = {}, [], [], {}

    def seed_branch(scope, archive, notes, provenance):
        branches[scope] = (scope, encoded(notes), encoded(archive), encoded(provenance))
        archives[scope] = deepcopy(archive)
        for position, item in enumerate(archive):
            events.append((scope, position, item["event"]["id"], encoded(item), f"import/{position}"))

    for key, origin in origins.items():
        initial = [{"kind": "dialogue", "event": event} for event in origin["history"]]
        initial += [{"kind": "activity", "event": event} for event in origin["activities"]]
        check(len(initial) == 20 and len(origin["history"]) == 18 and len(origin["activities"]) == 2,
              "actual_twenty_event_source", key)
        seed_branch(key + "/formation", typed_archive(initial), origin["state"],
                    {"source_run": fresh["source_run"], "source_scope": key, "source_data_sha256": sha(root / "source-data.json")})
    rows, forks, inspections, paths, preflights = [], {}, [], set(), None
    recorded = 0
    for slot in schedule:
        key = "/".join(slot[field] for field in ("case", "source_condition", "source_arm"))
        arm, step = slot["arm"], slot["step"]
        if arm != "formation" and preflights is None:
            check(read(root / "forks.json") == forks, "actual_formation_forks", "Keep no-record, end and missing outcomes with every committed self-report")
            preflights, classes, common = {}, {}, {}
            for source_key, fork in forks.items():
                for branch_arm in ARMS:
                    scope = source_key + "/" + branch_arm
                    seed_branch(scope, fork["archive"], fork["notes"], {"formation_result": fork["result_path"],
                        "formation_result_sha256": fork["result_sha256"], "source_scope": source_key})
                    current = current_event(f"reentry/{source_key.split('/')[0]}/later/0", DAYS[1])
                    context, exposure, error = None, None, None
                    try:
                        context, exposure = context_for(current, fork["archive"], fork["notes"], branch_arm, fork["boundary"], [], [], 3, cap, prompts)
                    except ValueError as exc:
                        error = str(exc)
                    digest = None if context is None else text_sha(encoded(context))
                    preflights[scope] = {"context": context, "exposure": exposure, "error": error, "context_sha256": digest}
                    if context is not None:
                        classes.setdefault(digest, []).append(scope)
                        normalized = deepcopy(context)
                        normalized.update(visible=[], self_record=None, omitted_events=len(fork["archive"]))
                        common.setdefault(source_key, set()).add(text_sha(encoded(normalized)))
            check(all(len(values) == 1 for values in common.values()), "matched_common_first_inputs", "Only declared treatment fields vary")
            expected = {"entries": preflights, "identical_input_classes": list(classes.values()),
                        "common_input_sha256": {key: next(iter(values)) for key, values in common.items()}}
            check(read(root / "initial-reentry-inputs.json") == expected, "all_48_frozen_preflights", "Exact inputs, omissions, equivalence classes and errors")
        scope = key + "/" + arm
        action = f"reentry/{slot['case']}/" + ("formation" if arm == "formation" else f"later/{step}")
        metadata = {**slot, "scope": scope, "action_id": action, "max_calls": 3}
        notes = deepcopy(origins[key]["state"])
        result = audit_slot(root / slot_path(slot), metadata, deepcopy(archives[scope]), notes,
            20 if arm == "formation" else forks[key]["boundary"], cap=cap, output_tokens=manifest["output_tokens_hint"],
            mechanism=mechanism, prompts=prompts, contracts=contracts, check=check)
        row = result["row"]
        rows.append(row)
        paths.update(result["paths"])
        inspections.extend(result["inspections"])
        recorded += result["present"]
        archives[scope] = deepcopy(row["archive_after"])
        for position, event_id, item, event_action in result["journal"]:
            events.append((scope, position, event_id, encoded(item), event_action))
        requests.append(result["request"])
        if arm == "formation":
            relative = slot_path(slot) + "/result.json"
            forks[key] = {"archive": row["archive_after"], "notes": row["notes"], "boundary": len(row["archive_after"]),
                          "result_path": relative, "result_sha256": sha(root / relative) if (root / relative).is_file() else None,
                          "current_self_record": latest(row["archive_after"])}
        elif step == 0 and row["calls"]:
            check(row["calls"][0]["context"] == preflights[scope]["context"], "actual_first_input_matches_preflight", scope)
    check(recorded == 112 and set(root.glob("**/result.json")) == paths, "all_positions_and_attempt_files", "No omitted, extra or synthesized opportunities")
    database = root / "stores/events.sqlite"
    check(set((root / "stores").glob("**/*.sqlite")) == {database}, "single_local_journal", "No hidden branch stores")
    tables = database_table(database, "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    check(tables == [("branches",), ("events",), ("requests",)], "exact_journal_tables", "Immutable branch events and received opportunities")
    for table, columns, expected in (("branches", "scope,notes,initial_archive,provenance", list(branches.values())),
            ("events", "scope,position,event_id,payload,action_id", events),
            ("requests", "scope,action_id,sequence,current,outcome", requests)):
        actual = database_table(database, f"SELECT {columns} FROM {table}")
        check(sorted(actual) == sorted(expected), "independent_sqlite_" + table, "Exact IDs, sequence, scope, content and provenance")
    calls = [call for row in rows for call in row["calls"]]
    raw_paths = sorted(root.glob("**/call-*.json"))
    raw_calls = [read(path) for path in raw_paths]
    check(Counter(map(encoded, calls)) == Counter(map(encoded, raw_calls)) and len(raw_calls) <= 336,
          "all_raw_calls_no_hidden_retries", "At most three actual calls per assigned opportunity")
    provider_ids = [identity for item in inspections for identity in item["provider_ids"]]
    issues = [issue for item in inspections for issue in item["issues"]]
    sizes = [number for item in inspections for number in item["sizes"]]
    times = [value for item in inspections for value in item["times"]]
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & old_receipts),
          "unique_new_provider_receipts", "No source or sibling completion reused")
    check(all(left[1] + left[2] <= right[1] + .01 for left, right in zip(times, times[1:])),
          "serial_actual_call_order", "All formation and earlier-slot calls precede later execution")
    check(all((source / relative).is_file() and sha(source / relative) == digest for relative, digest in source_hashes.items()),
          "source_unchanged_during_audit", "Entire freshly verified dependency chain")
    check(read(root / "progress.json") == {"finished_positions": recorded, "planned_positions": 112, "model_calls": len(calls)},
          "complete_progress_inventory", "All assigned outcomes remain in denominator")
    provenance = not mechanism and bool(raw_calls) and len(provider_ids) == len(raw_calls) and not issues
    source_provenance = not mechanism and fresh["verification"]["provider_provenance_complete"] and fresh["verification"]["source_provider_provenance_complete"]
    complete = recorded == 112 and len(raw_calls) >= 112 and not any(row["budget_failed"] for row in rows)
    level = "mechanism_only" if mechanism else "luna_pilot" if complete and provenance and not any(row["error"] for row in rows) else "incomplete_luna_pilot"
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    check(summary is not None, "completed_summary", "Incomplete run cannot be a complete pilot")
    count_groups = {"all": counts(rows), "formation": counts([row for row in rows if row["phase"] == "formation"]),
                    "by_arm": {arm: counts([row for row in rows if row["arm"] == arm]) for arm in ARMS},
                    "by_step": {str(step): counts([row for row in rows if row["phase"] == "reentry" and row["step"] == step]) for step in range(2)}}
    usage = usage_counts(calls)
    if summary is not None:
        groups = [(summary.get(name, {}), count_groups[name], name) for name in ("all", "formation")]
        groups += [(summary.get(name, {}).get(key, {}), value, name + "/" + key) for name in ("by_arm", "by_step") for key, value in count_groups[name].items()]
        for actual, expected, label in groups:
            check(all(actual.get(key) == value for key, value in expected.items() if key != "usage"), "recomputed_outcomes", label)
            check(all(actual.get("usage", {}).get(key) == value for key, value in expected["usage"].items()), "recomputed_usage", label)
        check(all(summary.get("usage", {}).get(key) == value for key, value in usage.items()), "recomputed_usage", "Every actual call")
        check(all(summary.get(key) == value for key, value in {"evidence_level": level, "planned_positions": 112,
            "finished_positions": recorded, "calls": len(calls), "verified_luna_responses": len(provider_ids), "source_unchanged": True,
            "formation_branches_with_record": sum(fork["current_self_record"] is not None for fork in forks.values())}.items()),
            "summary_evidence_and_denominators", "Uptake, no-record and failures reported separately")
        check(summary.get("context_audit") == {"max_bytes": max(sizes, default=0), "over_cap": sum(number > cap for number in sizes)},
              "summary_context_sizes", "Every actual byte including self-records and receipts")
        check(summary.get("errors") == [{key: row[key] for key in ("case", "source_condition", "source_arm", "arm", "step", "error")} for row in rows if row["error"]],
              "summary_failure_inventory", "No silent removal of missing outcomes")
    audited = paths | {database} | set(raw_paths) | {root / name for name in (
        "manifest.json", "source-data.json", "run-order.json", "protocol-snapshot.md", "forks.json", "initial-reentry-inputs.json", "progress.json", "summary.json")}
    audited.update(snapshot / name for name in artifacts)
    audited.update(root / name for name in verifier_files)
    dependencies = ("stance", "phase", "attribution", "transfer", "consolidation", "initiative", "reopening", "grounding", "carry", "revisit", "refresh", "initiation")
    report = {"audit_version": 1, "passed": not failures and (mechanism or (provenance and source_provenance)),
              "integrity_passed": not failures, "provider_provenance_complete": provenance,
              "source_provider_provenance_complete": source_provenance,
              "source_is_mechanism_stub": fresh["verification"]["source_is_mechanism_stub"],
              "full_position_schedule_completed": complete, "evidence_scope": level,
              "planned_positions": 112, "recorded_positions": recorded, "model_calls": len(raw_calls),
              "verified_model_calls": len(provider_ids), "max_context_bytes": max(sizes, default=0),
              "checks": dict(checks), "failures": failures, "unverified_provider_calls": issues,
              **count_groups, "usage": usage, "audited_databases": 1, "audited_branches": len(branches),
              "formation_branches_with_record": sum(fork["current_self_record"] is not None for fork in forks.values()),
              "frozen_first_inputs": len(preflights or {}), "source_dependency_sha256": source_hashes,
              "audited_run_file_sha256": {path.relative_to(root).as_posix(): sha(path) for path in sorted(audited) if path.is_file()},
              "audit_script_sha256": sha(Path(__file__)),
              "audit_dependency_sha256": {"audit_companion_" + name + ".py": sha(Path(__file__).with_name("audit_companion_" + name + ".py")) for name in dependencies},
              "trusted_importer_sha256": sha(Path(__file__).resolve().parents[1] / "src/experience_loops/companion_reentry_source.py"),
              "provider_evidence_form": "Saved adapter projections and receipt metadata; no independently authenticated server stream.",
              "interpretation_limits": ["Structural replay does not judge feelings, semantic truth or the quality of an activity.",
                  "The host schedules opportunities and explicitly removes raw context; this is not elapsed autonomous life.",
                  "Sixteen source branches share eight closures and four origins; repeated branches are not independent selves.",
                  "Only first-slot inputs are controlled; later inputs include each branch's actual decisions.",
                  "Checks do not authenticate wholesale replacement of every saved provider artifact by an adversary."]}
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
