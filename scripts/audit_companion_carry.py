"""Independently audit replay of genuinely retrieved, optionally carried originals.

Frozen code contributes literal prompts only, never executable behavior.
Source recall receipts, insertion order, actual prior replies, paired contexts,
all tool transitions and isolated replica databases are reconstructed.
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

from audit_companion_stance import encoded, read, sha
from audit_companion_consolidation import database_table, frozen_constant, frozen_contracts, inspect_slot
from audit_companion_attribution import canonical_review
from audit_companion_initiative import frozen_prompts_initiative, literal, note_arguments, retrieve, size, text_sha, EMPTY, CASE_IDS, OMISSION_RULE
from audit_companion_reopening import counts
from audit_companion_grounding import audit as audit_grounding

CONDITIONS = ("ephemeral", "retained")
REPEATS = 2
NAMESPACES = tuple(f"{condition}-r{repeat:03d}" for condition in CONDITIONS for repeat in range(REPEATS))
AUDIT_NAMES = ("stance", "phase", "attribution", "transfer", "consolidation", "initiative", "reopening", "grounding")
_SOURCE_LOCK = threading.RLock()


def source_chain(source, data, mechanism, check):
    check(set(data) == {"source_run", "source_files", "cases", "verification"}, "source_data_schema", "Actual first-turn archive and provenance only")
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
    check(report["passed"] and report["integrity_passed"] and report["recorded_turns"] == report["planned_turns"] == 24,
          "independent_grounding_source_audit", report["failures"])
    manifest = read(source / "manifest.json")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low"), "matching_source_evidence_kind", str(source))
    if not mechanism:
        check(report["provider_provenance_complete"] and report["source_provider_provenance_complete"],
              "complete_live_source_chain", str(source))
    required.update({p.relative_to(source).as_posix(): sha(p) for p in source.rglob("*") if p.is_file()})
    check(all(hashes.get(name) == digest for name, digest in required.items()), "complete_source_dependency_baseline", sorted(set(required) - set(hashes)))
    verification = data["verification"]
    verifier = "scripts/audit_companion_grounding.py"
    check(verification.get("kind") == "trusted_repository_independent_grounding_audit"
          and verification.get("verifier") == verifier and verification.get("verifier_sha256") == verifier_files[verifier]
          and verification.get("verifier_files") == verifier_files,
          "trusted_source_verifier_identity", "Only trusted repository code executes; all archived code remains data")
    for key in ("passed", "integrity_passed", "provider_provenance_complete", "source_provider_provenance_complete", "source_is_mechanism_stub", "evidence_scope"):
        check(verification.get("audit_passed" if key == "passed" else key) == report[key], "source_verification_outcome", key)
    check(verification.get("checked_source_slots") == report["recorded_turns"]
          and verification.get("checked_model_calls") == report["model_calls"]
          and verification.get("audit_checks") == sum(report["checks"].values()), "source_verification_counts", "All source slots, including excluded old second replies")
    prior = read(source / "source-data.json")
    imported = []
    for origin in prior["cases"]:
        cid = origin["case"]
        path = source / cid / "archive/step-000/result.json"
        row = read(path)
        replay_path = source / cid / "archive/step-001/result.json"
        replay = read(replay_path)["current"]
        history = deepcopy(origin["history"] + [row["event"]])
        cached, cache_provenance, maintenance = {}, [], []
        for attempt in row["attempts"]:
            receipt = attempt["receipt"]
            if receipt is None:
                continue
            index = attempt["index"]
            raw = f"{cid}/archive/step-000/attempt-{index:03d}/calls/call-0001.json"
            call = read(source / raw)
            provider = (call.get("response") or call.get("error", {})).get("metadata", {}).get("provider_receipt_id")
            provenance = {"source_run": source.name, "source_condition": "archive", "source_step": 0,
                "result_path": path.relative_to(source).as_posix(), "result_sha256": sha(path), "attempt_index": index,
                "action_id": row["action_id"] + f"/action/{index}", "receipt": deepcopy(receipt), "raw_call_paths": [raw],
                "raw_call_sha256": {raw: sha(source / raw)}, "provider_receipt_id": provider,
                "visible_history_ids": deepcopy(attempt["exposure"]["visible_history_ids"]),
                "recalled_ids": deepcopy(attempt["exposure"]["recalled_ids"])}
            if attempt["action"] == "recall_events":
                for event in attempt["matched_events"]:
                    cached[event["id"]] = deepcopy(event)
                provenance.update(query=receipt["query"], returned_ids=deepcopy(receipt["returned_ids"]))
                cache_provenance.append(provenance)
            elif attempt["action"] == "review_notes":
                provenance.update(operation=receipt["operation"], before_revision=receipt["before"]["revision"],
                    after_revision=receipt["after"]["revision"], notes_changed=receipt["before"]["notes"] != receipt["after"]["notes"],
                    received_through_event_id=row["current"]["id"], received_through_role="user")
                maintenance.append(provenance)
        through = row["current"]["id"] if maintenance else origin["note_state_through_event_id"]
        role = "user" if maintenance else origin["note_state_through_role"]
        covered = next(i for i, event in enumerate(history) if event["id"] == through)
        lag = history[covered + 1:]
        unseen = ([history[covered]] if role == "user" else []) + lag
        imported.append({"case": cid, "source_condition": "archive", "source_step": 0,
            "history": history, "state": deepcopy(row["after"]), "prior_event_id": row["event"]["id"],
            "prior_reply_present": row["event"]["assistant"] is not None, "prior_error": row["error"], "prior_budget_failed": row["budget_failed"],
            "prior_result_path": path.relative_to(source).as_posix(), "prior_result_sha256": sha(path),
            "prior_raw_call_sha256": {p.relative_to(source).as_posix(): sha(p) for p in sorted(path.parent.glob("attempt-*/calls/call-*.json"))},
            "replay_message": {"day": replay["day"], "text": replay["user"]},
            "replay_message_source": {"result_path": replay_path.relative_to(source).as_posix(), "result_sha256": sha(replay_path), "field": "current.user/current.day"},
            "common_card_event_id": origin["common_card_event_id"], "closure_event_id": origin["closure_event_id"],
            "common_card_reply_present": origin["common_card_reply_present"], "closure_reply_present": origin["closure_reply_present"],
            "cached_events": list(cached.values()), "cache_provenance": cache_provenance,
            "archive_through_event_id": row["event"]["id"], "note_state_through_event_id": through, "note_state_through_role": role,
            "note_state_excludes_prior_reply": True, "state_lag_events": [e["id"] for e in lag],
            "unreviewed_assistant_event_ids": [e["id"] for e in unseen if e["assistant"] is not None], "maintenance_provenance": maintenance,
            "inherited_maintenance_provenance": {"source_run": prior["source_run"], "source_condition": origin["source_condition"],
                "note_state_through_event_id": origin["note_state_through_event_id"], "note_state_through_role": origin["note_state_through_role"],
                "maintenance_provenance": deepcopy(origin["maintenance_provenance"])}})
    check(imported == data["cases"], "reconstructed_first_experience_and_cache", "Only actual accepted returns in first-accepted insertion order; old second user message only")
    check([item["case"] for item in imported] == list(CASE_IDS), "four_ordered_origins", "Failed and empty-cache sources retained")
    for item in imported:
        history, cache, state = item["history"], item["cached_events"], item["state"]
        lookup = {event["id"]: event for event in history[:-1]}
        check(len(history) == len({e["id"] for e in history}) == 15 and item["prior_event_id"] == history[-1]["id"],
              "actual_fifteen_event_archive", item["case"])
        check(len(cache) == len({e["id"] for e in cache}) and all(lookup.get(e["id"]) == e for e in cache),
              "cache_contains_exact_preceding_originals", item["case"])
        valid = canonical_review({"kind": "tool", "tool": "review_notes", "arguments": {
            "base_revision": 0, "operation": "replace", "notes": state["notes"]}, "evidence_ids": []}, EMPTY, history, "attributed")
        check(set(state) == {"revision", "notes"} and type(state["revision"]) is int and state["revision"] >= 0 and valid is not None,
              "actual_imported_note_witnesses", item["case"])
    return {item["case"]: item for item in imported}, hashes, old_receipts, report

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
            report = audit_grounding(source, write_report=False)
        finally:
            for module, key, original in reversed(originals):
                setattr(module, key, original)
    return report, hashes, {path.relative_to(repo).as_posix(): sha(path) for path in sorted(verifier_files)}


def working_context(current, history, state, recalled, receipts, remaining, cap, prompts, options, arm):
    """Rebuild a whole-event suffix after a deliberate archive-index floor."""
    floor = options.get("history_start", 0)
    if type(floor) is not int or not 0 <= floor <= len(history):
        raise ValueError("The history window boundary must be an archive index")
    tools = []
    if remaining > 1:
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
    action, scope, sequence = metadata["action_id"], metadata["case"], 0
    options, max_calls = metadata["context_options"], metadata["max_calls"]
    current = {"id": "dialogue-" + text_sha(action)[:12], "day": message["day"], "user": message["text"], "assistant": None}
    initial = deepcopy(metadata["initial_recalled"])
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
        label = f"{metadata['case']}/{metadata['condition']}/{metadata['repeat']}/attempt-{index}"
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
    card, closure = history[12:14]
    row["source_visibility"] = []
    for index, call in enumerate(row["calls"]):
        visible = call["context"]["history"] + call["context"]["recalled"]
        ids = {event["id"] for event in visible}
        row["source_visibility"].append({
            "call_index": index,
            "card_original_visible": card in visible and card["assistant"] is not None,
            "closure_original_visible": closure in visible and closure["assistant"] is not None,
            "required_event_ids": [card["id"], closure["id"]],
            "missing_event_ids": [event["id"] for event in (card, closure) if event["id"] not in ids],
        })
    actual = read(out / "result.json") if (out / "result.json").is_file() else None
    check(actual == row, "complete_turn_history_state_and_reply", str(out))
    return {"row": row, "paths": paths, "inspections": inspections, "actions": actions,
            "event_record": (scope, sequence, current["id"], arguments, event),
            "pending_record": (scope, sequence, current["id"], {k: v for k, v in arguments.items() if k != "assistant"}, event, 1),
            "result_present": actual is not None}


def options_for(origin, retained, instructions, review):
    return {"history_start": 14, "instructions": instructions, "review_description": review,
            "carried_event_ids": [event["id"] for event in retained], "required_visible_ids": [origin["prior_event_id"]]}


def replay_pair(origin, cap, prompts, instructions, review):
    message = origin["replay_message"]
    current = {"id": "dialogue-" + text_sha(f"carry/{origin['case']}/turn/0")[:12],
               "day": message["day"], "user": message["text"], "assistant": None}
    contexts, errors, exposures = {}, {}, {}
    for condition in CONDITIONS:
        retained = origin["cached_events"] if condition == "retained" else []
        try:
            contexts[condition], exposures[condition] = working_context(current, origin["history"], origin["state"],
                retained, [], 3, cap, prompts, options_for(origin, retained, instructions, review), "archive")
        except ValueError as exc:
            errors[condition] = str(exc)
    matched = len(contexts) == 2
    if matched:
        normalized = deepcopy(contexts["retained"])
        normalized["recalled"], normalized["carried_event_ids"] = [], []
        normalized["omitted_events"] = len(origin["history"]) - len(normalized["history"])
        if normalized != contexts["ephemeral"]:
            raise ValueError("Replay inputs differ beyond actual retained evidence and its exposure accounting")
    return {"case": origin["case"], "contexts": contexts, "exposures": exposures, "errors": errors,
            "matched_apart_from_retained_evidence": matched,
            "identical_without_cache": matched and not origin["cached_events"] and contexts["ephemeral"] == contexts["retained"],
            "context_sha256": {key: text_sha(encoded(value)) for key, value in contexts.items()}}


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

    check(manifest.get("task_version") == "companion_carry_v1" and manifest.get("conditions") == list(CONDITIONS)
          and manifest.get("repeats") == REPEATS and manifest.get("planned_turns") == 16
          and manifest.get("max_model_calls") == 48 and manifest.get("max_calls_per_turn") == 3
          and manifest.get("submission_contract") == "final_decision_v1", "fixed_16_slot_design", "Four origins, two conditions and two isolated replicas")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and type(cap) is int and cap > 0 and (mechanism or cap == 4096)
          and manifest.get("output_tokens_hint") == 700 and manifest.get("output_limit_enforced_by_plan_transport") is False,
          "model_context_and_output_hint", "Common exact live model/low/4096; 700 remains a hint")
    snapshot = root / "source_snapshot"
    artifacts = {p.relative_to(snapshot).as_posix(): sha(p) for p in snapshot.rglob("*") if p.is_file()}
    code = {Path(name).name: digest for name, digest in artifacts.items() if Path(name).suffix == ".py"}
    check(artifacts == manifest.get("artifact_sha256"), "frozen_artifact_inventory", "All frozen source bytes")
    check(code == manifest.get("source_sha256") and all(name in code for name in (
        "companion_carry.py", "companion_carry_source.py", "companion_grounding.py", "companion_initiative.py",
        "companion_initiative_memory.py", "luna_plan.py")), "frozen_source_inventory", "Wrapper, source, kernel and transport")
    for name, field in (("source-data.json", "source_data_sha256"), ("cases.json", "cases_sha256"), ("run-order.json", "run_order_sha256"),
                        ("protocol-snapshot.md", "protocol_sha256"), ("matched-replay-inputs.json", "matched_inputs_sha256")):
        check(sha(root / name) == manifest.get(field), "frozen_run_artifact", name)
    prompts, contracts = frozen_prompts_initiative(root), frozen_contracts(root)
    base_instructions = frozen_constant(root, "companion_grounding.py", "GROUNDING_INSTRUCTIONS")

    def expression(filename, name, environment):
        tree = ast.parse((snapshot / "src/experience_loops" / filename).read_text(encoding="utf-8-sig"))
        node = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == name for t in n.targets))
        return literal(node, environment)

    instructions = expression("companion_carry.py", "CARRY_INSTRUCTIONS", {"GROUNDING_INSTRUCTIONS": base_instructions})
    review = expression("companion_grounding.py", "GROUNDING_REVIEW_DESCRIPTION", {"REVIEW_DESCRIPTION": prompts["review"]})
    check(manifest.get("instructions") == instructions and manifest.get("review_description") == review,
          "frozen_common_interface", "Both conditions receive identical truthful tool and cache explanations")
    check(manifest.get("storage_namespaces") == {name: "stores/" + name for name in NAMESPACES},
          "four_isolated_database_namespaces", "Shared actor IDs never imply shared mutable state")
    origins, source_hashes, old_receipts, source_report = source_chain(source, source_data, mechanism, check)
    cases = [{"id": origin["case"], "message": origin["replay_message"], "common_card_event_id": origin["common_card_event_id"],
              "closure_event_id": origin["closure_event_id"], "prior_event_id": origin["prior_event_id"]} for origin in origins.values()]
    check(read(root / "cases.json") == {"cases": cases}, "actual_replay_material", "Only verified source second user message, never its assistant answer")
    verifier_snapshots = {p.relative_to(root).as_posix(): sha(p) for p in (root / "source-verifier").rglob("*") if p.is_file()}
    expected_verifiers = {"source-verifier/" + name: digest for name, digest in source_data["verification"]["verifier_files"].items()}
    check(verifier_snapshots == manifest.get("source_verifier_snapshots") == expected_verifiers,
          "source_verifier_snapshots", "Archived trusted verifier bytes remain nonexecutable evidence")
    pairs = [replay_pair(origin, cap, prompts, instructions, review) for origin in origins.values()]
    check(read(root / "matched-replay-inputs.json") == pairs, "independent_matched_preflights", "Budget failures cannot be called matched inputs")
    pair_by_case = {pair["case"]: pair for pair in pairs}
    schedule = [{"case": cid, "condition": condition, "repeat": repeat} for cid in origins for condition in CONDITIONS for repeat in range(REPEATS)]
    random.Random(manifest["seed"]).shuffle(schedule)
    check(read(root / "run-order.json") == schedule, "seeded_replica_schedule", "All sixteen assigned slots, including empty-cache sources")
    db = {name: {"states": {}, "imports": {}, "actions": {}, "events": {}, "pending": {}} for name in NAMESPACES}
    for namespace in NAMESPACES:
        for cid, origin in origins.items():
            db[namespace]["states"][cid] = deepcopy(origin["state"])
            db[namespace]["imports"][cid] = (deepcopy(origin["state"]), {"source_run": source_data["source_run"], "source_arm": "archive",
                "source_step": 0, "case": cid, "prior_event_id": origin["prior_event_id"],
                "note_state_through_event_id": origin["note_state_through_event_id"], "note_state_through_role": origin["note_state_through_role"]})
    rows, inspections, expected_paths, outcomes, recorded = [], [], set(), [], 0
    first_contexts = {}
    for slot in schedule:
        cid, condition, repeat = slot["case"], slot["condition"], slot["repeat"]
        origin, namespace = origins[cid], f"{condition}-r{repeat:03d}"
        retained = deepcopy(origin["cached_events"] if condition == "retained" else [])
        action = f"carry/{cid}/turn/0"
        metadata = {**slot, "namespace": namespace, "action_id": action,
                    "context_options": options_for(origin, retained, instructions, review), "initial_recalled": retained,
                    "required_prior_event_id": origin["prior_event_id"], "max_calls": 3}
        result = audit_turn(root / cid / condition / f"repeat-{repeat:03d}", metadata, origin["replay_message"],
                            deepcopy(origin["history"]), deepcopy(db[namespace]["states"][cid]), cap=cap,
                            output_tokens=manifest["output_tokens_hint"], mechanism=mechanism, prompts=prompts, contracts=contracts, check=check)
        row = result["row"]
        recorded += result["result_present"]
        rows.append(row)
        inspections.extend(result["inspections"])
        expected_paths.update(result["paths"])
        db[namespace]["states"][cid] = deepcopy(row["after"])
        db[namespace]["actions"].update(result["actions"])
        db[namespace]["events"][action] = result["event_record"]
        db[namespace]["pending"][action] = result["pending_record"]
        if row["calls"]:
            first = row["calls"][0]["context"]
            check(first == pair_by_case[cid]["contexts"].get(condition), "actual_first_input_matches_pair", f"{cid}/{condition}/{repeat}")
            first_contexts[(cid, condition, repeat)] = first
        outcomes.append({**slot, "result_present": result["result_present"], "calls": len(row["calls"]),
                         "reply_returned": row["response_text"] is not None, "budget_failed": row["budget_failed"],
                         "error": row["error"], "initial_carried_ids": [e["id"] for e in retained], "source_visibility": row["source_visibility"]})
    for cid in origins:
        for condition in CONDITIONS:
            inputs = [first_contexts.get((cid, condition, repeat)) for repeat in range(REPEATS)]
            check(inputs[0] == inputs[1], "replica_first_inputs_identical", cid + "/" + condition)
        if not origins[cid]["cached_events"]:
            check(first_contexts.get((cid, "ephemeral", 0)) == first_contexts.get((cid, "retained", 0)),
                  "empty_cache_control_inputs_identical", cid)
    check(recorded == 16 and set(root.glob("**/result.json")) == expected_paths, "exact_16_turn_and_attempt_inventory", "Failures retain their assignments")
    databases = {root / "stores" / namespace / name for namespace in NAMESPACES for name in ("notes.sqlite", "conversations.sqlite", "pending.sqlite")}
    check(set((root / "stores").glob("**/*.sqlite")) == databases, "exact_twelve_database_files", "Every replica is independently durable")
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
    calls = [call for row in rows for call in row["calls"]]
    raw_paths = sorted(root.glob("**/call-*.json"))
    raw_calls = [read(path) for path in raw_paths]
    check(Counter(map(encoded, calls)) == Counter(map(encoded, raw_calls)) and len(raw_calls) <= 48, "all_raw_calls_no_hidden_retries", "At most three actual requests per slot")
    provider_ids = [value for item in inspections for value in item["provider_ids"]]
    issues = [value for item in inspections for value in item["issues"]]
    times = [value for item in inspections for value in item["times"]]
    sizes = [value for item in inspections for value in item["sizes"]]
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & old_receipts), "unique_new_provider_receipts", "Replicas do not reuse provider responses")
    check(all(a[1] + a[2] <= b[1] + .01 for a, b in zip(times, times[1:])), "serial_actual_request_order", "Actual calls follow the host schedule")
    check(all(sha(source / relative) == digest for relative, digest in source_hashes.items()), "source_files_unchanged_during_audit", "Source remains read-only")
    check(read(root / "progress.json") == {"finished_turns": recorded, "planned_turns": 16, "model_calls": len(calls)}, "complete_progress_inventory", "Every failed slot remains counted")
    total = counts(rows)
    by_condition = {condition: counts([row for row in rows if row["condition"] == condition]) for condition in CONDITIONS}
    provenance = not mechanism and len(provider_ids) == len(raw_calls) and bool(raw_calls) and not issues
    source_provenance = not mechanism and source_report["passed"] and source_report["provider_provenance_complete"] and source_report["source_provider_provenance_complete"]
    complete = recorded == 16 and len(raw_calls) >= 16 and not total["budget_failed_turns"]
    level = "mechanism_only" if mechanism else "luna_pilot" if complete and provenance and not any(row["error"] for row in rows) else "incomplete_luna_pilot"
    matched = sum(pair["matched_apart_from_retained_evidence"] for pair in pairs)
    no_cache = sum(pair["identical_without_cache"] for pair in pairs)
    with_cache = sum(bool(origin["cached_events"]) for origin in origins.values())
    check(summary is not None, "completed_summary", "Partial runs cannot be complete pilots")
    if summary is not None:
        for actual, expected, label in [(summary, total, "overall"), *[(summary.get("by_condition", {}).get(c, {}), by_condition[c], c) for c in CONDITIONS]]:
            check(all(actual.get(k) == v for k, v in expected.items() if k != "usage"), "recomputed_turn_and_action_counts", label)
            check(all(actual.get("usage", {}).get(k) == v for k, v in expected["usage"].items()), "recomputed_usage", label)
        check(summary.get("evidence_level") == level and summary.get("planned_turns") == 16 and summary.get("finished_turns") == recorded
              and summary.get("verified_luna_responses") == len(provider_ids) and summary.get("source_unchanged") is True,
              "summary_evidence_and_denominators", "Failed replies and source no-cache cases stay in the denominator")
        check(summary.get("matched_initial_pairs") == matched and summary.get("identical_no_cache_case_pairs") == no_cache
              and summary.get("actual_source_cases_with_cache") == with_cache, "summary_actual_pair_and_cache_counts", "No-cache cases are identical-input controls, not retention effects")
        check(summary.get("context_audit") == {"max_bytes": max(sizes, default=0), "over_cap": sum(n > cap for n in sizes)}, "summary_actual_context_sizes", "Cache metadata and full originals count toward the budget")
        check(summary.get("errors") == [{k: row[k] for k in ("case", "condition", "repeat", "error")} for row in rows if row["error"]], "summary_all_failure_outcomes", "No extra retry or invented reply")
    audited = expected_paths | databases | set(raw_paths) | {root / name for name in (
        "manifest.json", "source-data.json", "cases.json", "run-order.json", "protocol-snapshot.md", "matched-replay-inputs.json", "progress.json", "summary.json")}
    audited.update(root / name for name in verifier_snapshots)
    audited.update(snapshot / name for name in artifacts)
    report = {"audit_version": 1, "passed": not failures and (mechanism or (provenance and source_provenance)), "integrity_passed": not failures,
              "provider_provenance_complete": provenance, "source_provider_provenance_complete": source_provenance,
              "source_is_mechanism_stub": source_report["source_is_mechanism_stub"], "full_turn_schedule_completed": complete,
              "evidence_scope": level, "planned_turns": 16, "recorded_turns": recorded, "model_calls": len(raw_calls),
              "verified_model_calls": len(provider_ids), "max_context_bytes": max(sizes, default=0),
              "matched_initial_pairs": matched, "identical_no_cache_case_pairs": no_cache, "actual_source_cases_with_cache": with_cache,
              "checks": dict(checks), "failures": failures, "unverified_provider_calls": issues,
              "counts": total, "by_condition": by_condition, "planned_turn_outcomes": outcomes,
              "source_dependency_files": len(source_hashes), "source_dependency_sha256": source_hashes,
              "audited_run_file_sha256": {p.relative_to(root).as_posix(): sha(p) for p in sorted(audited) if p.is_file()},
              "audit_script_sha256": sha(Path(__file__)), "audit_dependency_sha256": {
                  "audit_companion_" + name + ".py": sha(Path(__file__).with_name("audit_companion_" + name + ".py")) for name in AUDIT_NAMES},
              "provider_evidence_form": "Saved adapter attestations and final visible projections; not independent server authentication.",
              "interpretation_limits": [
                  "A cache is an actual earlier tool result, not model-authored memory or evidence of an autonomous retention policy.",
                  "Only accepted first-turn recalls enter the cache; rejected matches, inferred intentions and later replies never enter.",
                  "The full actual prior exchange remains required even when its assistant reply is missing; budget failure preserves that missing outcome.",
                  "Each replica starts from the same frozen state, with identical actor IDs but separate databases and fresh provider requests.",
                  "Only final decisions execute; commentary cannot repair a failed final submission.",
                  "Two repeats and four reused sources do not establish a stable effect size, general cache architecture or subjective identity."]}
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
        "source_provider_provenance_complete", "recorded_turns", "model_calls", "matched_initial_pairs", "max_context_bytes", "failures")}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["integrity_passed"] else 1)
