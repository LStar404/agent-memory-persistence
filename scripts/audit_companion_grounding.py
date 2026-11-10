"""Read-only independent reconstruction of the shared-card grounding study.

Archived Python is read as literal data, never executed. Context selection,
retrieval, quotation boundaries, transactions, source exposure and every failed
slot are reconstructed. Provider metadata are retained adapter attestations,
not independently authenticated server streams.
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

from audit_companion_stance import encoded, read, sha, literal_field
from audit_companion_consolidation import database_table, frozen_constant, frozen_contracts, inspect_slot
from audit_companion_attribution import canonical_review
from audit_companion_initiative import (
    frozen_prompts_initiative, literal, note_arguments, retrieve,
    size, text_sha, EMPTY, CASE_IDS, OMISSION_RULE,
)
from audit_companion_reopening import audit as audit_reopening, counts

ARMS = ("notes", "archive", "visible")
AUDIT_NAMES = ("stance", "phase", "attribution", "transfer", "consolidation", "initiative", "reopening")
_SOURCE_LOCK = threading.RLock()


def frozen_cases(root):
    """Read fixed constructors and host-only review material without executing it."""
    name = "companion_grounding_cases.py"
    tree = ast.parse((root / "source_snapshot/src/experience_loops" / name).read_text(encoding="utf-8-sig"))
    helper = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_case")
    constructors = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == "_CASES" for t in n.targets))
    if not isinstance(constructors, ast.List):
        raise ValueError("Unsupported grounding material declaration")
    common = {key: frozen_constant(root, name, key) for key in ("SOURCE_RUN", "_CONTINUATION", "_REVIEW_AXES")}
    cases = []
    for node in constructors.elts:
        if (not isinstance(node, ast.Call) or not isinstance(node.func, ast.Name) or node.func.id != "_case"
                or len(node.args) != 5 or node.keywords):
            raise ValueError("Unsupported grounding material constructor")
        cid, title, line, card_id, close_id = [ast.literal_eval(arg) for arg in node.args]
        cases.append({"id": cid, "continuation": deepcopy(common["_CONTINUATION"]), "review_scope": {
            "source_run": common["SOURCE_RUN"],
            "card_source": {"namespace": "common", "case": cid, "event_id": card_id,
                            "result_path": f"{cid}/common/create/result.json", "actual_title": title, "actual_short_line": line},
            "closure_source": {"namespace": "clarified", "case": cid, "event_id": close_id,
                               "result_path": f"{cid}/clarified/close/result.json"},
            "review_axes": deepcopy(common["_REVIEW_AXES"]),
            "interpretation_limits": literal_field(helper, "interpretation_limits")}})
    return cases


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
            report = audit_reopening(source, write_report=False)
        finally:
            for module, key, original in reversed(originals):
                setattr(module, key, original)
    return report, hashes, {path.relative_to(repo).as_posix(): sha(path) for path in sorted(verifier_files)}


def source_chain(source, data, mechanism, check):
    check(set(data) == {"source_run", "source_files", "cases", "verification"}, "source_data_schema", "Selected actual events and explicit verification")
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
    verification = data.get("verification", {})
    stub = mechanism and not (source / "manifest.json").exists()
    report = None
    if stub:
        check(bool(hashes) and data["source_run"].startswith("scripted")
              and verification == {"kind": "mechanism_only_source_stub"}, "explicit_mechanism_source_stub", str(source))
        imported = deepcopy(data["cases"])
    else:
        check(source.name == data["source_run"], "declared_source_run", str(source))
        report, required, verifier_files = source_audit(source)
        check(report["passed"] and report["integrity_passed"] and report["recorded_turns"] == 36,
              "independent_reopening_source_audit", report["failures"])
        source_manifest = read(source / "manifest.json")
        check(source_manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
              and source_manifest.get("reasoning_effort") == (None if mechanism else "low"), "matching_source_evidence_kind", str(source))
        if not mechanism:
            check(report["provider_provenance_complete"] and report["source_provider_provenance_complete"],
                  "complete_live_source_provider_chain", str(source))
        check(all(hashes.get(path) == digest for path, digest in required.items()),
              "complete_source_read_dependency_baseline", sorted(set(required) - set(hashes)))
        expected_verifier = "scripts/audit_companion_reopening.py"
        check(verification.get("kind") == "trusted_repository_independent_reopening_audit"
              and verification.get("verifier") == expected_verifier
              and verification.get("verifier_sha256") == verifier_files[expected_verifier]
              and verification.get("verifier_files") == verifier_files,
              "trusted_source_verifier_identity", "Local trusted verifier code and dependencies, never archived code")
        for key in ("passed", "integrity_passed", "provider_provenance_complete", "source_provider_provenance_complete",
                    "source_is_mechanism_stub", "evidence_scope"):
            target = "audit_passed" if key == "passed" else key
            check(verification.get(target) == report[key], "source_verification_outcome", target)
        check(verification.get("checked_source_slots") == report["recorded_turns"]
              and verification.get("checked_model_calls") == report["model_calls"]
              and verification.get("audit_checks") == sum(report["checks"].values()), "source_verification_counts", "Actual audited source calls and slots")
        prior = read(source / "source-data.json")
        imported = []
        for origin in prior["cases"]:
            cid = origin["case"]
            card = read(source / cid / "common/create/result.json")
            close_path = source / cid / "clarified/close/result.json"
            close = read(close_path)
            history = deepcopy(origin["history"] + [card["event"], close["event"]])
            maintenance = []
            for attempt in close["attempts"]:
                receipt = attempt["receipt"]
                if attempt["action"] != "review_notes" or receipt is None:
                    continue
                index = attempt["index"]
                raw = f"{cid}/clarified/close/attempt-{index:03d}/calls/call-0001.json"
                maintenance.append({"result_path": close_path.relative_to(source).as_posix(), "attempt_index": index,
                    "action_id": receipt["action_id"], "operation": receipt["operation"],
                    "before_revision": receipt["before"]["revision"], "after_revision": receipt["after"]["revision"],
                    "notes_changed": receipt["before"]["notes"] != receipt["after"]["notes"], "receipt": deepcopy(receipt),
                    "raw_call_paths": [raw], "raw_call_sha256": {raw: sha(source / raw)},
                    "visible_history_ids": deepcopy(attempt["exposure"]["visible_history_ids"]),
                    "recalled_ids": deepcopy(attempt["exposure"]["recalled_ids"]),
                    "received_through_event_id": close["current"]["id"], "received_through_role": "user"})
            through = close["current"]["id"] if maintenance else origin["note_state_through_event_id"]
            role = "user" if maintenance else "assistant"
            covered = next(i for i, event in enumerate(history) if event["id"] == through)
            lag = history[covered + 1:]
            unseen = ([history[covered]] if role == "user" else []) + lag
            imported.append({"case": cid, "source_condition": "clarified", "history": history, "state": deepcopy(close["after"]),
                "common_card_event_id": card["event"]["id"], "closure_event_id": close["event"]["id"],
                "common_card_reply_present": card["event"]["assistant"] is not None,
                "closure_reply_present": close["event"]["assistant"] is not None,
                "archive_through_event_id": close["event"]["id"], "note_state_through_event_id": through,
                "note_state_through_role": role, "note_state_excludes_closure_reply": True,
                "state_lag_events": [event["id"] for event in lag],
                "unreviewed_assistant_event_ids": [event["id"] for event in unseen if event["assistant"] is not None],
                "maintenance_provenance": maintenance})
        check(imported == data["cases"], "reconstructed_fourteen_event_sources", "Only actual common card and clarified closure, excluding prior reopening replies")
    check([item["case"] for item in imported] == list(CASE_IDS), "four_ordered_origins", "No source outcome exclusion")
    for item in imported:
        history, state = item["history"], item["state"]
        check(len(history) == 14 and len({e["id"] for e in history}) == 14
              and all(set(e) == {"id", "day", "user", "assistant"} and isinstance(e["id"], str)
                      and type(e["day"]) is int and e["day"] >= 0 and isinstance(e["user"], str)
                      and (e["assistant"] is None or isinstance(e["assistant"], str)) for e in history),
              "actual_fourteen_event_archive", item["case"])
        ids = [e["id"] for e in history]
        through, role = item.get("note_state_through_event_id"), item.get("note_state_through_role")
        covered = ids.index(through) if through in ids else None
        lag = history[covered + 1:] if covered is not None else []
        unseen = ([history[covered]] if role == "user" and covered is not None else []) + lag
        check(item.get("source_condition") == "clarified" and item.get("common_card_event_id") == ids[-2]
              and item.get("closure_event_id") == item.get("archive_through_event_id") == ids[-1]
              and item.get("common_card_reply_present") == (history[-2]["assistant"] is not None)
              and item.get("closure_reply_present") == (history[-1]["assistant"] is not None), "actual_source_card_and_closure_identity", item["case"])
        check(covered is not None and role in ("user", "assistant") and item.get("note_state_excludes_closure_reply") is True
              and item.get("state_lag_events") == [e["id"] for e in lag]
              and item.get("unreviewed_assistant_event_ids") == [e["id"] for e in unseen if e["assistant"] is not None]
              and (role != "user" or through == ids[-1]), "truthful_maintenance_coverage", item["case"])
        valid = canonical_review({"kind": "tool", "tool": "review_notes", "arguments": {
            "base_revision": 0, "operation": "replace", "notes": state["notes"]}, "evidence_ids": []}, EMPTY, history, "attributed")
        check(set(state) == {"revision", "notes"} and type(state["revision"]) is int and state["revision"] >= 0 and valid is not None,
              "source_notes_have_actual_role_witnesses", item["case"])
    return {item["case"]: item for item in imported}, hashes, old_receipts, stub, report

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
    recalled_ids = {event["id"] for event in recalled}
    recent = [event for event in history[floor:] if event["id"] not in recalled_ids]
    context = {"instructions": options.get("instructions", prompts["instructions"]), "tools": tools,
               "calls_left": remaining, "history": [], "recalled": deepcopy(recalled), "tool_receipts": deepcopy(receipts),
               "notes": deepcopy(state), "current": {"event_id": current["id"], "day": current["day"], "text": current["user"]},
               "omitted_events": len(history) - len(recalled)}
    if size(context) > cap:
        raise ValueError("Mandatory current message, notes, receipts and recall exceed the byte cap")
    full = {**context, "history": recent, "omitted_events": len(history) - len(recalled) - len(recent)}
    for start in range(len(recent) + 1):
        candidate = {**context, "history": recent[start:], "omitted_events": len(history) - len(recalled) - len(recent[start:])}
        if size(candidate) <= cap:
            context = deepcopy(candidate)
            break
    visible = recalled_ids | {event["id"] for event in context["history"]}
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
    state, recalled, feedbacks = deepcopy(before), [], []
    attempts, inspections, paths, actions = [], [], {out / "result.json"}, {}
    answer, error, budget_failed = None, None, False
    for index in range(max_calls):
        remaining = max_calls - index
        try:
            context, exposure = working_context(current, history, state, recalled, feedbacks, remaining, cap, prompts, options, metadata["kernel_arm"])
        except ValueError as exc:
            error, budget_failed = str(exc), True
            break
        directory = out / f"attempt-{index:03d}"
        paths.add(directory / "result.json")
        item = read(directory / "result.json") if (directory / "result.json").is_file() else None
        label = f"{metadata['case']}/{metadata['arm']}/{metadata['step']}/attempt-{index}"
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
                    working_context(current, history, candidate, recalled, feedbacks + [feedback], remaining - 1, cap, prompts, options, metadata["kernel_arm"])
                    working_context(current, history, candidate, [], [], 3, cap, prompts, options, metadata["kernel_arm"])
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
                    working_context(current, history, state, candidate_recalled, feedbacks + [feedback], remaining - 1, cap, prompts, options, metadata["kernel_arm"])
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
    row["source_card_reply_present"] = card["assistant"] is not None
    row["source_closure_reply_present"] = closure["assistant"] is not None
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

    check(manifest.get("task_version") == "companion_grounding_v1" and manifest.get("planned_turns") == 24
          and manifest.get("max_model_calls") == 72 and manifest.get("max_calls_per_turn") == 3
          and manifest.get("arms") == list(ARMS) and manifest.get("submission_contract") == "final_decision_v1",
          "fixed_24_slot_design", "Four origins, three cumulative branches and two turns, at most three calls each")
    check(manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and type(cap) is int and cap > 0 and (mechanism or cap == 4096)
          and manifest.get("output_tokens_hint") == 700 and manifest.get("output_limit_enforced_by_plan_transport") is False,
          "model_context_and_output_hint", "Exact live model/low/4096; 700 remains an output hint")
    snapshot = root / "source_snapshot"
    artifacts = {p.relative_to(snapshot).as_posix(): sha(p) for p in snapshot.rglob("*") if p.is_file()}
    code = {Path(name).name: digest for name, digest in artifacts.items() if Path(name).suffix == ".py"}
    check(artifacts == manifest.get("artifact_sha256"), "frozen_artifact_inventory", "Every frozen source byte")
    check(code == manifest.get("source_sha256") and all(name in code for name in (
        "companion_grounding.py", "companion_grounding_source.py", "companion_grounding_cases.py",
        "companion_initiative.py", "companion_initiative_memory.py", "luna_plan.py")),
        "frozen_source_inventory", "Wrapper, sources, materials, kernel, quotation boundary and transport")
    for name, field in (("source-data.json", "source_data_sha256"), ("cases.json", "cases_sha256"),
                        ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        check(sha(root / name) == manifest.get(field), "frozen_run_artifact", name)
    cases = frozen_cases(root)
    check(read(root / "cases.json") == {"cases": cases} and [c["id"] for c in cases] == list(CASE_IDS),
          "frozen_shared_materials", "Fixed natural current messages; all review scopes remain host-only")
    prompts, contracts = frozen_prompts_initiative(root), frozen_contracts(root)
    instructions = frozen_constant(root, "companion_grounding.py", "GROUNDING_INSTRUCTIONS")
    tree = ast.parse((snapshot / "src/experience_loops/companion_grounding.py").read_text(encoding="utf-8-sig"))
    node = next(n.value for n in tree.body if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "GROUNDING_REVIEW_DESCRIPTION" for t in n.targets))
    review = literal(node, {"REVIEW_DESCRIPTION": prompts["review"]})
    policy = {arm: {"kernel_arm": "archive" if arm == "archive" else "notes",
                    "initial_history_start": 12 if arm == "visible" else 14} for arm in ARMS}
    check(manifest.get("instructions") == instructions and manifest.get("review_description") == review,
          "frozen_common_interface", "Truthful common instructions and persistence explanation")
    check(manifest.get("arm_policy") == policy and manifest.get("storage_namespaces") == {a: "stores/" + a for a in ARMS},
          "three_isolated_capability_namespaces", "Notes and visible cannot recall; archive can; each owns its state and actual replies")
    origins, source_hashes, old_receipts, stub, source_report = source_chain(source, source_data, mechanism, check)
    verifier_snapshots = {p.relative_to(root).as_posix(): sha(p) for p in (root / "source-verifier").rglob("*") if p.is_file()}
    expected_verifiers = {"source-verifier/" + name: digest for name, digest in
                          source_data.get("verification", {}).get("verifier_files", {}).items()}
    check(verifier_snapshots == manifest.get("source_verifier_snapshots") == expected_verifiers,
          "source_verifier_snapshots", "Trusted importer verifier code archived as data, never executed")
    if not mechanism:
        for case in cases:
            origin, scope = origins[case["id"]], case["review_scope"]
            card, close = origin["history"][-2:]
            actual_text = card["assistant"] or ""
            check(scope["source_run"] == source_data["source_run"]
                  and scope["card_source"]["event_id"] == card["id"]
                  and scope["closure_source"]["event_id"] == close["id"]
                  and (card["assistant"] is None or (scope["card_source"]["actual_title"] in actual_text
                  and scope["card_source"]["actual_short_line"] in actual_text)),
                  "actual_host_card_anchor", case["id"])
    schedule, rng = [], random.Random(manifest["seed"])
    for step in range(2):
        phase = [{"case": c["id"], "arm": arm, "step": step} for c in cases for arm in ARMS]
        rng.shuffle(phase)
        schedule.extend(phase)
    check(read(root / "run-order.json") == schedule, "seeded_two_phase_schedule", "All twelve first turns precede their own continuations")
    db = {arm: {"states": {}, "imports": {}, "actions": {}, "events": {}, "pending": {}} for arm in ARMS}
    branches = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for case in cases:
            cid, origin = case["id"], origins[case["id"]]
            db[arm]["states"][cid] = deepcopy(origin["state"])
            db[arm]["imports"][cid] = (deepcopy(origin["state"]), {
                "source_run": source_data["source_run"], "source_condition": "clarified", "case": cid,
                "common_card_event_id": origin["common_card_event_id"], "closure_event_id": origin["closure_event_id"],
                "note_state_through_event_id": origin["note_state_through_event_id"]})
    by_id = {case["id"]: case for case in cases}
    rows, inspections, expected_paths, outcomes, recorded = [], [], set(), [], 0
    for slot in schedule:
        cid, arm, step = slot["case"], slot["arm"], slot["step"]
        history = deepcopy(origins[cid]["history"] + branches[arm].get(cid, []))
        options = {"history_start": policy[arm]["initial_history_start"], "instructions": instructions, "review_description": review}
        action = f"grounding/{cid}/turn/{step}"
        metadata = {**slot, "namespace": arm, "kernel_arm": policy[arm]["kernel_arm"], "action_id": action,
                    "context_options": options, "max_calls": 3}
        result = audit_turn(root / cid / arm / f"step-{step:03d}", metadata, by_id[cid]["continuation"][step],
                            history, deepcopy(db[arm]["states"][cid]), cap=cap, output_tokens=manifest["output_tokens_hint"],
                            mechanism=mechanism, prompts=prompts, contracts=contracts, check=check)
        row = result["row"]
        recorded += result["result_present"]
        rows.append(row)
        expected_paths.update(result["paths"])
        inspections.extend(result["inspections"])
        db[arm]["states"][cid] = deepcopy(row["after"])
        db[arm]["actions"].update(result["actions"])
        db[arm]["events"][action] = result["event_record"]
        db[arm]["pending"][action] = result["pending_record"]
        branches[arm].setdefault(cid, []).append(deepcopy(row["event"]))
        outcomes.append({**slot, "result_present": result["result_present"], "calls": len(row["calls"]),
                         "reply_returned": row["response_text"] is not None, "budget_failed": row["budget_failed"],
                         "error": row["error"], "source_visibility": row["source_visibility"]})
    check(recorded == 24 and set(root.glob("**/result.json")) == expected_paths,
          "exact_24_turn_and_attempt_inventory", "Missing replies and rejected operations retain every assigned slot")
    databases = {root / "stores" / arm / filename for arm in ARMS
                 for filename in ("notes.sqlite", "conversations.sqlite", "pending.sqlite")}
    check(set((root / "stores").glob("**/*.sqlite")) == databases, "exact_nine_database_files", "No shared or hidden branch store")
    for arm in ARMS:
        directory = root / "stores" / arm
        actual_states = {scope: json.loads(state) for scope, state in database_table(directory / "notes.sqlite", "SELECT scope,state FROM attribution_states")}
        actual_imports = {scope: (json.loads(state), json.loads(origin)) for scope, state, origin in
                          database_table(directory / "notes.sqlite", "SELECT scope,state,source FROM initiative_imports")}
        actual_actions = {action: (scope, json.loads(args), json.loads(receipt)) for action, scope, args, receipt in
                          database_table(directory / "notes.sqlite", "SELECT action_id,scope,arguments,receipt FROM attribution_actions")}
        actual_events = {action: (scope, seq, event_id, json.loads(args), json.loads(event)) for action, scope, seq, event_id, args, event in
                         database_table(directory / "conversations.sqlite", "SELECT action_id,scope,sequence,event_id,arguments,payload FROM conversation_events")}
        actual_pending = {action: (scope, seq, event_id, json.loads(args), json.loads(event), finished)
                          for action, scope, seq, event_id, args, event, finished in database_table(directory / "pending.sqlite",
                          "SELECT action_id,scope,sequence,event_id,arguments,payload,finished FROM initiative_pending_turns")}
        expected = db[arm]
        check(actual_states == expected["states"] and actual_actions == expected["actions"], "namespace_exact_memory_transactions", arm)
        check(actual_imports == expected["imports"], "namespace_exact_frozen_imports", arm)
        check(actual_events == expected["events"] and actual_pending == expected["pending"], "namespace_actual_and_pending_dialogue", arm)
        ids = [record[2] for record in actual_events.values()]
        check(len(ids) == len(set(ids)), "event_identity_unique_within_namespace", arm)
    calls = [call for row in rows for call in row["calls"]]
    raw_paths = sorted(root.glob("**/call-*.json"))
    raw_calls = [read(path) for path in raw_paths]
    check(Counter(map(encoded, calls)) == Counter(map(encoded, raw_calls)) and len(raw_calls) <= 72,
          "all_raw_calls_no_hidden_retries", "One request per actual attempt; no fourth call")
    provider_ids = [value for item in inspections for value in item["provider_ids"]]
    issues = [value for item in inspections for value in item["issues"]]
    times = [value for item in inspections for value in item["times"]]
    sizes = [value for item in inspections for value in item["sizes"]]
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & old_receipts),
          "unique_new_provider_receipts", "Event IDs may be namespace-local, provider receipts may not")
    check(all(a[1] + a[2] <= b[1] + .01 for a, b in zip(times, times[1:])), "serial_actual_request_order", "Actual requests follow the seeded schedule")
    check(all(sha(source / name) == digest for name, digest in source_hashes.items()), "source_files_unchanged_during_audit", "Source reads are immutable")
    check(read(root / "progress.json") == {"finished_turns": recorded, "planned_turns": 24, "model_calls": len(calls)},
          "complete_progress_inventory", "Failed turns remain counted")
    total = counts(rows)
    by_arm = {arm: counts([row for row in rows if row["arm"] == arm]) for arm in ARMS}
    provenance = not mechanism and len(provider_ids) == len(raw_calls) and bool(raw_calls) and not issues
    complete = recorded == 24 and len(raw_calls) >= 24 and not total["budget_failed_turns"]
    source_provenance = not mechanism and source_report is not None and source_report["passed"]
    expected_level = "mechanism_only" if mechanism else "luna_pilot" if complete and provenance and not any(row["error"] for row in rows) else "incomplete_luna_pilot"
    visible_complete = sum(row["arm"] == "visible" and bool(row["source_visibility"])
                           and row["source_visibility"][0]["card_original_visible"]
                           and row["source_visibility"][0]["closure_original_visible"] for row in rows)
    check(summary is not None, "completed_summary", "Partial runs cannot be complete pilots")
    if summary is not None:
        for actual, expected, label in [(summary, total, "overall"), *[(summary.get("by_arm", {}).get(arm, {}), by_arm[arm], arm) for arm in ARMS]]:
            check(all(actual.get(k) == v for k, v in expected.items() if k != "usage"), "recomputed_turn_and_action_counts", label)
            check(all(actual.get("usage", {}).get(k) == v for k, v in expected["usage"].items()), "recomputed_usage", label)
        check(summary.get("evidence_level") == expected_level and summary.get("planned_turns") == 24
              and summary.get("finished_turns") == recorded and summary.get("verified_luna_responses") == len(provider_ids)
              and summary.get("source_unchanged") is True, "summary_evidence_and_denominators", "No outcome exclusions or mechanism-to-live promotion")
        check(summary.get("visible_reference_first_call_complete_turns") == visible_complete,
              "summary_actual_reference_visibility", "Both actual original replies must exist and appear in the actual first call")
        check(summary.get("context_audit") == {"max_bytes": max(sizes, default=0), "over_cap": sum(n > cap for n in sizes)},
              "summary_actual_context_sizes", "Every raw request including rejected tool proposals")
        check(summary.get("errors") == [{k: row[k] for k in ("case", "arm", "step", "error")} for row in rows if row["error"]],
              "summary_all_failure_outcomes", "No invented final reply")
    audited_files = expected_paths | databases | set(raw_paths) | {root / name for name in (
        "manifest.json", "source-data.json", "cases.json", "run-order.json", "protocol-snapshot.md", "progress.json", "summary.json")}
    audited_files.update(root / name for name in verifier_snapshots)
    audited_files.update(snapshot / name for name in artifacts)
    dependencies = ["audit_companion_" + name + ".py" for name in AUDIT_NAMES]
    report = {"audit_version": 1, "passed": not failures and (mechanism or (provenance and source_provenance)),
              "integrity_passed": not failures, "provider_provenance_complete": provenance,
              "source_provider_provenance_complete": source_provenance, "source_is_mechanism_stub": stub,
              "full_turn_schedule_completed": complete, "evidence_scope": expected_level,
              "planned_turns": 24, "recorded_turns": recorded, "model_calls": len(raw_calls), "verified_model_calls": len(provider_ids),
              "max_context_bytes": max(sizes, default=0), "visible_reference_first_call_complete_turns": visible_complete,
              "checks": dict(checks), "failures": failures, "unverified_provider_calls": issues,
              "counts": total, "by_arm": by_arm, "planned_turn_outcomes": outcomes,
              "source_dependency_files": len(source_hashes), "source_dependency_sha256": source_hashes,
              "audited_run_file_sha256": {p.relative_to(root).as_posix(): sha(p) for p in sorted(audited_files) if p.is_file()},
              "audit_script_sha256": sha(Path(__file__)), "audit_dependency_sha256": {name: sha(Path(__file__).with_name(name)) for name in dependencies},
              "provider_evidence_form": "Saved adapter attestations and final visible projections, not independent server authentication.",
              "interpretation_limits": [
                  "Only final decisions execute; visible commentary is diagnostic evidence only.",
                  "Literal retrieval can prefer a recent repeated user mention over the original card; no query is silently expanded.",
                  "Original-card exposure requires the exact archived event and an actual assistant reply, not a note or matching ID alone.",
                  "Whole records, current message, notes, receipts and recalled text compete within the actual input budget.",
                  "Each second turn includes only its own branch's real first reply and committed memory changes.",
                  "A successful write remains committed even if no final reply follows; rejected writes and failed calls remain outcomes.",
                  "Role quotations attest text provenance, not semantic entailment, aesthetic correctness, identity or subjective feeling.",
                  "This explicitly artifact-dependent task does not measure unprompted recall in free conversation."]}
    if write_report:
        target = Path(report_path).resolve() if report_path is not None else root / "independent-audit.json"
        if target.is_relative_to(source) or target in audited_files or target in {(source / name).resolve() for name in source_hashes}:
            raise ValueError("Audit output must not overwrite a source run or audited input")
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
                     "source_provider_provenance_complete", "recorded_turns", "model_calls", "max_context_bytes", "failures")}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["integrity_passed"] else 1)
