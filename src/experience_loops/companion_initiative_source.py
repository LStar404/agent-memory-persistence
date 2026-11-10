"""Load four real appraisal histories and their actually committed note states.

The last accepted review precedes at least the last dialogue reply. Its coverage
is recorded explicitly rather than pretending that notes summarize all events.
Saved provider fields are adapter attestations, not raw server authentication.
"""

from contextlib import closing
from copy import deepcopy
import ast
import hashlib
import json
import os
from pathlib import Path
import sqlite3

from .companion_attribution_memory import review_arguments, review_context, _state
from .companion_consolidation import consolidation_context
from .companion_memory import _history
from .companion_transfer import load_transfer_source
from .companion_transfer_cases import transfer_message
from .lifespan import _encoded
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT, ModelError, normalize_decision


CASE_IDS = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")
EMPTY = {"revision": 0, "notes": []}


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _decode(text):
    try:
        value = json.loads(text)
        if not isinstance(value, dict) or "arguments" in value or not isinstance(value.get("arguments_json"), str):
            return None
        value["arguments"] = json.loads(value.pop("arguments_json"))
        return normalize_decision(value)
    except (ValueError, TypeError, ModelError):
        return None


def _snapshot_contract(root, read_bytes):
    """Read only literal prompt definitions, without executing archived Python."""
    base = root / "source_snapshot/src/experience_loops"
    original = ast.parse(read_bytes(base / "luna.py").decode("utf-8-sig"))
    legacy = next(ast.literal_eval(node.value) for node in original.body if isinstance(node, ast.Assign)
                  and any(isinstance(target, ast.Name) and target.id == "_INSTRUCTIONS" for target in node.targets))
    plan = ast.parse(read_bytes(base / "luna_plan.py").decode("utf-8-sig"))
    node = next(node.value for node in plan.body if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "_FINAL_DECISION_INSTRUCTIONS" for target in node.targets))
    _require(isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "replace"
             and isinstance(node.func.value, ast.Name) and node.func.value.id == "_INSTRUCTIONS"
             and len(node.args) == 2 and not node.keywords, "Unsupported archived final submission contract")
    old, new = (ast.literal_eval(arg) for arg in node.args)
    _require(isinstance(legacy, str) and isinstance(old, str) and isinstance(new, str) and legacy.count(old) == 1,
             "Malformed archived final submission contract")
    return legacy.replace(old, new)


def load_initiative_source(source_dir, *, mechanism_only=False):
    """Verify source calls, conversations and attributed memory without mutation.

    Dependency keys are relative to source_dir and may name its declared sibling
    stance run via ../. Every dependency must resolve inside the same parent.
    state_through_event_id is the last event seen by the latest accepted review,
    including a valid keep; it does not mean every fact was retained in notes.
    """
    root = Path(source_dir).resolve()
    parent, files = root.parent, {}

    def read_bytes(path):
        path = Path(path).resolve()
        _require(path.is_relative_to(parent) and path.is_file(), "Source dependency is missing or escapes the source parent")
        contents = path.read_bytes()
        digest = hashlib.sha256(contents).hexdigest()
        _require(path not in files or files[path] == digest, "Source dependency changed during loading")
        files[path] = digest
        return contents

    def read(path):
        return json.loads(read_bytes(path).decode("utf-8"))

    def rows(path, query, parameters=()):
        read_bytes(path)
        wal = path.with_name(path.name + "-wal")
        _require(not wal.exists() or wal.stat().st_size == 0, "Source database must be checkpointed before loading")
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as db:
            return db.execute(query, parameters).fetchall()

    manifest = read(root / "manifest.json")
    _require(manifest.get("task_version") == "companion_consolidation_v1"
             and manifest.get("model") == ("scripted" if mechanism_only else LUNA_MODEL_ID)
             and manifest.get("reasoning_effort") == (None if mechanism_only else LUNA_REASONING_EFFORT)
             and manifest.get("cases") == list(CASE_IDS), "A matching four-case consolidation source is required")
    budget = manifest.get("context_bytes")
    _require(type(budget) is int and budget > 0, "Source context budget is invalid")
    for name, field in (("source-data.json", "source_data_sha256"), ("cases.json", "cases_sha256"),
                        ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        _require(hashlib.sha256(read_bytes(root / name)).hexdigest() == manifest.get(field), "Frozen source artifact differs from its manifest")
    artifacts = manifest.get("artifact_sha256")
    _require(isinstance(artifacts, dict) and artifacts, "Source code snapshot is missing")
    for relative, digest in artifacts.items():
        path = (root / "source_snapshot" / relative).resolve()
        _require(path.is_relative_to(root / "source_snapshot"), "Archived source path escapes its snapshot")
        _require(hashlib.sha256(read_bytes(path)).hexdigest() == digest, "Archived source code hash differs")
    _require(manifest.get("source_sha256") == {Path(name).name: digest for name, digest in artifacts.items() if Path(name).suffix == ".py"},
             "Source code digest inventories disagree")
    contract = _snapshot_contract(root, read_bytes)
    imported = read(root / "source-data.json")
    source_name = imported.get("source_run")
    _require(isinstance(source_name, str) and source_name not in ("", ".", "..") and Path(source_name).name == source_name,
             "Original stance source must be the declared sibling run")
    original = (parent / source_name).resolve()
    _require(original.parent == parent and original != root, "Original stance source escapes the declared sibling location")
    expected_source_files = imported.get("source_files")
    _require(isinstance(expected_source_files, dict) and expected_source_files, "Original source dependencies are missing")
    for relative, digest in expected_source_files.items():
        path = (original / relative).resolve()
        _require(path.is_relative_to(original), "Original stance dependency escapes its run")
        _require(hashlib.sha256(read_bytes(path)).hexdigest() == digest, "Original stance dependency differs from frozen import")
    rows(original / "conversations.sqlite", "SELECT 1")  # Refuse an uncheckpointed archive before the existing verifier reads it.
    _require(load_transfer_source(original, mechanism_only=mechanism_only) == imported,
             "Imported preface histories differ from their actual source")
    origins = {item["case"]: _history(item["history"]) for item in imported["cases"]}
    material = read(root / "cases.json")
    cases = material.get("cases", [])
    orders = {case_id: ("forward" if index % 2 == 0 else "reversed") for index, case_id in enumerate(CASE_IDS)}
    _require([case.get("id") for case in cases] == list(CASE_IDS) and material.get("orders") == manifest.get("orders") == orders,
             "Source cases or presentation orders differ")
    schedule = read(root / "run-order.json")
    scheduled = [(item.get("case"), item.get("arm"), item.get("stage"), item.get("step")) for item in schedule]
    _require(len(scheduled) == len(set(scheduled)) == 56, "Source allocation is incomplete or duplicated")
    receipts, event_ids = set(), set()
    for case_id in CASE_IDS:
        for step in range(2):
            path = original / case_id / "preface" / f"step-{step:03d}" / "calls/call-0001.json"
            call = read(path)
            response = call.get("response") or {}
            meta = response.get("metadata") or {}
            if not mechanism_only:
                _require(meta.get("billing_transport") == "chatgpt_plan_oauth"
                         and meta.get("model_identity_basis") == "OpenAI Responses SSE model field",
                         "Original response lacks matching provider metadata")
                receipt = meta.get("provider_receipt_id")
                _require(isinstance(receipt, str) and receipt.strip() and receipt not in receipts, "Original provider receipt is missing or repeated")
                receipts.add(receipt)
        _require(len(origins[case_id]) == 2, "Each origin must contain exactly two actual preface exchanges")
        for event in origins[case_id]:
            _require(event["id"] not in event_ids, "Source event IDs are repeated")
            event_ids.add(event["id"])

    def call_for(out, row, context, output_tokens):
        fits = len(_encoded(context).encode("utf-8")) <= budget
        paths = sorted((out / "calls").glob("*.json"))
        calls = [read(path) for path in paths]
        _require(row.get("calls") == calls and len(calls) == int(fits) and row.get("budget_failed") is (not fits),
                 "Source slot calls or budget status differ")
        decision, timing = None, None
        for call in calls:
            _require(call.get("context") == context and call.get("sequence") == 1 and call.get("max_output_tokens") == output_tokens,
                     "Source request saw different context or budgets")
            response = call.get("response")
            _require((call.get("status") == "succeeded") == (response is not None)
                     and not ("response" in call and "error" in call), "Source request status and payload disagree")
            if response is not None:
                try:
                    decision = normalize_decision(response.get("decision"))
                except ModelError:
                    pass
            payload = response or call.get("error", {})
            meta = payload.get("metadata") or {}
            if mechanism_only:
                _require(response is None or (response.get("model") == "scripted" and meta.get("behavioral_evidence") is False),
                         "Mechanism source must use explicit scripted responses")
                _require("submission_contract" not in meta or meta["submission_contract"] == "final_decision_v1",
                         "Scripted selected source uses a different submission contract")
            else:
                receipt = meta.get("provider_receipt_id")
                _require((response is None or response.get("model") == LUNA_MODEL_ID)
                         and meta.get("model_identity_verified") is True and meta.get("provider_receipt_verified") is True
                         and meta.get("reasoning_effort") == LUNA_REASONING_EFFORT
                         and meta.get("billing_transport") == "chatgpt_plan_oauth"
                         and meta.get("model_identity_basis") == "OpenAI Responses SSE model field"
                         and isinstance(receipt, str) and receipt.strip() and receipt not in receipts,
                         "Selected source response lacks a distinct exact-model provider receipt")
                receipts.add(receipt)
                _require(meta.get("context_sha256") == hashlib.sha256(_encoded(context).encode("utf-8")).hexdigest(),
                         "Selected source context digest differs")
                instructions = (contract + " Return only one JSON object with keys kind, tool, arguments_json, answer, "
                                "and evidence_ids (an array of record ID strings). Keep it under " + str(output_tokens) + " output tokens.")
                _require(meta.get("submission_contract") == "final_decision_v1" and meta.get("request_instructions") == instructions
                         and meta.get("instructions_sha256") == hashlib.sha256(instructions.encode("utf-8")).hexdigest(),
                         "Selected source used a different final submission contract")
            visible = meta.get("visible_messages", [])
            _require(isinstance(visible, list) and all(isinstance(item, dict) and set(item) == {"phase", "text"}
                     and item["phase"] in (None, "commentary", "final_answer") and isinstance(item["text"], str) for item in visible),
                     "Source visible-message projection is malformed")
            if visible or not mechanism_only:
                finals = [item for item in visible if item["phase"] != "commentary"]
                final = _decode(finals[0]["text"]) if len(finals) == 1 else None
                _require(final == decision and (response is None or mechanism_only or final is not None),
                         "Source decision differs from its final-only message")
            start, duration = call.get("started_at"), call.get("elapsed_seconds")
            _require(type(start) in (int, float) and type(duration) in (int, float) and duration >= 0, "Source request timing is missing")
            timing = start, duration
        _require(row.get("decision") == decision, "Source result decision differs from its saved response")
        return decision, timing

    result = []
    for case in cases:
        case_id, scope = case["id"], case["id"] + "/attributed"
        history, branch, state, through = deepcopy(origins[case_id]), [], deepcopy(EMPTY), None
        expected_actions, expected_events, times = {}, {}, []
        selected_keys = [(case_id, "attributed", stage, step) for step in range(2)
                         for stage in (("review-initial", "dialogue") if step == 0 else ("review-update", "dialogue"))]
        _require(all(key in scheduled for key in selected_keys)
                 and [scheduled.index(key) for key in selected_keys] == sorted(scheduled.index(key) for key in selected_keys),
                 "Selected source stages are out of order")
        for step, review_stage in enumerate(("review-initial", "review-update")):
            current = transfer_message(case, step, orders[case_id])
            out = root / scope / review_stage
            row = read(out / "result.json")
            before = deepcopy(state)
            review_history = deepcopy(history)
            try:
                context = review_context(review_history, before, "attributed", budget)
            except ValueError:
                context = review_context(review_history, before, "attributed", 2**63 - 1)
            decision, timing = call_for(out, row, context, manifest["review_output_tokens"])
            if timing:
                times.append(timing)
            args, candidate, fits = None, None, None
            if decision is not None:
                try:
                    args = review_arguments(decision, before, review_history, "attributed")
                except ValueError:
                    pass
            if args is not None:
                candidate = {"revision": before["revision"] + int(args["operation"] == "replace"), "notes": args["notes"]}
                try:
                    consolidation_context(current, branch, candidate, "attributed", budget)
                    fits = True
                except ValueError:
                    fits = False
            accepted = candidate is not None and fits is True
            receipt = None
            if accepted:
                state = deepcopy(candidate)
                through = review_history[-1]["id"]
                action = f"consolidation/{scope}/{review_stage}"
                receipt = {"action_id": action, "scope": scope, "operation": args["operation"], "before": before, "after": state}
                expected_actions[action] = (scope, args, receipt)
            _require(row.get("case") == case_id and row.get("arm") == "attributed" and row.get("stage") == review_stage
                     and row.get("step") == step and row.get("order") == orders[case_id]
                     and row.get("history") == review_history and row.get("before") == before and row.get("after") == state
                     and row.get("receipt") == receipt and row.get("diagnostic_only") is False
                     and row.get("valid_final_review_proposal") is (args is not None) and row.get("candidate_fits_next_probe") is fits
                     and (row.get("error") is None) == accepted, "Attributed review result differs from its actual validated transition")
            out = root / scope / f"step-{step:03d}"
            row = read(out / "result.json")
            context = consolidation_context(current, branch, state, "attributed", budget)
            decision, timing = call_for(out, row, context, manifest["reply_output_tokens"])
            if timing:
                times.append(timing)
            _require(decision is not None and decision["kind"] == "final", "Four actual confirmed source replies are required")
            answer = decision["answer"]
            action = f"consolidation/{scope}/dialogue/{step}"
            event_id = "dialogue-" + hashlib.sha256(action.encode("utf-8")).hexdigest()[:12]
            event = {"id": event_id, "day": current["day"], "user": current["text"], "assistant": answer}
            arguments = {"scope": scope, "sequence": step, "day": current["day"], "user": current["text"], "assistant": answer}
            _require(row.get("case") == case_id and row.get("arm") == "attributed" and row.get("stage") == "dialogue"
                     and row.get("step") == step and row.get("order") == orders[case_id]
                     and row.get("current") == current and row.get("history") == branch and row.get("state") == state
                     and row.get("response_text") == answer and row.get("event") == event
                     and row.get("error") is None and row.get("budget_failed") is False,
                     "Attributed dialogue differs from its actual branch or committed state")
            _require(event_id not in event_ids, "Selected actual event IDs are repeated")
            event_ids.add(event_id)
            expected_events[action] = (scope, step, event_id, arguments, event)
            branch.append(event)
            history.append(event)
        saved_states = rows(root / "notes.sqlite", "SELECT state FROM attribution_states WHERE scope=?", (scope,))
        saved_actions = {action: (saved_scope, json.loads(args), json.loads(receipt)) for action, saved_scope, args, receipt in
                         rows(root / "notes.sqlite", "SELECT action_id,scope,arguments,receipt FROM attribution_actions WHERE scope=?", (scope,))}
        saved_events = {action: (saved_scope, sequence, event_id, json.loads(args), json.loads(event))
                        for action, saved_scope, sequence, event_id, args, event in rows(root / "conversations.sqlite",
                            "SELECT action_id,scope,sequence,event_id,arguments,payload FROM conversation_events WHERE scope=?", (scope,))}
        _require(through is not None and len(saved_states) == 1 and json.loads(saved_states[0][0]) == state
                 and saved_actions == expected_actions, "Latest attributed state or immutable commit receipts differ")
        _require(saved_events == expected_events, "Attributed archive contains missing, changed or extra actual events")
        _require(all(start + duration <= next_start + 0.01 for (start, duration), (next_start, _) in zip(times, times[1:])),
                 "Actual review and dialogue timings are out of order")
        _state(state, "attributed", {event["id"]: event for event in history})
        covered = next(index for index, event in enumerate(history) if event["id"] == through)
        result.append({"case": case_id, "history": deepcopy(history), "state": deepcopy(state),
                       "state_through_event_id": through, "state_lag_events": [event["id"] for event in history[covered + 1:]]})
    _require(all(path.is_file() and _sha(path) == digest for path, digest in files.items()), "Source bytes changed while being read")
    return {"source_run": root.name,
            "source_files": {Path(os.path.relpath(path, root)).as_posix(): digest for path, digest in sorted(files.items())},
            "cases": result}
