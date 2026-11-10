"""Read-only import of the four completed archive conversations in initiative v1.

This deliberately narrow loader requires unchanged imported notes, no memory
actions, and all 96 direct final replies. It does not pretend to reconstruct a
general tool transaction history. Provider proofs are saved adapter attestations.
"""

from contextlib import closing
from copy import deepcopy
import ast
import hashlib
import json
import os
from pathlib import Path
import random
import sqlite3

from .companion_initiative_cases import initiative_cases
from .companion_initiative_source import CASE_IDS, _decode, _require, _snapshot_contract, load_initiative_source
from .companion_memory import _history
from .lifespan import _encoded
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT, normalize_decision


ARMS = ("window", "notes", "archive")


def _frozen_prompts(value):
    """Extract literal v1 prose only; archived Python is never executed."""
    tree = ast.parse(value.decode("utf-8-sig"))
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id in ("REVIEW_DESCRIPTION", "RECALL_DESCRIPTION"):
                    constants[target.id] = ast.literal_eval(node.value)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "initiative_context")
    contexts = [node.value for node in ast.walk(function) if isinstance(node, ast.Assign)
                and any(isinstance(target, ast.Name) and target.id == "context" for target in node.targets)
                and isinstance(node.value, ast.Dict)]
    _require(len(contexts) == 1, "Unsupported archived context literal")
    constants["instructions"] = next(ast.literal_eval(v) for k, v in zip(contexts[0].keys, contexts[0].values)
                                     if isinstance(k, ast.Constant) and k.value == "instructions")
    _require(set(constants) == {"REVIEW_DESCRIPTION", "RECALL_DESCRIPTION", "instructions"}
             and all(isinstance(text, str) and text for text in constants.values()), "Archived prompt literals are missing")
    return constants


def _v1_context(current, history, state, arm, budget, prompts):
    """Rebuild the original first-call projection for a zero-action v1 turn."""
    tools = []
    if arm != "window":
        tools.append({"name": "review_notes", "description": prompts["REVIEW_DESCRIPTION"]})
        if arm == "archive":
            tools.append({"name": "recall_events", "description": prompts["RECALL_DESCRIPTION"]})
    context = {"instructions": prompts["instructions"], "tools": tools, "calls_left": 1 if arm == "window" else 3,
               "history": [], "recalled": [], "tool_receipts": [], "notes": deepcopy(state),
               "current": {"event_id": current["id"], "day": current["day"], "text": current["user"]},
               "omitted_events": len(history)}
    size = lambda value: len(_encoded(value).encode("utf-8"))
    _require(size(context) <= budget, "Source mandatory context does not fit")
    full = {**context, "history": deepcopy(history), "omitted_events": 0}
    # The original v1 walk stops at the first oversized complete preceding event.
    # This also avoids assuming serialization size is monotone for every number.
    selected = []
    for event in reversed(history):
        candidate = [event, *selected]
        probe = {**context, "history": candidate, "omitted_events": len(history) - len(candidate)}
        if size(probe) > budget:
            break
        selected = candidate
    context.update(history=deepcopy(selected), omitted_events=len(history) - len(selected))
    visible = {event["id"] for event in selected}
    return context, {"uncropped_bytes": size(full), "actual_bytes": size(context),
                     "visible_history_ids": [event["id"] for event in selected], "recalled_ids": [],
                     "omitted_ids": [event["id"] for event in history if event["id"] not in visible],
                     "omission_rule": "longest chronological suffix of whole non-recalled events fitting after mandatory fields"}


def load_reopening_source(source_dir, *, mechanism_only=False):
    """Return twelve actual exchanges and the truthful coverage of old notes.

    All dependencies, including declared sibling consolidation and stance runs,
    must stay inside source_dir's parent. Databases are opened immutable/read-only
    after rejecting pending WAL data. No run, note or dialogue is modified.
    """
    root = Path(source_dir).resolve()
    parent, files = root.parent, {}

    def read_bytes(path):
        path = Path(path).resolve()
        _require(path.is_relative_to(parent) and path.is_file(),
                 "Source dependency is missing or escapes the source parent")
        value = path.read_bytes()
        digest = hashlib.sha256(value).hexdigest()
        _require(path not in files or files[path] == digest, "Source dependency changed during loading")
        files[path] = digest
        return value

    def read(path):
        return json.loads(read_bytes(path).decode("utf-8"))

    def rows(path, query):
        read_bytes(path)
        wal = path.with_name(path.name + "-wal")
        _require(not wal.exists() or wal.stat().st_size == 0,
                 "Source database must be checkpointed before loading")
        with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as db:
            return db.execute(query).fetchall()

    manifest = read(root / "manifest.json")
    _require(manifest.get("task_version") == "companion_initiative_v1"
             and manifest.get("model") == ("scripted" if mechanism_only else LUNA_MODEL_ID)
             and manifest.get("reasoning_effort") == (None if mechanism_only else LUNA_REASONING_EFFORT)
             and manifest.get("arms") == list(ARMS)
             and manifest.get("planned_turns") == 96 and manifest.get("max_model_calls") == 224
             and manifest.get("max_calls_per_turn") == {"window": 1, "notes": 3, "archive": 3}
             and manifest.get("submission_contract") == "final_decision_v1"
             and manifest.get("output_limit_enforced_by_plan_transport") is False,
             "A matching complete initiative v1 source is required")
    budget, output_tokens = manifest.get("context_bytes"), manifest.get("output_tokens_hint")
    _require(type(budget) is int and budget == 4096 and type(output_tokens) is int and output_tokens > 0,
             "Initiative source requires the fixed 4096-byte context budget")
    _require(type(manifest.get("seed")) is int, "Initiative source seed is invalid")
    for name, field in (("source-data.json", "source_data_sha256"), ("cases.json", "cases_sha256"),
                        ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        _require(hashlib.sha256(read_bytes(root / name)).hexdigest() == manifest.get(field),
                 "Frozen initiative artifact differs from its manifest")
    artifacts = manifest.get("artifact_sha256")
    _require(isinstance(artifacts, dict) and artifacts, "Initiative code snapshot is missing")
    for relative, digest in artifacts.items():
        path = (root / "source_snapshot" / relative).resolve()
        _require(path.is_relative_to(root / "source_snapshot"), "Archived code escapes its snapshot")
        _require(hashlib.sha256(read_bytes(path)).hexdigest() == digest, "Archived code hash differs")
    _require(manifest.get("source_sha256") == {
        Path(name).name: digest for name, digest in artifacts.items() if Path(name).suffix == ".py"
    }, "Initiative code digest inventories disagree")
    # Reuse unchanged pure material/schema functions, never archived Python. The
    # context itself is reconstructed independently from frozen prompt literals.
    for name in ("companion_initiative_cases.py", "companion_transfer_cases.py", "companion_memory.py", "lifespan.py"):
        local = Path(__file__).with_name(name)
        _require(hashlib.sha256(local.read_bytes()).hexdigest() == artifacts.get("src/experience_loops/" + name),
                 "The installed initiative context/material implementation differs from its archived version")
    contract = _snapshot_contract(root, read_bytes)
    prompts = _frozen_prompts(read_bytes(root / "source_snapshot/src/experience_loops/companion_initiative.py"))

    imported = read(root / "source-data.json")
    source_name = imported.get("source_run")
    _require(isinstance(source_name, str) and source_name not in ("", ".", "..")
             and Path(source_name).name == source_name, "Consolidation source must be a declared sibling run")
    prior = (parent / source_name).resolve()
    _require(prior.parent == parent and prior != root, "Consolidation source escapes its declared sibling location")
    dependencies = imported.get("source_files")
    _require(isinstance(dependencies, dict) and dependencies, "Consolidation source dependencies are missing")
    for relative, digest in dependencies.items():
        path = (prior / relative).resolve()
        _require(path.is_relative_to(parent), "Transitive source dependency escapes the source parent")
        _require(hashlib.sha256(read_bytes(path)).hexdigest() == digest,
                 "Consolidation dependency differs from the frozen import")
    _require(load_initiative_source(prior, mechanism_only=mechanism_only) == imported,
             "Imported histories and note states differ from their verified consolidation source")
    _require([item.get("case") for item in imported["cases"]] == list(CASE_IDS),
             "Four ordered actual source cases are required")
    origins = {item["case"]: item for item in imported["cases"]}
    for origin in origins.values():
        history = _history(origin["history"])
        _require(len(history) == 4 and all(event["assistant"] is not None for event in history),
                 "Each initiative origin must have four actual exchanges")
    material = read(root / "cases.json")
    _require(material == {"cases": initiative_cases()}, "Initiative material differs from the frozen version")
    cases = material["cases"]
    _require([case["id"] for case in cases] == list(CASE_IDS), "Initiative case order differs")
    schedule, rng = [], random.Random(manifest["seed"])
    for step in range(8):
        phase = [{"case": case["id"], "arm": arm, "step": step} for case in cases for arm in ARMS]
        rng.shuffle(phase)
        schedule.extend(phase)
    _require(read(root / "run-order.json") == schedule, "Initiative source allocation or chronology differs")
    by_case = {case["id"]: case for case in cases}
    histories = {(case_id, arm): deepcopy(origins[case_id]["history"]) for case_id in CASE_IDS for arm in ARMS}
    expected_events, expected_pending, expected_calls, event_ids = {}, {}, set(), set()
    receipts, timings, exposures = set(), [], []
    # Include actual upstream receipts in uniqueness checks; a copied old response
    # must not be accepted as a fresh conversation reply.
    for relative in dependencies:
        if "/calls/call-" in Path(relative).as_posix() and relative.endswith(".json"):
            old = read(prior / relative)
            receipt = (old.get("response") or old.get("error", {})).get("metadata", {}).get("provider_receipt_id")
            if receipt:
                _require(receipt not in receipts, "Upstream provider receipts are repeated")
                receipts.add(receipt)

    for slot in schedule:
        case_id, arm, step = slot["case"], slot["arm"], slot["step"]
        scope, action = case_id + "/" + arm, f"initiative/{case_id}/{arm}/turn/{step}"
        folder = root / scope / f"step-{step:03d}"
        row, attempt = read(folder / "result.json"), read(folder / "attempt-000/result.json")
        call_path = folder / "attempt-000/calls/call-0001.json"
        call = read(call_path)
        expected_calls.add(call_path.resolve())
        history = histories[case_id, arm]
        state = None if arm == "window" else origins[case_id]["state"]
        message = by_case[case_id]["turns"][step]
        event_id = "dialogue-" + hashlib.sha256(action.encode("utf-8")).hexdigest()[:12]
        _require(event_id not in event_ids, "New initiative event IDs repeat")
        event_ids.add(event_id)
        current = {"id": event_id, "day": message["day"], "user": message["text"], "assistant": None}
        context, exposure = _v1_context(current, history, state, arm, budget, prompts)
        exposures.append(exposure)
        _require(call.get("context") == context and call.get("sequence") == 1
                 and call.get("max_output_tokens") == output_tokens and call.get("status") == "succeeded"
                 and "error" not in call, "Source request differs from its exact default context or succeeded call")
        response = call.get("response")
        _require(isinstance(response, dict), "Every initiative source slot requires an actual response")
        decision = normalize_decision(response.get("decision"))
        _require(decision["kind"] == "final" and bool(decision["answer"].strip()),
                 "This source loader requires 96 direct final replies and zero tool proposals")
        meta = response.get("metadata") or {}
        _require(meta.get("submission_contract") == "final_decision_v1", "Source final submission contract differs")
        if mechanism_only:
            _require(response.get("model") == "scripted" and meta.get("behavioral_evidence") is False,
                     "Mechanism history requires explicit scripted responses")
        else:
            receipt = meta.get("provider_receipt_id")
            _require(response.get("model") == LUNA_MODEL_ID
                     and meta.get("model_identity_verified") is True and meta.get("provider_receipt_verified") is True
                     and meta.get("reasoning_effort") == LUNA_REASONING_EFFORT
                     and meta.get("billing_transport") == "chatgpt_plan_oauth"
                     and meta.get("model_identity_basis") == "OpenAI Responses SSE model field"
                     and isinstance(receipt, str) and receipt.strip() and receipt not in receipts,
                     "Initiative source lacks a distinct exact-model low provider receipt")
            receipts.add(receipt)
            instructions = (contract + " Return only one JSON object with keys kind, tool, arguments_json, answer, "
                            "and evidence_ids (an array of record ID strings). Keep it under " + str(output_tokens) + " output tokens.")
            _require(meta.get("request_instructions") == instructions
                     and meta.get("instructions_sha256") == hashlib.sha256(instructions.encode("utf-8")).hexdigest()
                     and meta.get("context_sha256") == hashlib.sha256(_encoded(context).encode("utf-8")).hexdigest()
                     and meta.get("requested_output_tokens") == output_tokens and meta.get("output_limit_enforced") is False,
                     "Initiative source request/transport digest differs")
        visible = meta.get("visible_messages", [])
        _require(isinstance(visible, list), "Source visible-message projection is malformed")
        if visible or not mechanism_only:
            _require(len(visible) == 1 and set(visible[0]) == {"phase", "text"}
                     and visible[0]["phase"] == "final_answer" and isinstance(visible[0]["text"], str)
                     and _decode(visible[0]["text"]) == decision,
                     "This source requires one actual final-only message, without commentary proposals")
        started, elapsed = call.get("started_at"), call.get("elapsed_seconds")
        _require(type(started) in (int, float) and type(elapsed) in (int, float) and elapsed >= 0,
                 "Initiative source call timing is invalid")
        timings.append((started, elapsed))
        expected_attempt = {"index": 0, "exposure": exposure, "decision": decision, "calls": [call], "error": None,
                            "before": state, "action": None, "receipt": None, "witnesses": [], "matched_events": [],
                            "valid_review_proposal": None, "candidate_fits": None, "after": state}
        event = {**current, "assistant": decision["answer"]}
        expected_row = {**slot, "current": current, "history": history, "before": state, "after": state,
                        "attempts": [expected_attempt], "calls": [call], "response_text": decision["answer"],
                        "event": event, "error": None, "budget_failed": False}
        _require(attempt == expected_attempt and row == expected_row,
                 "Initiative result differs from its actual direct reply, history, exposure or unchanged notes")
        args = {"scope": scope, "sequence": step, "day": current["day"], "user": current["user"]}
        expected_pending[action] = (scope, step, event_id, args, event, 1)
        expected_events[action] = (scope, step, event_id, {**args, "assistant": decision["answer"]}, event)
        history.append(event)

    _require({path.resolve() for path in root.glob("*/*/step-*/attempt-*/calls/call-*.json")} == expected_calls,
             "Source contains missing or extra model calls")
    _require(all(start + duration <= next_start + 0.01 for (start, duration), (next_start, _) in zip(timings, timings[1:])),
             "Initiative actual call order differs from its schedule")
    saved_events = {action: (scope, sequence, eid, json.loads(args), json.loads(payload))
                    for action, scope, sequence, eid, args, payload in rows(root / "conversations.sqlite",
                        "SELECT action_id,scope,sequence,event_id,arguments,payload FROM conversation_events")}
    saved_pending = {action: (scope, sequence, eid, json.loads(args), json.loads(payload), finished)
                     for action, scope, sequence, eid, args, payload, finished in rows(root / "pending.sqlite",
                         "SELECT action_id,scope,sequence,event_id,arguments,payload,finished FROM initiative_pending_turns")}
    _require(saved_events == expected_events and saved_pending == expected_pending,
             "Actual initiative archive or durable received/final turns differ")
    expected_states, expected_imports = {}, {}
    for case_id in CASE_IDS:
        origin = origins[case_id]
        for arm in ("notes", "archive"):
            scope = case_id + "/" + arm
            expected_states[scope] = origin["state"]
            expected_imports[scope] = (origin["state"], {"source_run": imported["source_run"], "case": case_id,
                                                       "state_through_event_id": origin["state_through_event_id"]})
    saved_states = {scope: json.loads(state) for scope, state in rows(root / "notes.sqlite", "SELECT scope,state FROM attribution_states")}
    saved_imports = {scope: (json.loads(state), json.loads(source)) for scope, state, source in
                     rows(root / "notes.sqlite", "SELECT scope,state,source FROM initiative_imports")}
    _require(saved_states == expected_states and saved_imports == expected_imports
             and not rows(root / "notes.sqlite", "SELECT action_id FROM attribution_actions"),
             "This source loader requires exactly eight unmodified imported note states and zero note actions")
    summary, progress = read(root / "summary.json"), read(root / "progress.json")
    _require(all(summary.get(key) == 96 for key in ("planned_turns", "finished_turns", "assigned_turns", "replies_returned", "calls"))
             and all(summary.get(key) == 0 for key in ("recall_attempts", "accepted_recalls", "review_attempts", "committed_reviews", "changed_notes", "budget_failed_turns"))
             and summary.get("errors") == [] and summary.get("source_unchanged") is True
             and summary.get("evidence_level") == ("mechanism_only" if mechanism_only else "luna_pilot")
             and summary.get("verified_luna_responses") == (0 if mechanism_only else 96)
             and summary.get("context_audit") == {
                 "max_bytes": max(item["actual_bytes"] for item in exposures), "over_cap": 0,
                 "calls_with_omission": sum(bool(item["omitted_ids"]) for item in exposures)}
             and progress == {"finished_turns": 96, "planned_turns": 96, "model_calls": 96},
             "Initiative completion summary does not describe this complete zero-action source")
    result = []
    for case_id in CASE_IDS:
        history, origin = histories[case_id, "archive"], origins[case_id]
        through = origin["state_through_event_id"]
        covered = next(index for index, event in enumerate(history) if event["id"] == through)
        result.append({"case": case_id, "source_arm": "archive", "history": deepcopy(history),
                       "state": deepcopy(origin["state"]), "archive_through_event_id": history[-1]["id"],
                       "note_state_through_event_id": through,
                       "state_lag_events": [event["id"] for event in history[covered + 1:]]})
    _require(all(path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest() == digest for path, digest in files.items()),
             "Source bytes changed while loading")
    return {"source_run": root.name,
            "source_files": {Path(os.path.relpath(path, root)).as_posix(): digest for path, digest in sorted(files.items())},
            "cases": result}
