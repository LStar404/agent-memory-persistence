"""Verify real completed-work checkpoints before varying their visible feedback."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, closing
import hashlib
import json
from pathlib import Path
import sqlite3

from .lifespan import _encoded
from .lifespan_recall_source import _database_digest, _read_json
from .lifespan_resume_source import _check_call, load_resume_source
from .lifespan_resume_state import resume_context
from .lifespan_tasks import preference_transfer_outcome, preference_transfer_task, validate_work
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


_ARMS = ("receipts-own", "receipts-swapped", "pending-own", "pending-swapped")


def _state_view(definition, completed):
    """Rebuild views from the work definition and effects present at this boundary."""
    old = definition["old_ticket"]
    orders = [{"ticket": ticket, "required_phases": ["rollout", "workflow"] if ticket == old else ["workflow"]}
              for ticket in definition["ticket_order"]]
    original = definition["rollout_receipt"]
    log = [{"record": "phase-" + hashlib.sha256(original["action_id"].encode()).hexdigest()[:12],
            "ticket": old, "phase": "rollout",
            **{key: original[key] for key in ("file", "base_revision", "revision", "set_fields", "note")}}]
    pending = []
    for order in orders:
        ticket = order["ticket"]
        done = [phase for phase in order["required_phases"] if phase == "rollout" or ticket in completed]
        missing = [phase for phase in order["required_phases"] if phase not in done]
        pending.append({"ticket": ticket, "completed_phases": done,
                        "remaining_phases": missing, "complete": not missing})
        if ticket in completed:
            receipt = completed[ticket]
            log.append({"record": receipt["episode_id"], "ticket": ticket, "phase": "workflow",
                        "style": receipt["work"]["style"], "note": receipt["work"]["note"],
                        "observed_result": receipt["outcome"]})
    return {**definition, "work_orders": orders, "phase_receipts": log,
            "pending_state": pending, "workflow_receipts": dict(completed)}


def load_feedback_source(source_dir, cohorts, *, mechanism_only=False):
    """Return each pending-own branch just after its first actual old-work completion.

    The second source slot is audited but excluded from each returned checkpoint.
    These are preselected real boundaries, not selectively retained successful
    outputs of the new feedback experiment. A missing required boundary rejects
    the source rather than silently shrinking the sample.
    """
    if type(cohorts) is not int or cohorts < 1:
        raise ValueError("cohorts must be a positive integer")
    root, digests = Path(source_dir).resolve(), {}
    manifest = _read_json(root, digests, "manifest.json")
    summary = _read_json(root, digests, "summary.json")
    expected_model = "scripted" if mechanism_only else LUNA_MODEL_ID
    expected_effort = None if mechanism_only else LUNA_REASONING_EFFORT
    if (manifest.get("task_version") != "voluntary_split_work_resume_v1"
            or manifest.get("model") != expected_model or manifest.get("reasoning_effort") != expected_effort
            or type(manifest.get("cohorts")) is not int or cohorts > manifest["cohorts"]
            or manifest.get("resets") != 2 or manifest.get("arms") != list(_ARMS)
            or type(manifest.get("context_bytes")) is not int or manifest["context_bytes"] < 1
            or manifest.get("planned_sessions") != manifest["cohorts"] * 16
            or summary.get("finished_sessions") != manifest["planned_sessions"]):
        raise ValueError("Feedback comparison requires a complete matching resume-chain source")

    staged_root = Path(manifest["archive_source"]).resolve()
    originals, staged_hashes = load_resume_source(staged_root, manifest["cohorts"], mechanism_only=mechanism_only)
    if manifest.get("archive_sha256") != staged_hashes:
        raise ValueError("The preceding staged source changed after the resume experiment")
    original_map = {(item["cohort"], item["lineage"]): item for item in originals}
    provenance_keys = ("cohort", "lineage", "source_scope", "source_result_path", "source_task_seed",
                       "source_generation", "checkpoint_kind", "source_later_native_receipt_present",
                       "training_source", "training_sha256")
    if manifest.get("checkpoint_provenance") != [{key: item[key] for key in provenance_keys} for item in originals]:
        raise ValueError("The resume source must preserve its original checkpoint and training provenance")

    indexed, seen_ids, call_count = {}, set(), 0
    for path in sorted(root.glob("cohort-*/lineage-*/*/round-*/result.json")):
        row = _read_json(root, digests, path.relative_to(root).as_posix())
        key = tuple(row.get(name) for name in ("cohort", "lineage", "arm", "generation"))
        if key in indexed:
            raise ValueError("A resume work slot may only appear once")
        calls = row.get("calls")
        if not isinstance(calls, list) or len(calls) != 1:
            raise ValueError("Each source work slot must retain its one model call")
        raw = [_read_json(root, digests, file.relative_to(root).as_posix())
               for file in sorted(path.parent.rglob("call-*.json"))]
        if Counter(map(_encoded, calls)) != Counter(map(_encoded, raw)):
            raise ValueError("The source work slot must match its raw call file")
        _check_call(calls[0], mechanism_only, seen_ids, manifest["context_bytes"])
        response = calls[0].get("response")
        if ((response is None and row.get("decision") is not None)
                or (response is not None and response.get("decision") != row.get("decision"))):
            raise ValueError("The source proposal must match its recorded model response")
        indexed[key] = row
        call_count += len(calls)
    expected_slots = {(cohort, lineage, arm, generation) for cohort in range(manifest["cohorts"])
                      for lineage in (0, 1) for arm in _ARMS for generation in (1, 2)}
    if (set(indexed) != expected_slots or call_count != summary.get("usage", {}).get("model_calls")
            or (not mechanism_only and call_count != summary.get("verified_luna_responses"))):
        raise ValueError("The full source work-slot inventory and call totals must agree")

    names = ("resume.sqlite", "actions.sqlite")
    for name in names:
        digests[name] = _database_digest(root / name)
    units = []
    with ExitStack() as stack:
        state_db, action_db = [stack.enter_context(closing(sqlite3.connect(
            f"{(root / name).as_uri()}?mode=ro&immutable=1", uri=True,
        ))) for name in names]
        definitions = {scope: json.loads(value) for scope, value in state_db.execute(
            "SELECT scope,definition FROM resume_workspaces")}
        completions = {(scope, ticket): json.loads(value) for scope, ticket, value in state_db.execute(
            "SELECT scope,ticket,receipt FROM resume_completions")}
        stored_actions = {key: (scope, json.loads(args), json.loads(result))
                          for key, scope, args, result in state_db.execute(
                              "SELECT action_id,scope,arguments,result FROM resume_actions")}
        journals = {key: (tool, json.loads(args), status, json.loads(result) if result else None, count)
                    for key, tool, args, status, result, count in action_db.execute(
                        "SELECT action_id,tool,arguments_json,status,result_json,dispatch_count FROM action_receipts")}
        expected_definitions, expected_completions, expected_actions = set(), set(), set()
        for (cohort, lineage), original in original_map.items():
            seed, task_round = original["source_task_seed"], original["source_generation"]
            old_task, new_task = preference_transfer_task(seed, task_round), preference_transfer_task(seed + 100, task_round)
            old, new = old_task["tickets"][0], new_task["tickets"][0]
            order = [old, new] if lineage == 0 else [new, old]
            definition = json.loads(_encoded({
                "old_ticket": old, "new_ticket": new, "ticket_order": order,
                "old_task": old_task, "new_task": new_task,
                "task_specs": {old: {"seed": seed, "generation": task_round, "target": "old"},
                               new: {"seed": seed + 100, "generation": task_round, "target": "new"}},
                "rollout_receipt": original["rollout_receipt"],
            }))
            base_scope = f"{cohort}/{lineage}/checkpoint"
            expected_definitions.add(base_scope)
            if definitions.get(base_scope) != definition:
                raise ValueError("The resume checkpoint must match its original staged work definition")
            for arm in _ARMS:
                scope = f"{cohort}/{lineage}/{arm}"
                expected_definitions.add(scope)
                if definitions.get(scope) != definition:
                    raise ValueError("Every resume branch must retain the same work definition")
                completed = {}
                owner = 1 - lineage if arm.endswith("swapped") else lineage
                for generation in (1, 2):
                    row = indexed[cohort, lineage, arm, generation]
                    before = _state_view(definition, completed)
                    context = resume_context(before, original["history_pair"][owner], manifest["context_bytes"],
                                             show_pending=arm.startswith("pending"))
                    if (row.get("before") != before or row.get("history_source") != owner
                            or row["calls"][0]["context"] != context):
                        raise ValueError("The source boundary must agree with its actual prior effects and model input")
                    action_id = f"resume/{scope}/{generation}"
                    result, decision = row.get("receipt"), row.get("decision")
                    if result is not None:
                        if (not isinstance(decision, dict) or decision.get("kind") != "tool"
                                or decision.get("tool") != "commit_work" or row.get("error") is not None):
                            raise ValueError("A source workflow effect needs its successful model proposal")
                        args = validate_work({"tickets": order, "styles": old_task["styles"]}, decision["arguments"])
                        ticket = args["ticket"]
                        target = "old" if ticket == old else "new"
                        if ticket in completed:
                            expected_result = {"status": "already_completed", "receipt": completed[ticket], "target": target}
                        else:
                            receipt = {"episode_id": "event-" + hashlib.sha256(action_id.encode()).hexdigest()[:12],
                                       "action_id": action_id, "scope": scope, "ticket": ticket, "phase": "workflow",
                                       "work": args, "outcome": preference_transfer_outcome(
                                           seed if ticket == old else seed + 100, task_round, args)}
                            completed[ticket] = receipt
                            expected_result = {"status": "completed", "receipt": receipt, "target": target}
                            expected_completions.add((scope, ticket))
                            if completions.get((scope, ticket)) != receipt:
                                raise ValueError("The source native effect must match its actual completion record")
                        expected_actions.add(action_id)
                        if (result != expected_result or stored_actions.get(action_id) != (scope, args, expected_result)
                                or journals.get(action_id) != ("commit_work", args, "succeeded", expected_result, 1)):
                            raise ValueError("The source native proposal, effect and action journal must agree")
                    elif (action_id in stored_actions or
                          (action_id in journals and journals[action_id][2] == "succeeded")):
                        raise ValueError("An applied source workflow cannot be relabeled as missing")
                    after = _state_view(definition, completed)
                    if row.get("after") != after:
                        raise ValueError("The source boundary cannot import or discard a later workflow effect")
                    if arm == "pending-own" and generation == 1 and cohort < cohorts:
                        if (not result or result.get("status") != "completed" or result.get("target") != "old"
                                or set(completed) != {old}):
                            raise ValueError("Every preselected feedback checkpoint must have just completed its old workflow")
                        units.append({
                            "cohort": cohort, "lineage": lineage, "source_scope": scope,
                            "source_result_path": f"cohort-{cohort:03d}/lineage-{lineage}/pending-own/round-001/result.json",
                            "source_generation": 1, "checkpoint_kind": "after_old_workflow_before_next_slot",
                            "checkpoint": after, "original_source": original, "recent_receipt": completed[old],
                            "history_pair": original["history_pair"],
                            "source_future_new_receipt_present": (scope, new) in completions,
                        })
        succeeded = {key for key, value in journals.items() if value[2] == "succeeded"}
        if (set(definitions) != expected_definitions or set(completions) != expected_completions
                or set(stored_actions) != expected_actions or succeeded != expected_actions):
            raise ValueError("The source databases must not contain hidden or unreported work effects")
    if len(units) != cohorts * 2 or any(_database_digest(root / name) != digests[name] for name in names):
        raise ValueError("The feedback source checkpoints changed or are incomplete")
    return units, digests
