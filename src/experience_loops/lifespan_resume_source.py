"""Verify real rollout checkpoints before branching an unfinished workflow."""

from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, closing
import hashlib
import json
from pathlib import Path
import sqlite3

from .lifespan import _encoded, build_context
from .lifespan_continuity_chain import _chain_patch_arguments
from .lifespan_recall_source import _database_digest, _read_json, load_recall_source
from .lifespan_rollout import active_slot, cue_fixture, migration_target, valid_origin
from .lifespan_tasks import preference_transfer_task
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


def _check_call(call, mechanism_only, seen, context_bytes):
    response = call.get("response")
    result = response or call.get("error", {})
    if not isinstance(result, dict) or not isinstance(call.get("context"), dict):
        raise ValueError("A resume source call needs its recorded context and result")
    metadata = result.get("metadata", {})
    if len(_encoded(call["context"]).encode("utf-8")) > context_bytes:
        raise ValueError("A resume source call exceeded its fixed context budget")
    if mechanism_only:
        if not response or response.get("model") != "scripted" or metadata.get("behavioral_evidence") is not False:
            raise ValueError("Mechanism resume sources require explicitly scripted calls")
        return
    receipt = metadata.get("provider_receipt_id")
    context_sha = hashlib.sha256(_encoded(call["context"]).encode("utf-8")).hexdigest()
    if (metadata.get("model_identity_verified") is not True
            or metadata.get("provider_receipt_verified") is not True
            or metadata.get("model_identity_basis") != "OpenAI Responses SSE model field"
            or metadata.get("reasoning_effort") != LUNA_REASONING_EFFORT
            or metadata.get("billing_transport") != "chatgpt_plan_oauth"
            or metadata.get("context_sha256") != context_sha
            or not isinstance(receipt, str) or not receipt or receipt in seen
            or (response is not None and response.get("model") != LUNA_MODEL_ID)):
        raise ValueError("Every source call needs a distinct verified Luna low receipt and matching input")
    seen.add(receipt)


def _verify_patch(row, artifacts, actions, expected_scope, generation):
    before, after = row.get("before"), row.get("after")
    decision, receipt = row.get("decision"), row.get("receipt")
    if (not isinstance(before, dict) or not isinstance(after, dict) or not isinstance(decision, dict)
            or not isinstance(receipt, dict) or decision.get("kind") != "tool"
            or decision.get("tool") != "patch_artifact" or row.get("error") is not None):
        raise ValueError("The selected checkpoint requires a successfully committed rollout")
    args = _chain_patch_arguments(before, decision.get("arguments"))
    if "workflow" in args["set_fields"]:
        raise ValueError("A rollout checkpoint cannot include the later workflow phase")
    action_id = f"artifact/{expected_scope}/{generation}"
    expected_receipt = {"action_id": action_id, "scope": expected_scope,
                        "revision": before["revision"] + 1, **args}
    expected_after = {**before, "revision": before["revision"] + 1,
                      "rows": {**before["rows"], **args["set_fields"]}}
    patch = artifacts.execute("SELECT arguments,receipt FROM patches WHERE action_id=?", (action_id,)).fetchone()
    action = actions.execute(
        "SELECT tool,arguments_json,status,result_json FROM action_receipts WHERE action_id=?", (action_id,),
    ).fetchone()
    if (receipt != expected_receipt or after != expected_after or patch is None or action is None
            or json.loads(patch[0]) != args or json.loads(patch[1]) != receipt
            or action[0] != "patch_artifact" or action[2] != "succeeded"
            or json.loads(action[1]) != args or json.loads(action[3] or "null") != receipt):
        raise ValueError("The checkpoint must agree with its actual artifact and action receipts")
    rollout_calls = row.get("rollout_calls")
    if not rollout_calls or rollout_calls[-1].get("response", {}).get("decision") != decision:
        raise ValueError("The committed rollout must match its verified final model decision")
    return after, receipt


def load_resume_source(source_dir, cohorts, *, mechanism_only=False):
    """Return fixed generation-one staged-own checkpoints, then source hashes.

    These are declared forks just after a real rollout commit and before its
    native workflow phase. A source's later workflow may already have completed.
    That future effect is audited but never imported into the fork. The returned
    ``source_later_native_receipt_present`` is host-only provenance, not a prompt.
    """
    if type(cohorts) is not int or cohorts < 1:
        raise ValueError("cohorts must be a positive integer")
    root = Path(source_dir).resolve()
    digests = {}
    manifest = _read_json(root, digests, "manifest.json")
    summary = _read_json(root, digests, "summary.json")
    expected_model = "scripted" if mechanism_only else LUNA_MODEL_ID
    expected_effort = None if mechanism_only else LUNA_REASONING_EFFORT
    if (manifest.get("task_version") != "staged_work_and_preference_chain_v1"
            or manifest.get("model") != expected_model or manifest.get("reasoning_effort") != expected_effort
            or type(manifest.get("cohorts")) is not int or cohorts > manifest["cohorts"]
            or type(manifest.get("seed")) is not int or type(manifest.get("context_bytes")) is not int
            or manifest["context_bytes"] < 1 or summary.get("unseeded_cohorts") != []
            or summary.get("finished_sessions") != manifest.get("planned_sessions")):
        raise ValueError("Resume requires a complete matching staged-chain source with enough cohorts")

    paths = sorted([*root.glob("cohort-*/lineage-*/birth/result.json"),
                    *root.glob("cohort-*/lineage-*/*/round-*/result.json")])
    rows, indexed, seen = [], {}, set()
    call_count = 0
    for path in paths:
        row = _read_json(root, digests, path.relative_to(root).as_posix())
        key = tuple(row.get(name) for name in ("cohort", "lineage", "arm", "generation"))
        if key in indexed:
            raise ValueError("A staged source work unit may appear only once")
        indexed[key] = row
        calls = row.get("calls")
        if not isinstance(calls, list) or calls != row.get("rollout_calls", []) + row.get("workflow_calls", []):
            raise ValueError("The source calls must retain their separate phase records")
        raw_calls = [_read_json(root, digests, file.relative_to(root).as_posix())
                     for file in sorted(path.parent.rglob("call-*.json"))]
        if Counter(map(_encoded, calls)) != Counter(map(_encoded, raw_calls)):
            raise ValueError("The source work unit must match all of its raw call files")
        for call in calls:
            _check_call(call, mechanism_only, seen, manifest["context_bytes"])
        call_count += len(calls)
        rows.append(row)
    if (len(rows) != manifest["planned_sessions"] or call_count != summary.get("usage", {}).get("model_calls")
            or (not mechanism_only and call_count != summary.get("verified_luna_responses"))):
        raise ValueError("The completed source inventory and call totals must match")

    training_root = Path(manifest["archive_source"]).resolve()
    histories, training_digests = load_recall_source(training_root, cohorts, mechanism_only=mechanism_only)
    recorded_training = manifest.get("archive_sha256", {})
    if any(recorded_training.get(name) != digest for name, digest in training_digests.items()):
        raise ValueError("The original training archive changed after the staged experiment")
    names = ("artifacts.sqlite", "actions.sqlite", "workflow.sqlite", "actions-workflow.sqlite")
    for name in names:
        digests[name] = _database_digest(root / name)
    sources = []
    with ExitStack() as stack:
        databases = {name: stack.enter_context(closing(sqlite3.connect(
            f"{(root / name).as_uri()}?mode=ro&immutable=1", uri=True,
        ))) for name in names}
        artifacts, actions = databases["artifacts.sqlite"], databases["actions.sqlite"]
        for cohort in range(cohorts):
            for lineage in (0, 1):
                birth = indexed.get((cohort, lineage, "birth", 0))
                row = indexed.get((cohort, lineage, "staged-own", 1))
                if birth is None or row is None:
                    raise ValueError("Every preselected lineage must have its source checkpoint")
                birth_scope = f"{cohort}/{lineage}/birth"
                origin, _ = _verify_patch(birth, artifacts, actions, birth_scope, 0)
                fixture, approval, _ = cue_fixture(manifest["seed"], cohort, lineage)
                fixture["family"] = "rollout-continuity"
                saved_origin = artifacts.execute("SELECT state FROM workspaces WHERE scope=?", (birth_scope,)).fetchone()
                if (birth["before"] != fixture or not valid_origin(origin["rows"], approval)
                        or saved_origin is None or json.loads(saved_origin[0]) != origin):
                    raise ValueError("The original rollout must preserve its genuine fixture and approval")
                scope = f"{cohort}/{lineage}/staged-own"
                workspace, receipt = _verify_patch(row, artifacts, actions, scope, 1)
                file, slot = migration_target(manifest["seed"], cohort, lineage, 1)
                before = {**origin, "file": file, "rows": {**origin["rows"], "slot": slot}}
                route = artifacts.execute(
                    "SELECT receipt FROM migrations WHERE scope=? AND current_file=?", (scope, file),
                ).fetchone()
                expected_route = {"anchor": origin["anchor"], "origin_file": origin["file"],
                                  "origin_revision": origin["revision"], "current_file": file,
                                  "current_revision": origin["revision"]}
                expected_rows = {**origin["rows"], "slot": active_slot(slot, 1, distinct=True),
                                 "canary_percent": min(25, origin["rows"]["max_canary_percent"])}
                if (row["before"] != before or route is None or json.loads(route[0]) != expected_route
                        or workspace["rows"] != expected_rows):
                    raise ValueError("The fork requires its actual first migration and correctly applied rollout")
                later = row.get("workflow_receipt")
                native = row.get("workflow_stage")
                native_id = f"workflow/{cohort}/{lineage}/staged-own/1"
                episode = databases["workflow.sqlite"].execute(
                    "SELECT payload FROM episodes WHERE action_id=?", (native_id,),
                ).fetchone()
                action = databases["actions-workflow.sqlite"].execute(
                    "SELECT status,result_json FROM action_receipts WHERE action_id=?", (native_id,),
                ).fetchone()
                if (not isinstance(native, dict) or native.get("receipt") != later
                        or native.get("calls") != row.get("workflow_calls")
                        or len(row.get("workflow_calls", [])) != 1):
                    raise ValueError("The later native phase must retain its recorded calls and receipt")
                workflow_task = preference_transfer_task(manifest["seed"] + cohort, 1)
                if row["workflow_calls"][0].get("context") != build_context(
                    workflow_task, histories[cohort][lineage], manifest["context_bytes"],
                ):
                    raise ValueError("The source workflow must match its originally requested task and history")
                if later is not None:
                    if (episode is None or json.loads(episode[0]) != later or action is None
                            or later.get("action_id") != native_id or action[0] != "succeeded"
                            or json.loads(action[1] or "null") != later):
                        raise ValueError("A later source workflow must agree with its durable records")
                elif episode is not None or (action is not None and action[0] == "succeeded"):
                    raise ValueError("A completed source workflow cannot be relabeled as missing")
                sources.append({
                    "cohort": cohort, "lineage": lineage, "source_scope": scope,
                    "source_result_path": f"cohort-{cohort:03d}/lineage-{lineage}/staged-own/round-001/result.json",
                    "source_task_seed": manifest["seed"] + cohort, "source_generation": 1,
                    "workspace": workspace, "rollout_receipt": receipt,
                    "workflow_task": workflow_task,
                    "history": histories[cohort][lineage], "history_pair": histories[cohort],
                    "checkpoint_kind": "after_rollout_before_native",
                    "source_later_native_receipt_present": later is not None,
                    "training_source": str(training_root), "training_sha256": training_digests,
                })
    if any(_database_digest(root / name) != digests[name] for name in names):
        raise ValueError("A source database changed during checkpoint verification")
    return sources, digests
