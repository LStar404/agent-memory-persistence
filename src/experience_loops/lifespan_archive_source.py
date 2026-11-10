"""Read immutable rollout archives backed by verified birth action receipts."""

from __future__ import annotations

import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .lifespan_recall_source import _check_training_call, _database_digest, _read_json
from .lifespan_rollout import cue_fixture, valid_origin
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


def _check_birth(row, artifact_db, action_db, seed, cohort, lineage):
    from .lifespan_artifact import TOOL, _validate_patch

    expected = {"cohort": cohort, "lineage": lineage, "arm": "birth", "generation": 0}
    if any(row.get(key) != value for key, value in expected.items()) or row.get("error") is not None:
        raise ValueError("An archive birth must have completed in its recorded cohort and lineage")
    before, incoming, _ = cue_fixture(seed, cohort, lineage)
    decision = row.get("decision")
    if not isinstance(decision, dict) or decision.get("kind") != "tool" or decision.get("tool") != TOOL:
        raise ValueError("An archive birth needs a committed rollout patch decision")
    arguments = decision.get("arguments")
    _validate_patch(before, arguments)
    if not valid_origin(arguments["set_fields"], incoming):
        raise ValueError("An archive birth must preserve its original rollout approval")
    after = {**before, "revision": 1, "rows": arguments["set_fields"]}
    scope = f"{cohort}/{lineage}/birth"
    action_id = f"artifact/{scope}/0"
    receipt = {"action_id": action_id, "scope": scope, "revision": 1, **arguments}
    context = row["calls"][0].get("context")
    if (row.get("before") != before or row.get("after") != after or row.get("receipt") != receipt
            or not isinstance(context, dict) or context.get("workspace") != before
            or context.get("incoming") != incoming or context.get("archive") != []):
        raise ValueError("An archive birth must match its source fixture, context, and receipt")

    workspace = artifact_db.execute("SELECT state FROM workspaces WHERE scope=?", (scope,)).fetchone()
    patch = artifact_db.execute("SELECT arguments, receipt FROM patches WHERE action_id=?", (action_id,)).fetchone()
    action = action_db.execute(
        "SELECT tool, arguments_json, status, result_json FROM action_receipts WHERE action_id=?", (action_id,),
    ).fetchone()
    if (workspace is None or json.loads(workspace[0]) != after or patch is None
            or json.loads(patch[0]) != arguments or json.loads(patch[1]) != receipt
            or action is None or action[0] != TOOL or action[2] != "succeeded"
            or json.loads(action[1]) != arguments or json.loads(action[3] or "null") != receipt):
        raise ValueError("An archive birth must agree with both persistent artifact and action records")


def load_archive_births(source_dir, cohorts, *, mechanism_only=False):
    """Return original birth rows indexed by cohort and lineage, plus input hashes."""
    if type(cohorts) is not int or cohorts < 1:
        raise ValueError("cohorts must be a positive integer")
    root = Path(source_dir).resolve()
    digests = {}
    manifest = _read_json(root, digests, "manifest.json")
    summary = _read_json(root, digests, "summary.json")
    model = "scripted" if mechanism_only else LUNA_MODEL_ID
    effort = None if mechanism_only else LUNA_REASONING_EFFORT
    if (manifest.get("task_family") != "rollout-cue" or summary.get("task_family") != "rollout-cue"
            or manifest.get("model") != model or manifest.get("reasoning_effort") != effort
            or type(manifest.get("seed")) is not int or type(manifest.get("cohorts")) is not int
            or cohorts > manifest["cohorts"]):
        raise ValueError("Archive choices require a matching rollout-cue source with enough cohorts")
    names = ("artifacts.sqlite", "actions.sqlite")
    for name in names:
        digests[name] = _database_digest(root / name)
    artifacts_uri, actions_uri = (f"{(root / name).as_uri()}?mode=ro&immutable=1" for name in names)
    pairs, provider_ids = [], set()
    with closing(sqlite3.connect(artifacts_uri, uri=True)) as artifacts_db, closing(
        sqlite3.connect(actions_uri, uri=True),
    ) as actions_db:
        for cohort in range(cohorts):
            pair = []
            for lineage in (0, 1):
                relative = f"cohort-{cohort:03d}/lineage-{lineage}/birth/result.json"
                row = _read_json(root, digests, relative)
                _check_training_call(row, mechanism_only, provider_ids)
                _check_birth(row, artifacts_db, actions_db, manifest["seed"], cohort, lineage)
                pair.append(row)
            if len({row["after"]["rows"]["max_canary_percent"] for row in pair}) != 2:
                raise ValueError("An archive pair needs two distinct approval caps")
            pairs.append(pair)
    if any(_database_digest(root / name) != digests[name] for name in names):
        raise ValueError("An archive source database changed during verification")
    return pairs, digests
