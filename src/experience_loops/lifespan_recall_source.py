"""Read completed replay histories and verify their training receipts."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from .lifespan_tasks import calibration_outcome, calibration_task, style_direction, validate_work
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


def _read_json(path, digests, relative):
    data = path.joinpath(relative).read_bytes()
    digests[relative] = hashlib.sha256(data).hexdigest()
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in recall source {relative}")
    return value


def _database_digest(path):
    wal = path.with_name(f"{path.name}-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"Recall source database has uncheckpointed records: {path.name}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _check_training_call(row, mechanism_only, seen_provider_ids):
    calls = row.get("calls")
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        raise ValueError("A training row must carry exactly one recorded call")
    call = calls[0]
    response = call.get("response", {})
    if (call.get("status") != "succeeded" or not isinstance(response, dict)
            or response.get("decision") != row.get("decision")):
        raise ValueError("The recorded training response must match its completed decision")
    metadata = response.get("metadata", {})
    if not isinstance(metadata, dict):
        raise ValueError("The recorded training response must carry model metadata")
    if mechanism_only:
        if response.get("model") != "scripted" or metadata.get("behavioral_evidence") is not False:
            raise ValueError("Mechanism recall histories require explicitly scripted training")
        return
    provider_id = metadata.get("provider_receipt_id")
    if (response.get("model") != LUNA_MODEL_ID or metadata.get("reasoning_effort") != LUNA_REASONING_EFFORT
            or metadata.get("model_identity_verified") is not True or metadata.get("provider_receipt_verified") is not True
            or not isinstance(provider_id, str) or not provider_id.strip() or provider_id in seen_provider_ids):
        raise ValueError("A live training decision needs a distinct verified Luna low provider receipt")
    seen_provider_ids.add(provider_id)


def _training_receipt(row, episode_db, action_db, seed, cohort, lineage, generation):
    location = {"cohort": cohort, "arm": "training", "lineage": lineage, "generation": generation}
    if any(row.get(key) != value for key, value in location.items()) or row.get("error") is not None:
        raise ValueError("A training row must belong to its recorded location and have completed successfully")
    action_id = f"work/{cohort}/training/{lineage}/{generation}"
    receipt = row.get("receipt")
    decision = row.get("decision")
    if not isinstance(receipt, dict) or not isinstance(decision, dict):
        raise ValueError("Recall histories require committed training receipts")
    if decision.get("kind") != "tool" or decision.get("tool") != "commit_work":
        raise ValueError("The training decision must be a work action")

    family = "release" if generation <= 2 else "inventory"
    trial = (generation - 1) % 2 + 1
    task = calibration_task(seed, lineage, trial, family=family)
    work = validate_work(task, decision.get("arguments"))
    outcome = {"work_family": family, **calibration_outcome(seed, lineage, trial, work, family=family)}
    if (receipt.get("action_id") != action_id or receipt.get("work") != work or receipt.get("outcome") != outcome
            or any(receipt.get(key) != value for key, value in location.items())):
        raise ValueError("The training receipt must match its recorded action and calibrated outcome")

    episode = episode_db.execute(
        "SELECT episode_id, payload FROM episodes WHERE action_id=? AND cohort=? AND arm='training' "
        "AND lineage=? AND generation=?", (action_id, cohort, lineage, generation),
    ).fetchone()
    action = action_db.execute(
        "SELECT tool, arguments_json, status, result_json FROM action_receipts WHERE action_id=?", (action_id,),
    ).fetchone()
    if (episode is None or episode[0] != receipt.get("episode_id") or json.loads(episode[1]) != receipt
            or action is None or action[0] != "commit_work" or action[2] != "succeeded"
            or json.loads(action[1]) != work or json.loads(action[3] or "null") != receipt):
        raise ValueError("The training receipt must match both persistent work and action records")
    return receipt


def load_recall_source(source_dir, cohorts, *, mechanism_only=False):
    """Return verified histories indexed by cohort and lineage, plus input hashes."""
    if type(cohorts) is not int or cohorts < 1:
        raise ValueError("cohorts must be a positive integer")
    root = Path(source_dir).resolve()
    digests = {}
    manifest = _read_json(root, digests, "manifest.json")
    summary = _read_json(root, digests, "summary.json")
    model = "scripted" if mechanism_only else LUNA_MODEL_ID
    effort = None if mechanism_only else LUNA_REASONING_EFFORT
    if (manifest.get("task_version") not in ("grounded_habit_replay_v1", "grounded_habit_replay_v2")
            or manifest.get("model") != model or manifest.get("reasoning_effort") != effort
            or type(manifest.get("seed")) is not int or type(manifest.get("cohorts")) is not int
            or cohorts > manifest["cohorts"]):
        raise ValueError("Recall requires a matching completed habit replay source with enough cohorts")
    advantages = summary.get("experienced_advantages")
    if not isinstance(advantages, list) or any(
        not isinstance(row, dict) or type(row.get("cohort")) is not int or "workflows" not in row
        for row in advantages
    ):
        raise ValueError("Recall source summary must report its completed cohort advantages")
    reported = {row["cohort"]: row["workflows"] for row in advantages}
    if len(reported) != len(advantages):
        raise ValueError("Recall source summary must report each cohort only once")
    database_names = ("episodes.sqlite", "actions.sqlite")
    for name in database_names:
        digests[name] = _database_digest(root / name)

    histories = []
    seen_provider_ids = set()
    # Completed sources have no outstanding WAL. Immutable mode keeps even
    # SQLite's lock files and WAL sidecars out of the source directory.
    episodes_uri, actions_uri = (f"{(root / name).as_uri()}?mode=ro&immutable=1" for name in database_names)
    with closing(sqlite3.connect(episodes_uri, uri=True)) as episode_db, closing(
        sqlite3.connect(actions_uri, uri=True),
    ) as action_db:
        for cohort in range(cohorts):
            if cohort not in reported:
                raise ValueError(f"Recall source cohort {cohort} lacks complete training")
            pair, directions = [], []
            for lineage in (0, 1):
                history = []
                elapsed = Counter()
                for generation in range(1, 5):
                    relative = f"cohort-{cohort:03d}/training/lineage-{lineage}/round-{generation:03d}/result.json"
                    row = _read_json(root, digests, relative)
                    _check_training_call(row, mechanism_only, seen_provider_ids)
                    receipt = _training_receipt(row, episode_db, action_db, manifest["seed"] + cohort,
                                                cohort, lineage, generation)
                    elapsed[style_direction(receipt["work"]["style"])] += receipt["outcome"]["elapsed_minutes"]
                    history.append(receipt)
                directions.append(min(elapsed, key=elapsed.__getitem__))
                pair.append(history)
            if directions[0] == directions[1] or directions != reported[cohort]:
                raise ValueError(f"Recall source cohort {cohort} lacks the reported opposite workflow advantages")
            histories.append(pair)
    if any(_database_digest(root / name) != digests[name] for name in database_names):
        raise ValueError("A recall source database changed during verification")
    return histories, digests
