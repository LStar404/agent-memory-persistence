"""Source-integrity and chronology checks using scripted, actual persisted runs."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops.companion_consolidation import evaluate_consolidation
from experience_loops.companion_initiative_source import load_initiative_source
from experience_loops.companion_stance import evaluate_stance
from test_companion_consolidation import ConsolidationScript
from test_companion_stance import ReadingScript


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def hashes(root):
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("initiative-source")
    source = root / "stance"
    evaluate_stance(ReadingScript, source, mechanism_only=True)
    for name, fault in (("consolidation", None), ("keep", "keep_update"), ("failed-update", "invalid_update")):
        evaluate_consolidation(lambda: ConsolidationScript(fault=fault), root / name, source_dir=source,
                               legacy_factory=lambda: ConsolidationScript("legacy"), mechanism_only=True)
    return root


def copied_bundle(bundle, tmp_path):
    shutil.copytree(bundle / "stance", tmp_path / "stance")
    shutil.copytree(bundle / "consolidation", tmp_path / "consolidation")
    return tmp_path / "consolidation"


def test_loads_four_real_events_and_records_the_actual_one_event_state_lag_without_mutation(bundle):
    original = hashes(bundle)
    root = bundle / "consolidation"
    loaded = load_initiative_source(root, mechanism_only=True)
    assert len(loaded["cases"]) == 4
    assert any(name.startswith("../stance/") for name in loaded["source_files"])
    for name, digest in loaded["source_files"].items():
        dependency = (root / name).resolve()
        assert dependency.is_relative_to(bundle)
        assert hashlib.sha256(dependency.read_bytes()).hexdigest() == digest
    for case in loaded["cases"]:
        folder = root / case["case"] / "attributed"
        first, second = (read(folder / f"step-{step:03d}/result.json") for step in (0, 1))
        initial, update = (read(folder / f"review-{stage}/result.json") for stage in ("initial", "update"))
        assert case["history"] == [*initial["history"], first["event"], second["event"]]
        assert all(event["assistant"] is not None for event in case["history"])
        assert case["state"] == update["after"] == second["state"]
        assert case["state_through_event_id"] == first["event"]["id"]
        assert case["state_lag_events"] == [second["event"]["id"]]
    assert hashes(bundle) == original
    loaded["cases"][0]["state"]["notes"].clear()
    assert load_initiative_source(root, mechanism_only=True)["cases"][0]["state"]["notes"]


def test_valid_keep_advances_review_coverage_without_inventing_a_new_state_revision(bundle):
    loaded = load_initiative_source(bundle / "keep", mechanism_only=True)
    for case in loaded["cases"]:
        assert case["state"]["revision"] == 1
        assert case["state_through_event_id"] == case["history"][2]["id"]
        assert case["state_lag_events"] == [case["history"][3]["id"]]


def test_failed_update_retains_latest_successful_state_and_truthful_two_event_lag(bundle):
    loaded = load_initiative_source(bundle / "failed-update", mechanism_only=True)
    for case in loaded["cases"]:
        assert case["state"]["revision"] == 1
        assert case["state_through_event_id"] == case["history"][1]["id"]
        assert case["state_lag_events"] == [event["id"] for event in case["history"][2:]]


def test_scripted_history_cannot_be_claimed_as_a_live_source(bundle):
    with pytest.raises(ValueError, match="matching four-case"):
        load_initiative_source(bundle / "consolidation")


@pytest.mark.parametrize("fault", ["context", "database_event", "database_state", "extra_commit", "preface_import", "source_escape"])
def test_rejects_changed_actual_inputs_archives_commits_and_source_links(bundle, tmp_path, fault):
    root = copied_bundle(bundle, tmp_path)
    scope = "folded_sentence/attributed"
    if fault == "context":
        path = root / scope / "step-001/result.json"
        row = read(path)
        call_path = path.parent / "calls/call-0001.json"
        call = read(call_path)
        call["context"]["history"][0]["assistant"] = "Invented earlier reply"
        row["calls"] = [call]
        row["history"] = deepcopy(call["context"]["history"])
        write(call_path, call)
        write(path, row)
    elif fault == "database_event":
        with sqlite3.connect(root / "conversations.sqlite") as db:
            action, raw = db.execute("SELECT action_id,payload FROM conversation_events WHERE scope=? AND sequence=1", (scope,)).fetchone()
            event = json.loads(raw)
            event["assistant"] = "Invented final reply"
            db.execute("UPDATE conversation_events SET payload=? WHERE action_id=?", (json.dumps(event), action))
    elif fault == "database_state":
        with sqlite3.connect(root / "notes.sqlite") as db:
            state = json.loads(db.execute("SELECT state FROM attribution_states WHERE scope=?", (scope,)).fetchone()[0])
            state["revision"] += 1
            db.execute("UPDATE attribution_states SET state=? WHERE scope=?", (json.dumps(state), scope))
    elif fault == "extra_commit":
        with sqlite3.connect(root / "notes.sqlite") as db:
            args, receipt = db.execute("SELECT arguments,receipt FROM attribution_actions WHERE scope=? LIMIT 1", (scope,)).fetchone()
            db.execute("INSERT INTO attribution_actions VALUES(?,?,?,?)", ("unrecorded-extra-commit", scope, args, receipt))
    else:
        path = root / "source-data.json"
        data = read(path)
        if fault == "preface_import":
            data["cases"][0]["history"][0]["assistant"] = "Invented original appraisal"
        else:
            data["source_run"] = ".."
        write(path, data)
        manifest = read(root / "manifest.json")
        manifest["source_data_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        write(root / "manifest.json", manifest)
    with pytest.raises(ValueError):
        load_initiative_source(root, mechanism_only=True)
