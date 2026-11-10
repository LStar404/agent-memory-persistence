"""Independent-audit regression tests using explicitly scripted source stubs."""

from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops import companion_initiative as initiative
from test_companion_initiative import InitiativeScript, source_entry


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def hashes(directory):
    return {path.relative_to(directory).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in directory.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def auditor():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        yield importlib.import_module("audit_companion_initiative")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("initiative-audit")
    source_dir = root / "scripted-source"
    source_dir.mkdir()
    marker = source_dir / "mechanism-source.txt"
    marker.write_text("机制测试专用：不是可认证的真实模型来源。", encoding="utf-8")
    source = {"source_run": source_dir.name,
              "source_files": {marker.name: hashlib.sha256(marker.read_bytes()).hexdigest()},
              "cases": [source_entry(case["id"]) for case in initiative.initiative_cases()]}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(initiative, "load_initiative_source", lambda *args, **kwargs: deepcopy(source))
        for name, mode in (("valid", "chain"), ("missing-final", "write_then_fail")):
            summary = initiative.evaluate_initiative(lambda: InitiativeScript(mode), root / name,
                                                     source_dir=source_dir, mechanism_only=True)
            assert summary["finished_turns"] == 96
    return root


def test_independent_audit_accepts_valid_scripted_history_without_rewriting_artifacts(bundle, auditor):
    run = bundle / "valid"
    original = hashes(bundle)
    report = auditor.audit(run, source_dir=bundle / "scripted-source", write_report=False)
    assert report["integrity_passed"] is True, report["failures"]
    assert report["passed"] is True
    assert report["provider_provenance_complete"] is False
    assert report["source_is_mechanism_stub"] is True
    assert report["full_turn_schedule_completed"] is True
    assert report["model_calls"] == 192
    assert report["counts"]["usage"]["unknown_usage_calls"] == 0
    assert hashes(bundle) == original


def test_recorded_model_errors_and_unknown_usage_remain_valid_mechanism_evidence(bundle, auditor):
    run = bundle / "missing-final"
    report = auditor.audit(run, source_dir=bundle / "scripted-source", write_report=False)
    assert report["integrity_passed"] is True, report["failures"]
    assert report["passed"] is True
    assert report["provider_provenance_complete"] is False
    assert report["model_calls"] == 160
    assert report["counts"]["usage"]["unknown_usage_calls"] == 64
    assert report["counts"]["usage"]["total_input_tokens"] is None
    assert report["counts"]["usage"]["total_output_tokens"] is None
    assert read(run / "summary.json")["committed_reviews"] == 64


@pytest.mark.parametrize("tamper", ["raw_call", "synchronized_visible_history", "database_state"])
def test_independent_audit_rejects_changed_calls_exposure_and_persistent_state(bundle, auditor, tmp_path, tamper):
    run = tmp_path / "tampered"
    shutil.copytree(bundle / "valid", run)
    if tamper == "database_state":
        with sqlite3.connect(run / "notes.sqlite") as db:
            scope, encoded = db.execute("SELECT scope,state FROM attribution_states ORDER BY scope LIMIT 1").fetchone()
            state = json.loads(encoded)
            state["revision"] += 1
            db.execute("UPDATE attribution_states SET state=? WHERE scope=?", (json.dumps(state, ensure_ascii=False), scope))
    else:
        turn = run / "folded_sentence/archive/step-001"
        raw_path = turn / "attempt-000/calls/call-0001.json"
        call = read(raw_path)
        if tamper == "raw_call":
            call["context"]["unrecorded_hint"] = "请沿用已经撤销的结论。"
            write(raw_path, call)
        else:
            # Alter the displayed utterance in every call/result copy with the
            # same UTF-8 length. Earlier real replies and SQLite remain intact.
            event = call["context"]["history"][-1]
            assert event["assistant"].startswith("实际回复")
            event["assistant"] = "伪" + event["assistant"][1:]
            write(raw_path, call)
            attempt_path = turn / "attempt-000/result.json"
            attempt = read(attempt_path)
            attempt["calls"] = [call]
            write(attempt_path, attempt)
            row = read(turn / "result.json")
            row["attempts"][0] = attempt
            row["calls"][0] = call
            next(item for item in row["history"] if item["id"] == event["id"])["assistant"] = event["assistant"]
            write(turn / "result.json", row)
    report = auditor.audit(run, source_dir=bundle / "scripted-source", write_report=False)
    assert report["integrity_passed"] is False
    assert report["passed"] is False
    assert report["failures"]
