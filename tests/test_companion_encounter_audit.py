"""Independent encounter audit accepts actual scripted logs and rejects tampering."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops import companion_encounter as study
from test_companion_encounter import EncounterScript

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_companion_encounter.py"
SPEC = importlib.util.spec_from_file_location("encounter_audit_under_test", SCRIPT)
auditor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(auditor)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("encounter-audit")
    # Use the real prespecified materials; actor replies remain explicit scripts.
    for mode in ("normal", "unknown", "tool", "long", "budget"):
        study.evaluate_encounter(lambda mode=mode: EncounterScript(mode), root / mode,
            mechanism_only=True, context_bytes=1 if mode == "budget" else 4096)
    return root


def clone(bundle, tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(bundle / "normal", root)
    return root


def test_all_actual_scripted_positions_views_and_database_are_independently_verified(bundle):
    report = auditor.audit(bundle / "normal", write_report=False)
    assert report["passed"] and report["integrity_passed"] and not report["failures"]
    assert report["positions"] == report["calls"] == 36 and report["complete_first_triplets"] == 4
    assert report["source_is_mechanism_stub"] and report["provider_provenance_complete"] is False
    assert report["counts"]["replies"] == 36 and report["counts"]["usage"]["scripted_calls"] == 36


@pytest.mark.parametrize("mode,missing,calls,budget", [("unknown", 4, 36, 0), ("tool", 36, 36, 0),
                                                     ("long", 16, 20, 16), ("budget", 36, 0, 36)])
def test_unknown_tools_and_overflow_remain_valid_missing_positions(bundle, mode, missing, calls, budget):
    report = auditor.audit(bundle / mode, write_report=False)
    assert report["integrity_passed"] and report["passed"] and report["retained_all_positions"]
    assert report["positions"] == 36 and report["calls"] == calls
    assert report["counts"]["missing_replies"] == missing and report["counts"]["budget_failures"] == budget
    if mode == "unknown":
        assert report["counts"]["usage"]["unknown_usage_calls"] == 4
        assert report["counts"]["usage"]["total_input_tokens"] is None
        episode = auditor.read(bundle / mode / "c01/episode/slot-000/result.json")
        materials = auditor.read(bundle / mode / "c01/materials/slot-000/result.json")
        assert episode["memory"][0]["assistant"] is None and "assistant" not in materials["memory"][0]
    if mode in ("long", "budget"):
        assert report["complete_first_triplets"] == 0


def test_synchronized_other_branch_history_is_not_accepted_as_actual_own_history(bundle, tmp_path):
    root = clone(bundle, tmp_path)
    path = root / "c01/episode/slot-001/result.json"
    row = auditor.read(path)
    other = auditor.read(root / "c01/materials/slot-000/result.json")["event"]
    row["history"][1] = deepcopy(other)
    row["context"]["history"][1] = deepcopy(other)
    row["calls"][0]["context"]["history"][1] = deepcopy(other)
    write(path.parent / "calls/call-0001.json", row["calls"][0])
    write(path, row)
    report = auditor.audit(root, write_report=False)
    assert not report["integrity_passed"]
    assert {f["category"] for f in report["failures"]} >= {"exact_working_context", "branch_exact_exposure"}


def test_omission_cannot_be_replaced_by_null_even_when_raw_row_and_preflight_agree(bundle, tmp_path):
    root = clone(bundle, tmp_path)
    path = root / "c01/materials/slot-000/result.json"
    row = auditor.read(path)
    for memory in (row["memory"], row["context"]["memory"], row["calls"][0]["context"]["memory"]):
        memory[0]["assistant"] = None
    write(path.parent / "calls/call-0001.json", row["calls"][0]); write(path, row)
    preflight = auditor.read(root / "initial-inputs.json")
    preflight["c01/materials"]["context"] = deepcopy(row["context"])
    preflight["c01/materials"]["sha256"] = auditor.digest(row["context"])
    write(root / "initial-inputs.json", preflight)
    report = auditor.audit(root, write_report=False)
    assert not report["integrity_passed"]
    assert "later_preflights" in {f["category"] for f in report["failures"]}


def test_database_reply_rewrite_is_rejected(bundle, tmp_path):
    root = clone(bundle, tmp_path)
    with sqlite3.connect(root / "conversations.sqlite") as db:
        action, payload = db.execute("SELECT action_id,payload FROM conversation_events LIMIT 1").fetchone()
        event = json.loads(payload); event["assistant"] = "A reply that was never received"
        db.execute("UPDATE conversation_events SET payload=? WHERE action_id=?", (json.dumps(event), action))
    report = auditor.audit(root, write_report=False)
    assert not report["integrity_passed"]
    assert "conversation_database" in {f["category"] for f in report["failures"]}


def test_materials_cannot_change_after_freeze_by_rehashing_all_local_copies(bundle, tmp_path):
    root = clone(bundle, tmp_path)
    document = auditor.read(root / "cases.json")
    document["scope_notes"].append("Post-hoc change with no effect on actor messages")
    write(root / "cases.json", document)
    frozen = root / "source_snapshot/benchmarks/companion_encounters.json"
    frozen.write_bytes((root / "cases.json").read_bytes())
    manifest, source = auditor.read(root / "manifest.json"), auditor.read(root / "source-data.json")
    manifest["cases_sha256"] = source["cases_sha256"] = auditor.sha(frozen)
    manifest["artifact_sha256"]["benchmarks/companion_encounters.json"] = auditor.sha(frozen)
    write(root / "source-data.json", source)
    manifest["source_data_sha256"] = auditor.sha(root / "source-data.json")
    write(root / "manifest.json", manifest)
    report = auditor.audit(root, write_report=False)
    assert not report["integrity_passed"]
    assert "prespecified_materials" in {f["category"] for f in report["failures"]}
