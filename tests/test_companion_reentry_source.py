"""Actual typed branch import, tested only with explicit scripted source chains."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from types import ModuleType

import pytest

from experience_loops import companion_initiation as study
from experience_loops import companion_revisit as prior_study
from experience_loops.companion_reentry_source import load_reentry_source
from experience_loops.lifespan import _encoded
from test_companion_initiation_audit import ActivityScript
from test_companion_refresh_source import make_source
from test_companion_revisit import RevisitScript


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(root):
    return {path.relative_to(root).as_posix(): digest(path) for path in root.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("reentry-source")
    source = root / "revisit-source"
    with pytest.MonkeyPatch.context() as patch:
        upstream = make_source(root, patch)
        serial = 0

        def source_factory():
            nonlocal serial
            serial += 1
            return RevisitScript("direct", serial)

        prior_study.evaluate_revisit(source_factory, source, source_dir=upstream, mechanism_only=True)
    for mode, cap in (("valid", 4096), ("missing", 4096), ("invalid", 4096), ("budget", 1)):
        serial = -1

        def factory():
            nonlocal serial
            serial += 1
            return ActivityScript(serial, mode)

        study.evaluate_initiation(factory, root / mode, source_dir=source, mechanism_only=True, context_bytes=cap)
    for filename in ("independent-audit.json", "semantic-review.json", "validation.json"):
        write(root / "valid" / filename, {"fixture": "Ancillary scripted artifact; not provider evidence"})
    return root


def clone(bundle, tmp_path):
    target = tmp_path / "run"
    shutil.copytree(bundle / "valid", target)
    for name in ("revisit-source", "scripted-revisit-source"):
        shutil.copytree(bundle / name, tmp_path / name)
    return target


def test_sixteen_actual_typed_paths_and_states_are_bound_without_cross_namespace_merge(bundle):
    root = bundle / "valid"
    before = hashes(bundle)
    data = load_reentry_source(root, mechanism_only=True)
    assert hashes(bundle) == before
    assert set(data) == {"source_run", "source_files", "cases", "verification"}
    origins = read(root / "source-data.json")["cases"]
    expected = [(item["case"], item["source_condition"], arm) for item in origins for arm in ("request", "opportunity")]
    assert [(c["case"], c["source_condition"], c["source_arm"]) for c in data["cases"]] == expected
    assert len({c["scope"] for c in data["cases"]}) == 16
    for case in data["cases"]:
        cid, condition, arm = case["case"], case["source_condition"], case["source_arm"]
        origin = next(item for item in origins if item["scope"] == cid + "/" + condition)
        paths = [root / cid / condition / "common/closure/result.json",
                 root / cid / condition / arm / "slot-000/result.json",
                 root / cid / condition / arm / "slot-001/result.json"]
        rows = [read(path) for path in paths]
        assert case["scope"] == cid + "/" + condition + "/" + arm
        assert case["history"] == origin["history"] + [rows[0]["event"]] and len(case["history"]) == 18
        assert case["activities"] == [row["event"] for row in rows[1:]]
        assert case["state"] == rows[-1]["after"] and case["state"]["revision"] == 3
        assert case["closure_event_id"] == rows[0]["event"]["id"]
        assert case["source_card_closure_event_id"] == origin["closure_event_id"]
        if arm == "opportunity":
            assert case["activities"][0]["user_request"] is None
        else:
            assert case["activities"][0]["user_request"]
        assert case["activities"][1]["user_request"] is None
        assert case["activities"][0]["kind"] == ("text" if arm == "request" else "end")
        assert case["activities"][1]["kind"] == "end"
        assert case["missing_activity_ids"] == case["missing_dialogue_reply_ids"] == []
        assert [saved["namespace"] for saved in case["source_tail"]] == ["common-" + condition, arm + "-" + condition, arm + "-" + condition]
        for saved, path, row in zip(case["source_tail"], paths, rows):
            assert saved["result_path"] == path.relative_to(root).as_posix()
            assert saved["result_sha256"] == digest(path)
            assert saved["event_sha256"] == hashlib.sha256(_encoded(row["event"]).encode("utf-8")).hexdigest()
            assert all(digest(root / name) == value for name, value in saved["raw_call_sha256"].items())
        assert len(case["review_attempts"]) == len(case["maintenance_provenance"]) == 2
        assert all(item["accepted"] and item["receipt"] for item in case["review_attempts"])
        last = case["latest_maintenance_opportunity"]
        assert last["current"]["user_request"] is None and "received_through_role" not in last
        assert last["visible_activity_ids"] == [case["activities"][0]["id"]]
        assert last["after"] == case["state"] and last["resolutions"]
        assert case["inherited_note_state_provenance"]["note_state_through_event_id"] == origin["note_state_through_event_id"]
    first, sibling = data["cases"][:2]
    assert first["activities"][0]["id"] == sibling["activities"][0]["id"]
    assert first["activities"][0] != sibling["activities"][0]
    assert first["source_tail"][1]["event_sha256"] != sibling["source_tail"][1]["event_sha256"]
    original_sibling = deepcopy(sibling)
    first["history"][-1]["assistant"] = "caller-only mutation"
    first["activities"][0]["body"] = "caller-only mutation"
    first["state"]["notes"].clear()
    assert sibling == original_sibling and hashes(bundle) == before
    assert hashes(root).items() <= data["source_files"].items()
    assert all((root / name).resolve().is_relative_to(root.parent) and digest(root / name) == value
               for name, value in data["source_files"].items())
    verified = data["verification"]
    assert verified["audit_passed"] and verified["integrity_passed"]
    assert verified["source_is_mechanism_stub"] and not verified["provider_provenance_complete"]
    assert verified["checked_source_positions"] == 40 and verified["checked_model_calls"] == 104
    assert verified["checked_databases"] == 14 and len(verified["verifier_files"]) == 14
    repo = Path(__file__).resolve().parents[1]
    assert all(digest(repo / name) == value for name, value in verified["verifier_files"].items())
    with pytest.raises(ValueError, match="scripted data are not live"):
        load_reentry_source(root)


def test_missing_results_after_commits_rejected_proposals_and_zero_budget_keep_actual_states(bundle):
    missing = load_reentry_source(bundle / "missing", mechanism_only=True)
    assert len(missing["cases"]) == 16
    for case in missing["cases"]:
        assert case["state"]["revision"] == 4
        assert len(case["maintenance_provenance"]) == 2
        assert all(event["kind"] == "missing" and event["body"] is None for event in case["activities"])
        assert case["missing_activity_ids"] == [event["id"] for event in case["activities"]]
        assert all(item["accepted"] for item in case["review_attempts"])
        assert all(tail["error"] for tail in case["source_tail"][1:])
    # The runner's actual scheduled first common closure failed, not necessarily
    # the first entry in the importer's stable case order; it forks into two arms.
    absent = [case for case in missing["cases"] if case["history"][-1]["assistant"] is None]
    assert len(absent) == 2 and {case["source_arm"] for case in absent} == {"request", "opportunity"}
    assert all(not case["closure_reply_present"] for case in absent)
    invalid = load_reentry_source(bundle / "invalid", mechanism_only=True)
    for case in invalid["cases"]:
        assert case["state"]["revision"] == 2 and case["maintenance_provenance"] == []
        assert len(case["review_attempts"]) == 2 and case["latest_maintenance_opportunity"] is None
        assert all(not item["accepted"] and item["error"] and item["before"] == item["after"] for item in case["review_attempts"])
    budget = load_reentry_source(bundle / "budget", mechanism_only=True)
    assert budget["verification"]["checked_model_calls"] == 0 and len(budget["cases"]) == 16
    for case in budget["cases"]:
        assert case["state"]["revision"] == 2 and case["review_attempts"] == []
        assert case["history"][-1]["assistant"] is None
        assert all(event["kind"] == "missing" and event["body"] is None for event in case["activities"])
        assert all(tail["budget_failed"] and tail["raw_call_paths"] == [] for tail in case["source_tail"])


@pytest.mark.parametrize("fault", ["other_branch", "database", "source_escape", "wal"])
def test_full_source_and_branch_binding_are_required(bundle, tmp_path, fault):
    root = clone(bundle, tmp_path)
    if fault == "other_branch":
        path = root / "station_lights/opinion/opportunity/slot-001/result.json"
        row = read(path)
        sibling = read(root / "station_lights/opinion/request/slot-000/result.json")
        assert row["activities_before"][0]["id"] == sibling["event"]["id"]
        row["activities_before"] = [sibling["event"]]
        write(path, row)
    elif fault == "database":
        with sqlite3.connect(root / "stores/opportunity-evidence/activities.sqlite") as db:
            action_id, payload = db.execute("SELECT action_id,payload FROM activity_outcomes LIMIT 1").fetchone()
            value = json.loads(payload)
            value["body"] = "This body was never the branch outcome"
            db.execute("UPDATE activity_outcomes SET body=?,payload=? WHERE action_id=?", (value["body"], json.dumps(value), action_id))
    elif fault == "source_escape":
        path = root / "source-data.json"
        data = read(path)
        data["source_files"]["../../outside-parent.json"] = "0" * 64
        write(path, data)
        manifest = read(root / "manifest.json")
        manifest["source_data_sha256"] = digest(path)
        write(root / "manifest.json", manifest)
    else:
        (root / "stores/common-opinion/notes.sqlite-wal").write_bytes(b"pending source data")
    with pytest.raises(ValueError):
        load_reentry_source(root, mechanism_only=True)


def test_archived_python_and_cached_module_cannot_replace_trusted_verifier(bundle, tmp_path, monkeypatch):
    root = clone(bundle, tmp_path)
    archived = root / "source_snapshot/src/experience_loops/companion_initiation.py"
    archived.write_text(archived.read_text(encoding="utf-8") + '\nraise RuntimeError("never execute archived code")\n', encoding="utf-8")
    manifest = read(root / "manifest.json")
    manifest["artifact_sha256"]["src/experience_loops/companion_initiation.py"] = digest(archived)
    manifest["source_sha256"]["companion_initiation.py"] = digest(archived)
    write(root / "manifest.json", manifest)
    fake = ModuleType("audit_companion_initiation")
    fake.audit = lambda *args, **kwargs: pytest.fail("cached auditor must not run")
    monkeypatch.setitem(sys.modules, "audit_companion_initiation", fake)
    data = load_reentry_source(root, mechanism_only=True)
    assert len(data["cases"]) == 16 and sys.modules["audit_companion_initiation"] is fake
    assert data["source_files"][archived.relative_to(root).as_posix()] == digest(archived)
