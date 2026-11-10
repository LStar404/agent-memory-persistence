"""Exact attention endpoints from a freshly audited complete scripted chain."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from types import ModuleType

import pytest

from experience_loops import companion_space
from experience_loops.companion_attention_source import load_attention_source, _stage
from experience_loops.companion_grounding_source import _Reads
from test_companion_space import SpaceScript
from test_companion_space_source import bundle as reentry_bundle, read, write, digest, hashes


@pytest.fixture(scope="module")
def bundle(reentry_bundle):
    for name, cap in (("space-chain", 4096), ("space-budget", 1)):
        companion_space.evaluate_space(lambda: SpaceScript("chain"), reentry_bundle / name,
            source_dir=reentry_bundle / "valid", mechanism_only=True, context_bytes=cap)
    return reentry_bundle


def clone(bundle, tmp_path):
    destination = tmp_path / "run"
    shutil.copytree(bundle / "space-chain", destination)
    for name in ("valid", "initiation-source", "revisit-source", "scripted-revisit-source"):
        shutil.copytree(bundle / name, tmp_path / name)
    return destination


def test_exact_all_sixteen_states_and_ordered_installations_remain_immutable(bundle):
    root = bundle / "space-chain"
    before = hashes(bundle)
    data = load_attention_source(root, mechanism_only=True)
    assert set(data) == {"source_run", "source_files", "cases", "verification"}
    expected = [case + "/" + condition + "/" + arm for case in (
        "folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")
        for condition in ("opinion", "evidence") for arm in ("request", "opportunity")]
    assert [case["scope_key"] for case in data["cases"]] == expected
    for case in data["cases"]:
        final_path = root / case["scope_key"] / "self_record/slot-002/result.json"
        final = read(final_path)
        assert set(case) == {"scope_key", "case_id", "condition", "source_arm", "state", "provenance"}
        assert case["state"] == final["state_after"]
        assert case["provenance"]["last_position"]["stage"] == 2
        assert case["provenance"]["source_scope"] == case["scope_key"] + "/self_record"
        assert case["provenance"]["stages"][-1]["result_sha256"] == digest(final_path)
        assert [item["event_id"] for item in case["provenance"]["installed_events"]] == [item["id"] for item in case["state"]["events"]]
        if case["case_id"] == "folded_sentence":
            stage = case["provenance"]["stages"][0]
            assert stage["terminal"] == "missing" and len(stage["calls"]) == 3
            assert len([item for item in stage["installed_events"] if item["origin"] == "verified_scripted_call"]) == 2
            assert any(event["kind"] == "remember_self" for event in case["state"]["events"])
    v = data["verification"]
    assert v["audit_passed"] and v["integrity_passed"] and v["all_installed_actor_content_verified"]
    assert v["selected_branches"] == 16 and v["checked_source_positions"] == 80 and v["checked_model_calls"] == 176
    assert len(v["unverified_missing_calls"]) == 4
    assert v["source_is_mechanism_stub"] and not v["provider_provenance_complete"]
    assert "scripts/audit_companion_space.py" in v["verifier_files"]
    assert v["loader_sha256"] == v["verifier_files"]["src/experience_loops/companion_attention_source.py"]
    assert hashes(root).items() <= data["source_files"].items()
    assert all((root / path).resolve().is_relative_to(root.parent) and digest(root / path) == value
               for path, value in data["source_files"].items())
    assert hashes(bundle) == before
    sibling = deepcopy(data["cases"][1])
    data["cases"][0]["state"]["events"].clear()
    assert data["cases"][1] == sibling and hashes(bundle) == before
    with pytest.raises(ValueError, match="scripted records are not provider"):
        load_attention_source(root)


def test_no_call_budget_outcomes_preserve_exact_state_without_fake_actor_content(bundle):
    data = load_attention_source(bundle / "space-budget", mechanism_only=True)
    assert data["verification"]["checked_model_calls"] == 0
    for case in data["cases"]:
        assert case["state"]["board"] == {name: None for name in companion_space.OBJECTS}
        assert case["provenance"]["last_position"]["terminal"] == "missing"
        assert case["provenance"]["last_position"]["budget_failed"]
        for stage in case["provenance"]["stages"]:
            assert stage["calls"] == []
            assert [entry["origin"] for entry in stage["installed_events"]] == ["host_opportunity", "host_opportunity_outcome"]


@pytest.mark.parametrize("fault", ["namespace", "discarded_before_missing", "database", "source_escape"])
def test_fresh_audit_rejects_forged_states_omitted_installs_and_source_escape(bundle, tmp_path, fault):
    root = clone(bundle, tmp_path)
    path = root / "folded_sentence/opinion/request/self_record/slot-002/result.json"
    row = read(path)
    if fault == "namespace":
        other = read(root / "folded_sentence/opinion/request/archive/slot-002/result.json")
        row["state_after"] = other["state_after"]
        row["arm"] = "archive"
        write(path, row)
    elif fault == "discarded_before_missing":
        row["state_after"]["events"] = [item for item in row["state_after"]["events"]
            if item["id"] != "space-folded_sentence-0-a1"]
        write(path, row)
    elif fault == "database":
        with sqlite3.connect(root / "stores/space.sqlite") as db:
            scope, state = db.execute("SELECT scope,state FROM branches LIMIT 1").fetchone()
            state = json.loads(state)
            state["events"][0]["body"]["assistant"] = "Uncreated actor content"
            db.execute("UPDATE branches SET state=? WHERE scope=?", (json.dumps(state), scope))
    else:
        path = root / "source-data.json"
        data = read(path)
        data["source_files"]["../../outside-parent.json"] = "0" * 64
        write(path, data)
        manifest = read(root / "manifest.json")
        manifest["source_data_sha256"] = digest(path)
        write(root / "manifest.json", manifest)
    with pytest.raises(ValueError):
        load_attention_source(root, mechanism_only=True)


def test_cached_report_and_module_cannot_replace_fresh_audit_or_execute_snapshot(bundle, tmp_path, monkeypatch):
    root = clone(bundle, tmp_path)
    write(root / "independent-audit.json", {"passed": False, "integrity_passed": False, "fixture": "untrusted"})
    frozen = root / "source_snapshot/src/experience_loops/companion_space.py"
    frozen.write_text(frozen.read_text(encoding="utf-8") + '\nraise RuntimeError("do not execute archived code")\n', encoding="utf-8")
    manifest = read(root / "manifest.json")
    manifest["source_sha256"]["companion_space.py"] = digest(frozen)
    manifest["artifact_sha256"]["src/experience_loops/companion_space.py"] = digest(frozen)
    write(root / "manifest.json", manifest)
    fake = ModuleType("audit_companion_space")
    fake.audit = lambda *args, **kwargs: pytest.fail("cached auditor executed")
    monkeypatch.setitem(sys.modules, "audit_companion_space", fake)
    data = load_attention_source(root, mechanism_only=True)
    assert data["verification"]["integrity_passed"] and len(data["cases"]) == 16
    assert sys.modules["audit_companion_space"] is fake
    assert data["source_files"][frozen.relative_to(root).as_posix()] == digest(frozen)


def test_installation_gate_rejects_unverified_success_even_without_aggregate_audit(bundle, tmp_path):
    root = clone(bundle, tmp_path)
    path = root / "folded_sentence/opinion/request/formation/slot-000/result.json"
    raw_path = path.parent / "attempt-000/calls/call-0001.json"
    raw = read(raw_path)
    raw["response"]["metadata"]["behavioral_evidence"] = True
    write(raw_path, raw)
    with pytest.raises(ValueError, match="unverified response cannot propose or install"):
        _stage(root, path, read(path), _Reads(root, {}), True, lambda call: False)
