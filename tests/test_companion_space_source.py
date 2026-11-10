"""Prospective self_record import with fresh audit and per-event provenance."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from types import ModuleType

import pytest

from experience_loops import companion_initiation, companion_reentry, companion_revisit
from experience_loops.companion_space_source import load_space_source, _stage
from experience_loops.companion_grounding_source import _Reads
from test_companion_refresh_source import make_source
from test_companion_initiation_audit import ActivityScript
from test_companion_reentry_audit import ReentryAuditScript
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
    root = tmp_path_factory.mktemp("space-source")
    with pytest.MonkeyPatch.context() as patch:
        upstream = make_source(root, patch)
        serial = 0

        def revisit_factory():
            nonlocal serial
            serial += 1
            return RevisitScript("direct", serial)

        companion_revisit.evaluate_revisit(revisit_factory, root / "revisit-source", source_dir=upstream, mechanism_only=True)
    serial = 0

    def initiation_factory():
        nonlocal serial
        serial += 1
        return ActivityScript(serial, "valid")

    companion_initiation.evaluate_initiation(initiation_factory, root / "initiation-source",
        source_dir=root / "revisit-source", mechanism_only=True)
    for mode, cap in (("valid", 4096), ("missing", 4096), ("budget", 1)):
        companion_reentry.evaluate_reentry(lambda: ReentryAuditScript(mode), root / mode,
            source_dir=root / "initiation-source", mechanism_only=True, context_bytes=cap)
    return root


def clone(bundle, tmp_path, mode="valid"):
    result = tmp_path / "run"
    shutil.copytree(bundle / mode, result)
    for name in ("initiation-source", "revisit-source", "scripted-revisit-source"):
        shutil.copytree(bundle / name, tmp_path / name)
    return result


def test_all_sixteen_actual_endpoints_are_ordered_and_bound_to_the_selected_architecture(bundle):
    root = bundle / "valid"
    before = hashes(bundle)
    data = load_space_source(root, mechanism_only=True)
    assert set(data) == {"source_run", "source_files", "cases", "verification"}
    expected = [case + "/" + condition + "/" + arm for case in (
        "folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")
        for condition in ("opinion", "evidence") for arm in ("request", "opportunity")]
    assert [case["scope_key"] for case in data["cases"]] == expected
    for case in data["cases"]:
        final_path = root / case["scope_key"] / "self_record/slot-001/result.json"
        final = read(final_path)
        assert case["archive"] == final["archive_after"] and case["notes"] == final["notes"]
        assert case["provenance"]["source_scope"] == final["scope"]
        assert case["provenance"]["selected_architecture"] == "self_record"
        assert case["provenance"]["last_position"]["step"] == 1
        installed = case["provenance"]["installed_events"]
        assert [event["event_id"] for event in installed] == [item["event"]["id"] for item in case["archive"]]
        assert all(event["origin"] == "verified_scripted_ancestor" for event in installed[:20])
        assert all(event["origin"] == "verified_scripted_call" for event in installed[20:])
        assert case["provenance"]["stages"][-1]["result_sha256"] == digest(final_path)
    assert hashes(bundle) == before
    assert hashes(root).items() <= data["source_files"].items()
    assert all((root / path).resolve().is_relative_to(root.parent) and digest(root / path) == value
               for path, value in data["source_files"].items())
    verification = data["verification"]
    assert verification["audit_passed"] and verification["integrity_passed"]
    assert verification["all_installed_actor_content_verified"] and verification["selected_branches"] == 16
    assert verification["checked_source_positions"] == 112 and verification["checked_model_calls"] == 336
    assert verification["source_is_mechanism_stub"] and not verification["provider_provenance_complete"]
    sibling = deepcopy(data["cases"][1])
    data["cases"][0]["archive"][0]["event"]["user"] = "caller-only change"
    data["cases"][0]["notes"]["notes"].clear()
    assert data["cases"][1] == sibling and hashes(bundle) == before
    with pytest.raises(ValueError, match="scripted records are not provider"):
        load_space_source(root)


def test_missing_responses_and_no_call_endpoints_are_kept_without_invented_content(bundle):
    missing = load_space_source(bundle / "missing", mechanism_only=True)
    assert len(missing["cases"]) == 16
    assert len(missing["verification"]["unverified_missing_calls"]) == 112
    for case in missing["cases"]:
        assert case["provenance"]["last_position"]["outcome_kind"] == "missing"
        assert len(case["provenance"]["unverified_missing_calls"]) == 3
        assert sum(item["kind"] == "self_record" for item in case["archive"]) == 3
        assert all(item["event"]["body"] is None for item in case["archive"][20:]
                   if item["kind"] == "activity")
        assert all(item["origin"] in ("verified_scripted_call", "host_terminal_missing")
                   for item in case["provenance"]["installed_events"][20:])
    budget = load_space_source(bundle / "budget", mechanism_only=True)
    assert budget["verification"]["checked_model_calls"] == 0
    assert len(budget["cases"]) == 16 and budget["verification"]["all_installed_actor_content_verified"]
    assert all(len(case["archive"]) == 23 and case["provenance"]["last_position"]["budget_failed"] for case in budget["cases"])


@pytest.mark.parametrize("fault", ["other_architecture", "database", "source_escape", "wal"])
def test_whole_source_integrity_and_exact_branch_binding_are_required(bundle, tmp_path, fault):
    root = clone(bundle, tmp_path)
    if fault == "other_architecture":
        path = root / "paper_boats/evidence/request/self_record/slot-001/result.json"
        row = read(path)
        other = read(root / "paper_boats/evidence/request/raw/slot-001/result.json")
        row["archive_after"] = other["archive_after"]
        # The same IDs can have distinct local content; a namespace change is
        # not a legitimate way to find the intended endpoint.
        row["scope"] = other["scope"]
        write(path, row)
    elif fault == "database":
        with sqlite3.connect(root / "stores/events.sqlite") as db:
            scope, position, payload = db.execute("SELECT scope,position,payload FROM events WHERE action_id LIKE '%/action/%' LIMIT 1").fetchone()
            item = json.loads(payload)
            item["event"]["text"] = "An uncreated report"
            db.execute("UPDATE events SET payload=? WHERE scope=? AND position=?", (json.dumps(item), scope, position))
    elif fault == "source_escape":
        path = root / "source-data.json"
        data = read(path)
        data["source_files"]["../../outside-parent.json"] = "0" * 64
        write(path, data)
        manifest = read(root / "manifest.json")
        manifest["source_data_sha256"] = digest(path)
        write(root / "manifest.json", manifest)
    else:
        (root / "stores/events.sqlite-wal").write_bytes(b"uncheckpointed")
    with pytest.raises(ValueError):
        load_space_source(root, mechanism_only=True)


def test_cached_reports_modules_and_archived_python_cannot_replace_fresh_verification(bundle, tmp_path, monkeypatch):
    root = clone(bundle, tmp_path)
    write(root / "independent-audit.json", {"passed": False, "integrity_passed": False, "fixture": "not trusted"})
    frozen = root / "source_snapshot/src/experience_loops/companion_reentry.py"
    frozen.write_text(frozen.read_text(encoding="utf-8") + '\nraise RuntimeError("archived code must not execute")\n', encoding="utf-8")
    manifest = read(root / "manifest.json")
    manifest["artifact_sha256"]["src/experience_loops/companion_reentry.py"] = digest(frozen)
    manifest["source_sha256"]["companion_reentry.py"] = digest(frozen)
    write(root / "manifest.json", manifest)
    fake = ModuleType("audit_companion_reentry")
    fake.audit = lambda *args, **kwargs: pytest.fail("cached auditor executed")
    monkeypatch.setitem(sys.modules, "audit_companion_reentry", fake)
    data = load_space_source(root, mechanism_only=True)
    assert data["verification"]["integrity_passed"] and len(data["cases"]) == 16
    assert sys.modules["audit_companion_reentry"] is fake
    assert data["source_files"][frozen.relative_to(root).as_posix()] == digest(frozen)


def test_installation_gate_independently_rejects_an_unverified_successful_self_write(bundle, tmp_path):
    root = clone(bundle, tmp_path)
    path = root / "folded_sentence/opinion/request/formation/slot-000/result.json"
    row = read(path)
    raw_path = path.parent / "attempt-000/calls/call-0001.json"
    raw = read(raw_path)
    raw["response"]["metadata"]["behavioral_evidence"] = True
    write(raw_path, raw)
    reads = _Reads(root, {})
    with pytest.raises(ValueError, match="unverified response cannot install"):
        _stage(root, path, row, reads, True, lambda call: False)
