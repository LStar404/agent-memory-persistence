"""Namespace-bound import tests using explicitly constructed revisit sources."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from types import ModuleType

import pytest

from experience_loops import companion_revisit as study
from experience_loops.companion_refresh_source import load_refresh_source
from experience_loops.lifespan import _encoded
from experience_loops.models import ScriptedModel
from test_companion_revisit import RevisitScript, source as source_fixture


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(root):
    return {path.relative_to(root).as_posix(): digest(path) for path in root.rglob("*") if path.is_file()}


class KeepLaterScript(RevisitScript):
    def generate(self, context, max_output_tokens):
        followups = {case["followup"]["text"] for case in study.revisit_cases()}
        if context["current"]["text"] in followups and not context["tool_receipts"]:
            state = context["notes"]
            decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                "base_revision": state["revision"], "operation": "keep", "notes": deepcopy(state["notes"])}}
            return ScriptedModel([decision]).generate(context, max_output_tokens)
        return super().generate(context, max_output_tokens)


def make_source(root, patch):
    source, data = source_fixture.__wrapped__(root, patch)
    renamed = source.with_name(data["source_run"])
    source.rename(renamed)
    for origin in data["cases"]:
        history = origin["history"]
        origin.update(archive_through_event_id=history[-1]["id"], note_state_excludes_closure_reply=True,
                      state_lag_events=[event["id"] for event in history[1:]],
                      unreviewed_assistant_event_ids=[event["id"] for event in history[1:]], maintenance_provenance=[])

    def loader(path, *, mechanism_only=False):
        assert path == renamed and mechanism_only is True
        return deepcopy(data)

    patch.setattr(study, "load_grounding_source", loader)
    return renamed


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("refresh-source")
    with pytest.MonkeyPatch.context() as patch:
        source = make_source(root, patch)
        for name, mode, cap in (("valid", "branch_write", 4096), ("keep", "branch_write", 4096),
                                ("missing", "write_then_fail", 4096), ("budget", "direct", 1)):
            serial = 0

            def factory():
                nonlocal serial
                serial += 1
                cls = KeepLaterScript if name == "keep" else RevisitScript
                return cls(mode, serial)

            study.evaluate_revisit(factory, root / name, source_dir=source, mechanism_only=True, context_bytes=cap)
    for filename in ("independent-audit.json", "semantic-review.json", "validation.json"):
        write(root / "valid" / filename, {"fixture": "Ancillary scripted test file, not real verification"})
    return root


def clone(bundle, tmp_path):
    root = tmp_path / "run"
    shutil.copytree(bundle / "valid", root)
    shutil.copytree(bundle / "scripted-revisit-source", tmp_path / "scripted-revisit-source")
    return root


def test_eight_actual_scoped_histories_states_and_receipts_are_read_only_and_never_merged(bundle):
    root = bundle / "valid"
    before = hashes(bundle)
    data = load_refresh_source(root, mechanism_only=True)
    assert hashes(bundle) == before
    assert set(data) == {"source_run", "source_files", "cases", "verification"}
    origins = {origin["case"]: origin for origin in read(root / "source-data.json")["cases"]}
    expected = [(cid, condition) for cid in origins for condition in ("opinion", "evidence")]
    assert [(case["case"], case["source_condition"]) for case in data["cases"]] == expected
    assert len({case["scope"] for case in data["cases"]}) == 8
    for case in data["cases"]:
        cid, condition = case["case"], case["source_condition"]
        assert case["scope"] == cid + "/" + condition
        paths = [root / cid / "common/opening/result.json", root / cid / condition / "step-000/result.json",
                 root / cid / condition / "step-001/result.json"]
        rows = [read(path) for path in paths]
        assert case["history"] == origins[cid]["history"] + [row["event"] for row in rows]
        assert len(case["history"]) == 17 and case["state"] == rows[-1]["after"]
        assert case["archive_through_event_id"] == rows[-1]["event"]["id"]
        assert case["note_state_through_event_id"] == rows[1]["event"]["id"]
        assert case["note_state_through_role"] == "user"
        assert case["state_lag_events"] == [rows[-1]["event"]["id"]]
        assert case["unreviewed_assistant_event_ids"] == [row["event"]["id"] for row in rows[1:]]
        assert case["missing_reply_event_ids"] == []
        assert [item["namespace"] for item in case["source_tail"]] == ["common", condition, condition]
        for saved, path, row in zip(case["source_tail"], paths, rows):
            assert saved["result_path"] == path.relative_to(root).as_posix()
            assert saved["result_sha256"] == digest(path)
            assert saved["event_id"] == row["event"]["id"]
            assert saved["event_sha256"] == hashlib.sha256(_encoded(row["event"]).encode("utf-8")).hexdigest()
            assert all(digest(root / name) == value for name, value in saved["raw_call_sha256"].items())
        assert len(case["maintenance_provenance"]) == 2
        for saved, row in zip(case["maintenance_provenance"], rows):
            assert saved["receipt"] == row["attempts"][0]["receipt"]
            assert saved["namespace"] == row["namespace"]
            assert saved["received_through_role"] == "user"
            assert all(digest(root / name) == value for name, value in saved["raw_call_sha256"].items())
    first, sibling = data["cases"][:2]
    assert first["history"][-2]["id"] == sibling["history"][-2]["id"]
    assert first["history"][-2] != sibling["history"][-2]
    assert first["state"] != sibling["state"]
    assert first["source_tail"][1]["event_sha256"] != sibling["source_tail"][1]["event_sha256"]
    first["history"][14]["assistant"] = "caller-only mutation"
    first["state"]["notes"].clear()
    assert sibling["history"][14]["assistant"] != "caller-only mutation" and sibling["state"]["notes"]
    assert hashes(root).items() <= data["source_files"].items()
    for filename in ("independent-audit.json", "semantic-review.json", "validation.json"):
        assert data["source_files"][filename] == digest(root / filename)
    assert all((root / name).resolve().is_relative_to(root.parent) and digest(root / name) == value
               for name, value in data["source_files"].items())
    verified = data["verification"]
    assert verified["audit_passed"] and verified["integrity_passed"]
    assert verified["source_is_mechanism_stub"] and not verified["provider_provenance_complete"]
    assert verified["checked_source_slots"] == 20 and verified["checked_model_calls"] == 32
    assert len(verified["verifier_files"]) == 12
    repo = Path(__file__).resolve().parents[1]
    assert all(digest(repo / name) == value for name, value in verified["verifier_files"].items())
    with pytest.raises(ValueError, match="scripted data are not live"):
        load_refresh_source(root)


def test_latest_keep_counts_as_maintenance_opportunity_without_fabricating_summary_coverage(bundle):
    data = load_refresh_source(bundle / "keep", mechanism_only=True)
    for case in data["cases"]:
        last = case["maintenance_provenance"][-1]
        assert len(case["maintenance_provenance"]) == 3
        assert last["operation"] == "keep" and not last["notes_changed"]
        assert last["before_revision"] == last["after_revision"] == case["state"]["revision"] == 4
        assert case["note_state_through_event_id"] == case["history"][-1]["id"]
        assert case["note_state_through_role"] == "user"
        assert case["state_lag_events"] == []
        assert case["unreviewed_assistant_event_ids"] == [case["history"][-1]["id"]]


def test_missing_replies_and_committed_common_writes_or_older_coverage_are_preserved(bundle):
    missing = load_refresh_source(bundle / "missing", mechanism_only=True)
    for case in missing["cases"]:
        assert case["history"][14]["assistant"] is None
        assert case["missing_reply_event_ids"] == [case["opening_event_id"]]
        assert case["state"]["revision"] == 3 and len(case["maintenance_provenance"]) == 1
        assert case["note_state_through_event_id"] == case["opening_event_id"]
        assert case["note_state_through_role"] == "user"
        assert case["unreviewed_assistant_event_ids"] == [case["feedback_event_id"], case["followup_event_id"]]
        assert case["source_tail"][0]["error"] and not case["source_tail"][0]["reply_present"]
    budget = load_refresh_source(bundle / "budget", mechanism_only=True)
    assert budget["verification"]["checked_source_slots"] == 20 and budget["verification"]["checked_model_calls"] == 0
    for case in budget["cases"]:
        assert len(case["history"]) == 17 and all(event["assistant"] is None for event in case["history"][14:])
        assert case["state"]["revision"] == 2 and case["maintenance_provenance"] == []
        assert case["note_state_through_event_id"] == case["history"][0]["id"]
        assert case["note_state_through_role"] == "assistant"
        assert len(case["state_lag_events"]) == 16
        assert len(case["unreviewed_assistant_event_ids"]) == 13
        assert all(tail["budget_failed"] and tail["raw_call_paths"] == [] for tail in case["source_tail"])


@pytest.mark.parametrize("fault", ["sibling_result", "database", "source_escape", "wal"])
def test_full_source_integrity_and_dependency_boundary_are_required(bundle, tmp_path, fault):
    root = clone(bundle, tmp_path)
    if fault == "sibling_result":
        path = root / "paper_boats/evidence/step-001/result.json"
        row = read(path)
        row["response_text"] = "A changed sibling cannot be hidden by selecting the opinion branch first"
        write(path, row)
    elif fault == "database":
        with sqlite3.connect(root / "stores/common/notes.sqlite") as db:
            state = json.loads(db.execute("SELECT state FROM attribution_states WHERE scope='paper_boats'").fetchone()[0])
            state["revision"] += 3
            db.execute("UPDATE attribution_states SET state=? WHERE scope='paper_boats'", (json.dumps(state),))
    elif fault == "source_escape":
        path = root / "source-data.json"
        data = read(path)
        data["source_files"]["../../outside-parent.json"] = "0" * 64
        write(path, data)
        manifest = read(root / "manifest.json")
        manifest["source_data_sha256"] = digest(path)
        write(root / "manifest.json", manifest)
    else:
        (root / "stores/evidence/notes.sqlite-wal").write_bytes(b"pending source data")
    with pytest.raises(ValueError):
        load_refresh_source(root, mechanism_only=True)


def test_archived_code_and_cached_auditor_cannot_replace_trusted_verification(bundle, tmp_path, monkeypatch):
    root = clone(bundle, tmp_path)
    archived = root / "source_snapshot/src/experience_loops/companion_revisit.py"
    archived.write_text(archived.read_text(encoding="utf-8") + '\nraise RuntimeError("never execute archived code")\n', encoding="utf-8")
    manifest = read(root / "manifest.json")
    manifest["artifact_sha256"]["src/experience_loops/companion_revisit.py"] = digest(archived)
    manifest["source_sha256"]["companion_revisit.py"] = digest(archived)
    write(root / "manifest.json", manifest)
    fake = ModuleType("audit_companion_revisit")
    fake.audit = lambda *a, **k: pytest.fail("cached verifier must not run")
    monkeypatch.setitem(sys.modules, "audit_companion_revisit", fake)
    loaded = load_refresh_source(root, mechanism_only=True)
    assert len(loaded["cases"]) == 8
    assert sys.modules["audit_companion_revisit"] is fake
    assert loaded["source_files"][archived.relative_to(root).as_posix()] == digest(archived)
