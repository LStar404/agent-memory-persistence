"""Trusted, read-only import of actual common cards and clarified closures."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sqlite3
import sys
from types import ModuleType

import pytest

from experience_loops.companion_grounding_source import load_grounding_source
from experience_loops.companion_reopening import evaluate_reopening
from experience_loops.models import ScriptedModel
from test_companion_reopening import CardScript, source


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def all_hashes(root):
    return {path.relative_to(root).as_posix(): digest(path) for path in root.rglob("*") if path.is_file()}


def build(tmp_path, source, factory=CardScript, **kwargs):
    # The upstream fixture declares this name. Unlike a directly supplied source
    # override, this source must be discoverable by the independent full auditor.
    declared = source.with_name("scripted-source")
    source.rename(declared)
    root = tmp_path / "reopening"
    evaluate_reopening(factory, root, source_dir=declared, mechanism_only=True, **kwargs)
    return root


class LaterReview(CardScript):
    """Actual later writes that must never leak back into selected closure state."""
    def generate(self, context, max_output_tokens):
        if context["current"]["day"] < 26:
            return super().generate(context, max_output_tokens)
        if context["tools"] and not context["tool_receipts"]:
            decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                "base_revision": context["notes"]["revision"], "operation": "replace", "notes": [{
                    "key": "future-user", "text": "这条记录来自已经重开的会话。", "owner": "user",
                    "refs": [{"event_id": context["current"]["event_id"], "role": "user", "quote": context["current"]["text"]}],
                }]}}
        else:
            decision = {"kind": "final", "answer": "这是真实重开后的新回复。"}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def test_imports_fourteen_events_and_frozen_closure_state_despite_later_writes(tmp_path, source):
    root = build(tmp_path, source, LaterReview)
    before = all_hashes(tmp_path)
    loaded = load_grounding_source(root, mechanism_only=True)
    assert set(loaded) == {"source_run", "source_files", "cases", "verification"}
    assert loaded["source_run"] == root.name
    assert all_hashes(tmp_path) == before
    assert not (root / "independent-audit.json").exists()
    original = {case["case"]: case for case in read(root / "source-data.json")["cases"]}
    for case in loaded["cases"]:
        cid = case["case"]
        common = read(root / cid / "common/create/result.json")
        close = read(root / cid / "clarified/close/result.json")
        later = read(root / cid / "clarified/reopen-001/result.json")
        assert case["source_condition"] == "clarified"
        assert case["history"] == original[cid]["history"] + [common["event"], close["event"]]
        assert len(case["history"]) == 14
        assert case["state"] == close["after"] != later["after"]
        assert case["common_card_reply_present"] is case["closure_reply_present"] is True
        assert case["common_card_event_id"] == common["event"]["id"]
        assert case["closure_event_id"] == case["archive_through_event_id"] == close["event"]["id"]
        assert case["note_state_through_event_id"] == close["current"]["id"]
        assert case["note_state_through_role"] == "user"
        assert case["note_state_excludes_closure_reply"] is True
        assert case["state_lag_events"] == []
        assert case["unreviewed_assistant_event_ids"] == [close["event"]["id"]]
        assert len(case["maintenance_provenance"]) == 1
        maintenance = case["maintenance_provenance"][0]
        assert maintenance["receipt"] == close["attempts"][0]["receipt"]
        assert maintenance["notes_changed"] is True
        assert maintenance["received_through_role"] == "user"
        assert maintenance["after_revision"] == case["state"]["revision"]
        for relative, sha in maintenance["raw_call_sha256"].items():
            assert digest(root / relative) == sha
    assert any("/original/reopen-001/" in name for name in loaded["source_files"])
    assert any("/clarified/reference/" in name for name in loaded["source_files"])
    assert any(name.startswith("../scripted-source/") for name in loaded["source_files"])
    for relative, sha in loaded["source_files"].items():
        assert (root / relative).resolve().is_relative_to(tmp_path)
        assert digest(root / relative) == sha
    verified = loaded["verification"]
    assert verified["audit_passed"] is verified["integrity_passed"] is True
    assert verified["source_is_mechanism_stub"] is True
    assert verified["provider_provenance_complete"] is False
    assert verified["checked_source_slots"] == 36
    repo = Path(__file__).resolve().parents[1]
    assert len(verified["verifier_files"]) == 9
    assert all(digest(repo / name) == sha for name, sha in verified["verifier_files"].items())
    loaded["cases"][0]["history"][0]["assistant"] = "caller mutation"
    loaded["cases"][0]["state"]["notes"].clear()
    reloaded = load_grounding_source(root, mechanism_only=True)
    assert reloaded["cases"][0]["state"]["notes"]
    assert reloaded["cases"][0]["history"][0]["assistant"] != "caller mutation"


def test_no_closure_review_preserves_older_maintenance_opportunity(tmp_path, source):
    root = build(tmp_path, source, lambda: CardScript("direct"))
    loaded = load_grounding_source(root, mechanism_only=True)
    for case in loaded["cases"]:
        assert case["state"]["revision"] == 2
        assert case["maintenance_provenance"] == []
        assert case["note_state_through_role"] == "assistant"
        assert case["note_state_through_event_id"] == case["history"][2]["id"]
        assert case["state_lag_events"] == [event["id"] for event in case["history"][3:]]
        assert len(case["state_lag_events"]) == 11
    with pytest.raises(ValueError, match="scripted data are not live"):
        load_grounding_source(root)


@pytest.mark.parametrize("mode,cap", [("missing_creation", 4096), ("direct", 1)])
def test_missing_replies_remain_null_with_explicit_flags(tmp_path, source, mode, cap):
    root = build(tmp_path, source, lambda: CardScript(mode), context_bytes=cap)
    loaded = load_grounding_source(root, mechanism_only=True)
    for case in loaded["cases"]:
        assert len(case["history"]) == 14
        assert case["history"][-2]["assistant"] is None
        assert case["common_card_reply_present"] is False
        assert case["closure_reply_present"] is (cap != 1)
        assert (case["history"][-1]["assistant"] is not None) is case["closure_reply_present"]
        assert case["maintenance_provenance"] == []
    assert loaded["verification"]["checked_source_slots"] == 36
    assert loaded["verification"]["checked_model_calls"] == (36 if cap != 1 else 0)


@pytest.mark.parametrize("fault", ["unselected_reply", "database_state", "source_escape", "wal"])
def test_rejects_full_source_damage_and_unsafe_dependencies(tmp_path, source, fault):
    root = build(tmp_path, source)
    if fault == "unselected_reply":
        path = root / "paper_boats/original/reopen-001/result.json"
        row = read(path)
        row["response_text"] = "invented later reply, although it is not selected"
        write(path, row)
    elif fault == "database_state":
        with sqlite3.connect(root / "stores/reference-original/notes.sqlite") as db:
            state = read(root / "paper_boats/original/reference/result.json")["after"]
            state["revision"] += 9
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
        (root / "stores/clarified/notes.sqlite-wal").write_bytes(b"uncheckpointed")
    with pytest.raises(ValueError):
        load_grounding_source(root, mechanism_only=True)


def test_never_executes_archived_code_or_uses_a_cached_auditor(tmp_path, source, monkeypatch):
    root = build(tmp_path, source)
    archived = root / "source_snapshot/src/experience_loops/companion_reopening.py"
    archived.write_text(archived.read_text(encoding="utf-8") + '\nraise RuntimeError("archived code must never execute")\n', encoding="utf-8")
    manifest = read(root / "manifest.json")
    manifest["artifact_sha256"]["src/experience_loops/companion_reopening.py"] = digest(archived)
    manifest["source_sha256"]["companion_reopening.py"] = digest(archived)
    write(root / "manifest.json", manifest)
    fake = ModuleType("audit_companion_reopening")
    fake.audit = lambda *args, **kwargs: pytest.fail("cached auditor must not be trusted")
    monkeypatch.setitem(sys.modules, "audit_companion_reopening", fake)
    loaded = load_grounding_source(root, mechanism_only=True)
    assert len(loaded["cases"]) == 4
    assert loaded["source_files"][archived.relative_to(root).as_posix()] == digest(archived)
    assert sys.modules["audit_companion_reopening"] is fake
