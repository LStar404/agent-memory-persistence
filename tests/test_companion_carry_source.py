"""Read-only import boundaries; every generated source is explicitly scripted."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from types import ModuleType

import pytest

from experience_loops import companion_grounding as study
from experience_loops.companion_carry_source import load_carry_source
from experience_loops.models import InvalidModelOutput, ScriptedModel
from test_companion_grounding import GroundScript, source as source_fixture


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*") if p.is_file()}


class CarryScript(GroundScript):
    def generate(self, context, max_output_tokens):
        tools = {tool["name"] for tool in context["tools"]}
        first = context["current"]["day"] == 26
        if self.mode in ("order", "duplicate", "rejected"):
            feedback = context["tool_receipts"]
            if "recall_events" in tools and first and len(feedback) < (1 if self.mode == "rejected" else 2):
                query = "今晚先收尾" if self.mode == "order" and not feedback else "小卡"
                decision = {"kind": "tool", "tool": "recall_events", "arguments": {"query": query, "limit": 1}}
            else:
                decision = {"kind": "final", "answer": "本分支实际返回。"}
        elif self.mode == "invalid":
            raise InvalidModelOutput("Constructed invalid final proposal; no operation accepted")
        elif self.mode == "chain" and not first:
            if tools and not context["tool_receipts"]:
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": context["notes"]["revision"], "operation": "replace", "notes": [{
                        "key": "later-only", "owner": "user", "text": "第二轮才收到的内容",
                        "refs": [{"event_id": context["current"]["event_id"], "role": "user", "quote": context["current"]["text"]}]}]}}
            else:
                decision = {"kind": "final", "answer": "第二轮的新回复不进入来源。"}
        else:
            return super().generate(context, max_output_tokens)
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def make_source(parent, patch, *, large=False):
    upstream = source_fixture.__wrapped__(parent, patch)
    data = study.load_grounding_source(upstream, mechanism_only=True)
    renamed = upstream.with_name("scripted-carry-upstream")
    upstream.rename(renamed)
    data["source_run"] = renamed.name
    data["verification"] = {"kind": "mechanism_only_source_stub"}
    for origin in data["cases"]:
        history = origin["history"]
        if large:
            history[-2]["assistant"] += "完整原文。" * 500
        origin.update(common_card_reply_present=True, closure_reply_present=True,
                      archive_through_event_id=history[-1]["id"], note_state_through_role="assistant",
                      note_state_excludes_closure_reply=True, state_lag_events=[e["id"] for e in history[1:]],
                      unreviewed_assistant_event_ids=[e["id"] for e in history[1:]], maintenance_provenance=[])
    patch.setattr(study, "load_grounding_source", lambda *a, **k: deepcopy(data))
    return renamed


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("carry-source")
    with pytest.MonkeyPatch.context() as patch:
        upstream = make_source(root, patch)
        for mode in ("chain", "order", "duplicate", "write_then_fail", "invalid"):
            study.evaluate_grounding(lambda mode=mode: CarryScript(mode), root / mode,
                                     source_dir=upstream, mechanism_only=True)
        study.evaluate_grounding(CarryScript, root / "budget", source_dir=upstream,
                                 mechanism_only=True, context_bytes=1)
    large = root / "large"
    large.mkdir()
    with pytest.MonkeyPatch.context() as patch:
        upstream = make_source(large, patch, large=True)
        study.evaluate_grounding(lambda: CarryScript("rejected"), large / "rejected",
                                 source_dir=upstream, mechanism_only=True)
    return root


def clone(bundle, tmp_path):
    root = tmp_path / "run"
    shutil.copytree(bundle / "chain", root)
    shutil.copytree(bundle / "scripted-carry-upstream", tmp_path / "scripted-carry-upstream")
    return root


def test_imports_only_first_archive_event_state_and_accepted_cache_without_writing(bundle):
    root = bundle / "chain"
    before = hashes(bundle)
    data = load_carry_source(root, mechanism_only=True)
    assert hashes(bundle) == before
    assert not (root / "independent-audit.json").exists()
    assert set(data) == {"source_run", "source_files", "cases", "verification"}
    origins = {c["case"]: c for c in read(root / "source-data.json")["cases"]}
    for case in data["cases"]:
        first = read(root / case["prior_result_path"])
        second = read(root / case["case"] / "archive/step-001/result.json")
        assert case["history"] == origins[case["case"]]["history"] + [first["event"]]
        assert len(case["history"]) == 15
        assert case["state"] == first["after"] != second["after"]
        assert case["prior_event_id"] == first["event"]["id"]
        assert case["prior_reply_present"] and case["common_card_reply_present"] and case["closure_reply_present"]
        assert case["source_condition"] == "archive" and case["source_step"] == 0
        assert case["replay_message"] == {"day": second["current"]["day"], "text": second["current"]["user"]}
        assert set(case["replay_message"]) == {"day", "text"}
        assert second["event"] not in case["history"]
        assert case["prior_result_sha256"] == digest(root / case["prior_result_path"])
        assert case["cached_events"] == first["attempts"][0]["matched_events"]
        assert len(case["cache_provenance"]) == len(case["maintenance_provenance"]) == 1
        assert case["cache_provenance"][0]["receipt"] == first["attempts"][0]["receipt"]
        assert case["maintenance_provenance"][0]["receipt"] == first["attempts"][1]["receipt"]
        assert case["note_state_through_event_id"] == case["prior_event_id"]
        assert case["note_state_through_role"] == "user"
        assert case["note_state_excludes_prior_reply"]
        assert case["state_lag_events"] == []
        assert case["unreviewed_assistant_event_ids"] == [case["prior_event_id"]]
        for provenance in case["cache_provenance"] + case["maintenance_provenance"]:
            assert all(digest(root / name) == value for name, value in provenance["raw_call_sha256"].items())
        assert all(digest(root / name) == value for name, value in case["prior_raw_call_sha256"].items())
    verification = data["verification"]
    assert verification["audit_passed"] and verification["integrity_passed"]
    assert verification["source_is_mechanism_stub"] and not verification["provider_provenance_complete"]
    assert verification["checked_source_slots"] == 24
    assert len(verification["verifier_files"]) == 10
    repo = Path(__file__).resolve().parents[1]
    assert all(digest(repo / name) == value for name, value in verification["verifier_files"].items())
    assert any("archive/step-001" in name for name in data["source_files"])
    assert any("visible/step-001" in name for name in data["source_files"])
    assert all((root / name).resolve().is_relative_to(root.parent) and digest(root / name) == value
               for name, value in data["source_files"].items())
    assert hashes(root).items() <= data["source_files"].items()
    data["cases"][0]["cached_events"][0]["assistant"] = "caller mutation"
    cached_id = data["cases"][0]["cached_events"][0]["id"]
    assert next(e for e in data["cases"][0]["history"] if e["id"] == cached_id)["assistant"] != "caller mutation"
    assert read(root / data["cases"][0]["prior_result_path"])["attempts"][0]["matched_events"][0]["assistant"] != "caller mutation"


def test_cache_preserves_accepted_return_order_and_deduplicates_without_sorting(bundle):
    ordered = load_carry_source(bundle / "order", mechanism_only=True)
    duplicate = load_carry_source(bundle / "duplicate", mechanism_only=True)
    for case in ordered["cases"]:
        assert [e["id"] for e in case["cached_events"]] == [case["closure_event_id"], case["common_card_event_id"]]
        assert len(case["cache_provenance"]) == 2
        assert case["maintenance_provenance"] == []
        assert case["note_state_through_role"] == "assistant"
        assert case["note_state_through_event_id"] == case["history"][0]["id"]
    for case in duplicate["cases"]:
        assert [e["id"] for e in case["cached_events"]] == [case["common_card_event_id"]]
        assert len(case["cache_provenance"]) == 2


def test_write_and_recall_survive_missing_final_but_rejected_candidates_never_enter_cache(bundle):
    missing = load_carry_source(bundle / "write_then_fail", mechanism_only=True)
    for case in missing["cases"]:
        assert case["history"][-1]["assistant"] is None and not case["prior_reply_present"]
        assert case["cached_events"] and case["state"]["revision"] == 3
        assert case["maintenance_provenance"] and case["unreviewed_assistant_event_ids"] == []
    for name in ("invalid", "budget", "large/rejected"):
        loaded = load_carry_source(bundle / name, mechanism_only=True)
        for case in loaded["cases"]:
            assert case["cached_events"] == case["cache_provenance"] == case["maintenance_provenance"] == []
            assert case["state"]["revision"] == 2
            if name == "large/rejected":
                row = read(bundle / name / case["prior_result_path"])
                assert row["attempts"][0]["matched_events"] and row["attempts"][0]["receipt"] is None
                assert row["attempts"][0]["tool_feedback"]["status"] == "rejected"
            else:
                assert case["history"][-1]["assistant"] is None and not case["prior_reply_present"]
    with pytest.raises(ValueError, match="scripted data are not live"):
        load_carry_source(bundle / "chain")


@pytest.mark.parametrize("fault", ["unselected_second", "database", "source_escape", "wal"])
def test_rejects_damage_to_unselected_results_databases_or_dependency_boundary(bundle, tmp_path, fault):
    root = clone(bundle, tmp_path)
    if fault == "unselected_second":
        path = root / "paper_boats/visible/step-001/result.json"
        row = read(path)
        row["response_text"] = "Falsified output excluded from import but not from audit"
        write(path, row)
    elif fault == "database":
        with sqlite3.connect(root / "stores/visible/notes.sqlite") as db:
            state = json.loads(db.execute("SELECT state FROM attribution_states WHERE scope='paper_boats'").fetchone()[0])
            state["revision"] += 4
            db.execute("UPDATE attribution_states SET state=? WHERE scope='paper_boats'", (json.dumps(state),))
    elif fault == "source_escape":
        path = root / "source-data.json"
        source = read(path)
        source["source_files"]["../../outside.json"] = "0" * 64
        write(path, source)
        manifest = read(root / "manifest.json")
        manifest["source_data_sha256"] = digest(path)
        write(root / "manifest.json", manifest)
    else:
        (root / "stores/archive/notes.sqlite-wal").write_bytes(b"pending pages")
    with pytest.raises(ValueError):
        load_carry_source(root, mechanism_only=True)


def test_archived_code_never_executes_and_cached_auditor_is_not_trusted(bundle, tmp_path, monkeypatch):
    root = clone(bundle, tmp_path)
    archived = root / "source_snapshot/src/experience_loops/companion_grounding.py"
    archived.write_text(archived.read_text(encoding="utf-8") + '\nraise RuntimeError("archived code must not execute")\n', encoding="utf-8")
    manifest = read(root / "manifest.json")
    manifest["artifact_sha256"]["src/experience_loops/companion_grounding.py"] = digest(archived)
    manifest["source_sha256"]["companion_grounding.py"] = digest(archived)
    write(root / "manifest.json", manifest)
    fake = ModuleType("audit_companion_grounding")
    fake.audit = lambda *a, **k: pytest.fail("cached auditor must not execute")
    monkeypatch.setitem(sys.modules, "audit_companion_grounding", fake)
    loaded = load_carry_source(root, mechanism_only=True)
    assert len(loaded["cases"]) == 4
    assert sys.modules["audit_companion_grounding"] is fake
    assert loaded["source_files"][archived.relative_to(root).as_posix()] == digest(archived)
