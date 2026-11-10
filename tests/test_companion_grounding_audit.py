"""Independent reconstruction tests; all generated replies are scripted only."""

from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops import companion_grounding as study
from experience_loops.models import LUNA_MODEL_ID, ScriptedModel
from test_companion_grounding import GroundScript, source as source_fixture


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


@pytest.fixture(scope="module")
def auditor():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        yield importlib.import_module("audit_companion_grounding")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("grounding-audit")
    with pytest.MonkeyPatch.context() as patch:
        source_dir = source_fixture.__wrapped__(root, patch)
        data = study.load_grounding_source(source_dir, mechanism_only=True)
        data["source_run"] = "scripted-grounding-source"
        data["verification"] = {"kind": "mechanism_only_source_stub"}
        for origin in data["cases"]:
            history = origin["history"]
            origin.update(common_card_reply_present=True, closure_reply_present=True,
                          archive_through_event_id=history[-1]["id"], note_state_through_role="assistant",
                          note_state_excludes_closure_reply=True, state_lag_events=[e["id"] for e in history[1:]],
                          unreviewed_assistant_event_ids=[e["id"] for e in history[1:]], maintenance_provenance=[])
        patch.setattr(study, "load_grounding_source", lambda *a, **k: deepcopy(data))
        for name, mode, cap in (("valid", "chain", 4096), ("missing", "write_then_fail", 4096),
                                ("rejected", "invalid_quote", 4096), ("budget", "chain", 1)):
            result = study.evaluate_grounding(lambda: GroundScript(mode), root / name, source_dir=source_dir,
                                              mechanism_only=True, context_bytes=cap)
            assert result["finished_turns"] == 24
    return root, source_dir


def test_accepted_chain_is_read_only_and_reconstructs_tool_execution_and_exposure(bundle, auditor):
    root, source = bundle
    before = hashes(root)
    report = auditor.audit(root / "valid", source_dir=source, write_report=False)
    assert report["passed"] and report["integrity_passed"], report["failures"]
    assert not report["provider_provenance_complete"] and report["source_is_mechanism_stub"]
    assert report["planned_turns"] == report["recorded_turns"] == 24
    assert report["counts"]["accepted_recalls"] == 4
    assert report["counts"]["committed_reviews"] == 8
    assert report["by_arm"]["notes"]["committed_reviews"] == 0
    assert report["visible_reference_first_call_complete_turns"] == 8
    archive = [r for r in report["planned_turn_outcomes"] if r["arm"] == "archive" and r["step"] == 0]
    assert all(not r["source_visibility"][0]["card_original_visible"] and r["source_visibility"][1]["card_original_visible"] for r in archive)
    assert hashes(root) == before
    with pytest.raises(ValueError, match="must not overwrite"):
        auditor.audit(root / "valid", source_dir=source, report_path=root / "valid/manifest.json")


def test_rejected_quotes_unknown_usage_and_zero_dispatch_are_retained_outcomes(bundle, auditor):
    root, source = bundle
    for name in ("missing", "rejected", "budget"):
        report = auditor.audit(root / name, source_dir=source, write_report=False)
        assert report["integrity_passed"] and report["passed"], (name, report["failures"])
        assert report["recorded_turns"] == 24
        assert len(report["planned_turn_outcomes"]) == 24
        if name == "missing":
            assert report["counts"]["committed_reviews"] == 8
            assert report["counts"]["usage"]["unknown_usage_calls"] == 16
            assert report["counts"]["usage"]["total_input_tokens"] is None
        elif name == "rejected":
            assert report["counts"]["review_attempts"] == 24
            assert report["counts"]["committed_reviews"] == 0
            assert report["counts"]["replies_returned"] == 24
        else:
            assert report["counts"]["calls"] == report["visible_reference_first_call_complete_turns"] == 0
            assert report["counts"]["budget_failed_turns"] == 24
            assert not report["full_turn_schedule_completed"]


@pytest.mark.parametrize("change", ["malformed", "cross_branch", "recall_result", "database"])
def test_independent_reconstruction_rejects_synchronized_rows_and_raw_calls(bundle, auditor, tmp_path, change):
    root, source = bundle
    out = tmp_path / change
    shutil.copytree(root / "valid", out)
    cid = study.grounding_cases()[0]["id"]
    if change == "database":
        with sqlite3.connect(out / "stores/notes/notes.sqlite") as db:
            state = json.loads(db.execute("SELECT state FROM attribution_states WHERE scope=?", (cid,)).fetchone()[0])
            state["revision"] += 1
            db.execute("UPDATE attribution_states SET state=? WHERE scope=?", (json.dumps(state), cid))
    else:
        arm, step, index = ("notes", 1, 0) if change == "cross_branch" else ("archive", 0, 0)
        row_path = out / cid / arm / f"step-{step:03d}/result.json"
        row = read(row_path)
        attempt = row["attempts"][index]
        if change == "malformed":
            # Synchronize all copies of an impossible decision; the independent
            # decoder must still reject it rather than trust stored row fields.
            attempt["decision"] = {"kind": "tool", "tool": "review_notes", "arguments": []}
            attempt["calls"][0]["response"]["decision"] = deepcopy(attempt["decision"])
        elif change == "cross_branch":
            other = read(out / cid / "archive/step-000/result.json")["event"]
            assert other["id"] == row["history"][-1]["id"]
            assert other != row["history"][-1]
            row["history"][-1] = deepcopy(other)
            attempt["calls"][0]["context"]["history"][-1] = deepcopy(other)
            attempt["exposure"]["actual_bytes"] = len(auditor.encoded(attempt["calls"][0]["context"]).encode("utf-8"))
            attempt["exposure"]["uncropped_bytes"] = attempt["exposure"]["actual_bytes"]
        else:
            # Fabricate a returned original after the accepted literal query,
            # then copy the same fake into the next context and all row copies.
            fake = deepcopy(attempt["matched_events"][0])
            fake["assistant"] = "《伪造的原卡》：从未实际写过。"
            attempt["matched_events"][0] = fake
            for later in row["attempts"][1:]:
                for event in later["calls"][0]["context"]["recalled"]:
                    if event["id"] == fake["id"]:
                        event["assistant"] = fake["assistant"]
        row["calls"] = [call for item in row["attempts"] for call in item["calls"]]
        write(row_path, row)
        for item in row["attempts"]:
            directory = row_path.parent / f"attempt-{item['index']:03d}"
            write(directory / "result.json", item)
            write(directory / "calls/call-0001.json", item["calls"][0])
    try:
        report = auditor.audit(out, source_dir=source, write_report=False)
    except (ValueError, TypeError, KeyError):
        assert change == "malformed"
    else:
        assert report["integrity_passed"] is False
        assert report["passed"] is False


def test_scripted_source_cannot_support_a_live_claim(bundle, auditor, tmp_path):
    root, source = bundle
    out = tmp_path / "forged-live"
    shutil.copytree(root / "valid", out)
    manifest = read(out / "manifest.json")
    manifest.update(model=LUNA_MODEL_ID, reasoning_effort="low")
    write(out / "manifest.json", manifest)
    try:
        report = auditor.audit(out, source_dir=source, write_report=False)
    except (ValueError, FileNotFoundError):
        pass
    else:
        assert not report["passed"] and not report["source_is_mechanism_stub"]
