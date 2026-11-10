"""Independent common-fork auditing; generated replies are scripted evidence."""

from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops import companion_revisit as study
from test_companion_revisit import RevisitScript, source as source_fixture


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
        yield importlib.import_module("audit_companion_revisit")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("revisit-audit")
    with pytest.MonkeyPatch.context() as patch:
        source, data = source_fixture.__wrapped__(root, patch)
        for origin in data["cases"]:
            history = origin["history"]
            origin.update(archive_through_event_id=history[-1]["id"], note_state_excludes_closure_reply=True,
                          state_lag_events=[e["id"] for e in history[1:]],
                          unreviewed_assistant_event_ids=[e["id"] for e in history[1:]], maintenance_provenance=[])
        for name, mode, cap in (("valid", "branch_write", 4096), ("missing", "write_then_fail", 4096),
                                ("recall", "recall_opening", 4096), ("budget", "direct", 1)):
            serial = 0

            def factory():
                nonlocal serial
                serial += 1
                return RevisitScript(mode, serial)

            study.evaluate_revisit(factory, root / name, source_dir=source, mechanism_only=True, context_bytes=cap)
    return root, source


def test_actual_forks_and_distinct_branch_transactions_reconstruct_read_only(bundle, auditor):
    root, source = bundle
    before = hashes(root)
    report = auditor.audit(root / "valid", source_dir=source, write_report=False)
    assert report["passed"] and report["integrity_passed"], report["failures"]
    assert not report["provider_provenance_complete"] and report["source_is_mechanism_stub"]
    assert report["recorded_turns"] == report["planned_turns"] == 20
    assert report["matched_feedback_pairs"] == 4
    assert report["counts"]["committed_reviews"] == 12
    assert report["model_calls"] == 32
    assert report["checks"]["namespace_actual_and_pending_dialogue"] == 3
    forks = read(root / "valid/forks.json")
    for fork in forks:
        common = read(root / "valid" / fork["common_result_path"])
        assert fork["state"] == common["after"] and fork["event"] == common["event"]
        for condition in study.CONDITIONS:
            feedback = read(root / "valid" / fork["case"] / condition / "step-000/result.json")
            followup = read(root / "valid" / fork["case"] / condition / "step-001/result.json")
            assert feedback["before"] == common["after"]
            assert followup["history"] == feedback["history"] + [feedback["event"]]
            assert followup["before"] == feedback["after"]
    assert hashes(root) == before


def test_write_then_missing_opening_and_zero_budget_still_retain_all_twenty_slots(bundle, auditor):
    root, source = bundle
    for name in ("missing", "budget"):
        report = auditor.audit(root / name, source_dir=source, write_report=False)
        assert report["passed"] and report["integrity_passed"], report["failures"]
        assert report["recorded_turns"] == len(report["planned_turn_outcomes"]) == 20
        if name == "missing":
            assert report["counts"]["committed_reviews"] == 4
            assert report["counts"]["usage"]["unknown_usage_calls"] == 4
            assert report["by_phase"]["opening"]["replies_returned"] == 0
            assert report["by_phase"]["feedback"]["replies_returned"] == 8
            for fork in read(root / name / "forks.json"):
                assert fork["event"]["assistant"] is None and fork["state"]["revision"] == 3
        else:
            assert report["model_calls"] == 0
            assert report["counts"]["budget_failed_turns"] == 20
            assert report["matched_feedback_pairs"] == 0
            assert not report["full_turn_schedule_completed"]


def test_common_recall_is_counted_but_is_not_carried_into_feedback(bundle, auditor):
    root, source = bundle
    report = auditor.audit(root / "recall", source_dir=source, write_report=False)
    assert report["passed"], report["failures"]
    assert report["counts"]["accepted_recalls"] == 4
    assert report["by_phase"]["feedback"]["accepted_recalls"] == 0
    for path in (root / "recall").glob("*/*/step-000/result.json"):
        row = read(path)
        assert row["calls"][0]["context"]["recalled"] == []
        assert "carried_event_ids" not in row["calls"][0]["context"]


@pytest.mark.parametrize("tamper", ["cross_branch", "fork", "database"])
def test_synchronized_branch_and_fork_forgery_cannot_replace_the_actual_common_trajectory(bundle, auditor, tmp_path, tamper):
    root, source = bundle
    out = tmp_path / tamper
    shutil.copytree(root / "valid", out)
    cid = "station_lights"
    if tamper == "fork":
        forks = read(out / "forks.json")
        fork = next(f for f in forks if f["case"] == cid)
        fork["state"] = read(out / cid / "evidence/step-000/result.json")["after"]
        write(out / "forks.json", forks)
        for condition in study.CONDITIONS:
            with sqlite3.connect(out / "stores" / condition / "notes.sqlite") as db:
                db.execute("UPDATE initiative_imports SET state=? WHERE scope=?", (json.dumps(fork["state"]), cid))
    elif tamper == "database":
        with sqlite3.connect(out / "stores/common/conversations.sqlite") as db:
            payload = json.loads(db.execute("SELECT payload FROM conversation_events WHERE scope=?", (cid,)).fetchone()[0])
            payload["assistant"] = "没有实际提交过的共同首答。"
            db.execute("UPDATE conversation_events SET payload=? WHERE scope=?", (json.dumps(payload), cid))
    else:
        foreign = read(out / cid / "evidence/step-000/result.json")
        path = out / cid / "opinion/step-001/result.json"
        row = read(path)
        assert row["history"][-1]["id"] == foreign["event"]["id"]
        assert row["history"][-1] != foreign["event"]
        row["history"][-1] = deepcopy(foreign["event"])
        row["before"] = row["after"] = deepcopy(foreign["after"])
        for attempt in row["attempts"]:
            attempt["before"] = attempt["after"] = deepcopy(foreign["after"])
            call = attempt["calls"][0]
            call["context"]["history"][-1] = deepcopy(foreign["event"])
            call["context"]["notes"] = deepcopy(foreign["after"])
            directory = path.parent / f"attempt-{attempt['index']:03d}"
            write(directory / "result.json", attempt)
            write(directory / "calls/call-0001.json", call)
        row["calls"] = [call for attempt in row["attempts"] for call in attempt["calls"]]
        write(path, row)
        with sqlite3.connect(out / "stores/opinion/notes.sqlite") as db:
            db.execute("UPDATE attribution_states SET state=? WHERE scope=?", (json.dumps(foreign["after"]), cid))
    report = auditor.audit(out, source_dir=source, write_report=False)
    assert not report["passed"] and not report["integrity_passed"]
    categories = {failure["category"] for failure in report["failures"]}
    assert categories & {"actual_opening_forks", "complete_turn_history_state_and_reply", "namespace_actual_and_pending_dialogue"}
