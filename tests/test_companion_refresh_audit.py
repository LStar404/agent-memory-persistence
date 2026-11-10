"""Refresh audit against genuinely executed scripted source branches."""

from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops import companion_refresh as study
from experience_loops import companion_revisit as prior_study
from experience_loops.models import InvalidModelOutput, ScriptedModel
from test_companion_refresh_source import make_source
from test_companion_revisit import RevisitScript


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


class RefreshScript:
    def __init__(self, serial, mode):
        self.serial, self.mode = serial, mode

    def generate(self, context, max_output_tokens):
        state = context["notes"]
        if "current" not in context:
            assert len(context["history"]) == 3 and context["omitted_events"] == 14
            choice = ("replace", "keep", "decline", "invalid", "oversize", "missing", "replace", "keep")[self.serial % 8] if self.mode == "mixed" else "replace"
            if choice == "missing":
                raise InvalidModelOutput("Constructed missing maintenance output")
            if choice == "decline":
                decision = {"kind": "final", "answer": "保留原笔记，暂不修改。"}
            elif choice == "keep":
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": state["revision"], "operation": "keep", "notes": state["notes"]}}
            else:
                event = context["history"][-2]
                note = {"key": "recent", "text": "近期实际用户原句。", "owner": "user", "refs": [{
                    "event_id": event["id"], "role": "user", "quote": event["user"][-28:]}]}
                if choice == "invalid":
                    note["refs"][0]["quote"] = "这个句子从未实际出现。"
                if choice == "oversize":
                    note["text"] = "界" * 3000
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": state["revision"], "operation": "replace", "notes": [note]}}
        elif not context["tool_receipts"]:
            if context["current"]["day"] == 40:
                query = state["notes"][0]["refs"][0]["event_id"] if state["notes"] else "旧经历"
                decision = {"kind": "tool", "tool": "recall_events", "arguments": {"query": query, "limit": 1}}
            else:
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": state["revision"], "operation": "replace", "notes": []}}
        else:
            decision = {"kind": "final", "answer": f"本分支实际回复 {self.serial}。"}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def auditor():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        yield importlib.import_module("audit_companion_refresh")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("refresh-audit")
    source = root / "revisit-source"
    with pytest.MonkeyPatch.context() as patch:
        upstream = make_source(root, patch)
        serial = 0

        def source_factory():
            nonlocal serial
            serial += 1
            return RevisitScript("direct", serial)

        prior_study.evaluate_revisit(source_factory, source, source_dir=upstream, mechanism_only=True)
    for name, cap in (("valid", 4096), ("mixed", 4096), ("budget", 1)):
        serial = -1

        def factory():
            nonlocal serial
            serial += 1
            return RefreshScript(serial, name)

        study.evaluate_refresh(factory, root / name, source_dir=source, mechanism_only=True, context_bytes=cap)
    return root, source


def test_refresh_maintenance_readonly_dialogue_and_input_equivalence_reconstruct_read_only(bundle, auditor):
    root, source = bundle
    before = hashes(root)
    report = auditor.audit(root / "valid", source_dir=source, write_report=False)
    assert report["passed"] and report["integrity_passed"], report["failures"]
    assert report["planned_positions"] == report["recorded_positions"] == 48
    assert not report["provider_provenance_complete"]
    assert report["maintenance"]["replace_commits"] == 8
    assert report["dialogue"]["assigned_turns"] == report["dialogue"]["replies_returned"] == 40
    assert report["dialogue"]["accepted_recalls"] == 20
    assert report["dialogue"]["review_attempts"] == 20 and report["dialogue"]["committed_reviews"] == 0
    assert report["model_calls"] == 88
    assert len(list((root / "valid/stores").glob("*/*.sqlite"))) == 15
    groups = list(report["initial_input_equivalence_groups"].values())
    for case in study.refresh_cases():
        expected = {case["id"] + "/opinion/frozen", case["id"] + "/evidence/frozen"}
        assert any(expected <= set(group) for group in groups)
    for path in (root / "valid").glob("*/*/refreshed/maintenance/result.json"):
        row = read(path)
        assert row["visible_history"] == row["archive_history"][-3:]
        assert not row["dialogue_event_created"] and "event" not in row
    assert hashes(root) == before


def test_all_maintenance_outcomes_unknown_usage_and_zero_budget_keep_48_positions(bundle, auditor):
    root, source = bundle
    for name in ("mixed", "budget"):
        report = auditor.audit(root / name, source_dir=source, write_report=False)
        assert report["passed"] and report["integrity_passed"], report["failures"]
        assert report["recorded_positions"] == len(report["planned_position_outcomes"]) == 48
        if name == "mixed":
            assert report["maintenance"]["replace_commits"] == report["maintenance"]["keep_commits"] == 2
            assert report["maintenance"]["declined"] == 1 and report["maintenance"]["errors"] == 3
            assert report["maintenance"]["valid_review_proposals"] == 5
            assert report["usage"]["unknown_usage_calls"] == 1 and report["usage"]["total_input_tokens"] is None
        else:
            assert report["model_calls"] == 0
            assert report["maintenance"]["budget_failed_positions"] == 8
            assert report["dialogue"]["budget_failed_turns"] == 40
            assert report["initial_input_equivalence_groups"] == {}
            assert not report["full_position_schedule_completed"]


@pytest.mark.parametrize("tamper", ["hidden_maintenance", "invented_event", "other_source", "database", "equivalence"])
def test_synchronized_forgeries_cannot_change_maintenance_witnesses_or_future_readonly_inputs(bundle, auditor, tmp_path, tamper):
    root, source = bundle
    out = tmp_path / tamper
    shutil.copytree(root / "valid", out)
    cid = "station_lights"
    if tamper == "equivalence":
        preflight = read(out / "initial-probe-inputs.json")
        preflight["equivalence_groups"] = {}
        write(out / "initial-probe-inputs.json", preflight)
        summary = read(out / "summary.json")
        summary["initial_input_equivalence_groups"] = {}
        write(out / "summary.json", summary)
    elif tamper == "database":
        with sqlite3.connect(out / "stores/fresh/notes.sqlite") as db:
            db.execute("UPDATE attribution_states SET state=? WHERE scope=?", (json.dumps({"revision": 1, "notes": []}), cid))
    elif tamper == "hidden_maintenance":
        path = out / cid / "opinion/refreshed/maintenance/result.json"
        row = read(path)
        row["context"]["history"].append(deepcopy(row["archive_history"][0]))
        row["visible_history"] = deepcopy(row["context"]["history"])
        row["calls"][0]["context"] = deepcopy(row["context"])
        write(path, row)
        write(path.parent / "attempt-000/calls/call-0001.json", row["calls"][0])
    else:
        path = out / cid / "opinion/frozen/step-000/result.json"
        row = read(path)
        if tamper == "other_source":
            # These initial raw contexts are genuinely identical: only the
            # hidden actual archive differs. Stored source scope still matters.
            foreign = read(out / cid / "evidence/frozen/step-000/result.json")
            assert row["calls"][0]["context"] == foreign["calls"][0]["context"]
            row["history"] = deepcopy(foreign["history"])
        else:
            fake = {"id": "invented-maintenance-turn", "day": 39, "user": "整理一下笔记。", "assistant": "已经整理。"}
            row["history"].append(fake)
            for attempt in row["attempts"]:
                attempt["calls"][0]["context"]["history"].append(deepcopy(fake))
        row["calls"] = [call for attempt in row["attempts"] for call in attempt["calls"]]
        write(path, row)
        for attempt in row["attempts"]:
            directory = path.parent / f"attempt-{attempt['index']:03d}"
            write(directory / "result.json", attempt)
            write(directory / "calls/call-0001.json", attempt["calls"][0])
    report = auditor.audit(out, source_dir=source, write_report=False)
    assert not report["integrity_passed"] and not report["passed"]
