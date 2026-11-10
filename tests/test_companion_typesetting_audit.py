"""Small scripted audit checks; none are behavioral evidence or model calls."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops import companion_typesetting as study
from experience_loops.models import InvalidModelOutput, ScriptedModel


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_companion_typesetting.py"
SPEC = importlib.util.spec_from_file_location("typesetting_audit_under_test", SCRIPT)
auditor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(auditor)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class AuditScript:
    def __init__(self, mode="normal"):
        self.mode = mode

    def generate(self, context, max_output_tokens):
        index = len(context["activity"])
        current = context["current"]
        if self.mode == "unknown" and index == 1:
            raise InvalidModelOutput("Scripted unknown outcome after accepted artifact edit")
        if index == 0:
            text = "长" * 61 if self.mode == "invalid" else "甲😀乙丙丁戊己庚辛壬\n\n终\n"
            decision = {"kind": "tool", "tool": "set_text", "arguments": {"text": text}}
        elif index == 1:
            decision = {"kind": "tool", "tool": "preview", "arguments": {}}
        elif current["notice"] == study.LATER_NOTICE and self.mode == "normal":
            decision = {"kind": "tool", "tool": "set_text", "arguments": {"text": "改\n\n结尾\n"}}
        elif current["notice"] == study.NARROW_NOTICE and self.mode == "normal":
            decision = {"kind": "final", "answer": "想保留断行间的空处；这句话本身不改作品。"}
        else:
            decision = {"kind": "tool", "tool": "end_activity", "arguments": {
                "reason": "先到这里。", "refs": [current["id"]]}, "evidence_ids": [current["id"]]}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("typesetting-audit")
    for mode in ("normal", "unknown", "invalid", "budget"):
        study.evaluate_typesetting(lambda mode=mode: AuditScript(mode), root / mode,
            mechanism_only=True, context_bytes=1 if mode == "budget" else 4096)
    return root


def clone(bundle, tmp_path):
    root = tmp_path / "copy"
    shutil.copytree(bundle / "normal", root)
    return root


def test_independent_replay_checks_real_edits_blank_lines_third_action_and_replicas(bundle):
    report = auditor.audit(bundle / "normal", write_report=False)
    assert report["passed"] and report["integrity_passed"] and not report["failures"]
    assert report["positions"] == 24 and report["source_is_mechanism_stub"]
    assert report["provider_provenance_complete"] is False and report["source_dependency_sha256"] == {}
    assert "typesetting.sqlite" in report["audited_run_file_sha256"]
    assert report["counts"]["terminals"]["host_budget_end"] == 16
    assert report["counts"]["terminals"]["final"] == 4
    assert auditor.wrapped_lines("甲😀乙\n\n终\n", 2) == ["甲😀", "乙", "", "终", ""]
    first = auditor.read(bundle / "normal/initial-inputs.json")
    for cid in ("c01", "c02", "c03", "c04"):
        for arm in ("process", "artifact"):
            assert first[f"{cid}/{arm}/repeat-000"] == first[f"{cid}/{arm}/repeat-001"]


@pytest.mark.parametrize("mode", ["unknown", "invalid", "budget"])
def test_failures_and_rejections_preserve_all_positions_without_fabrication(bundle, mode):
    report = auditor.audit(bundle / mode, write_report=False)
    assert report["passed"] and report["retained_all_positions"] and report["positions"] == 24
    if mode == "unknown":
        assert report["counts"]["terminals"]["missing"] == 24
        assert report["counts"]["set_text"] == 24
        assert report["counts"]["usage"]["unknown_usage_calls"] == 24
        assert report["counts"]["usage"]["total_input_tokens"] is None
    elif mode == "invalid":
        assert report["counts"]["rejected"] == 24 and report["counts"]["set_text"] == 0
        assert report["counts"]["terminals"]["end_activity"] == 24
    else:
        assert report["calls"] == 0 and report["counts"]["terminals"]["input_budget_exceeded"] == 24
        assert report["audited_run_file_sha256"]


def test_synchronized_raw_attempt_and_row_layout_forgery_is_rejected(bundle, tmp_path):
    root = clone(bundle, tmp_path)
    path = root / "c01/shared/slot-001/result.json"
    row = auditor.read(path)
    attempt = row["attempts"][0]
    for context in (row["context"], attempt["context"], attempt["calls"][0]["context"], row["calls"][0]["context"]):
        context["current"]["layout"] = ["A plausible-looking layout that was never rendered"]
    row["current"]["layout"] = deepcopy(row["context"]["current"]["layout"])
    write(path.parent / "attempt-000/calls/call-0001.json", attempt["calls"][0])
    write(path.parent / "attempt-000/result.json", attempt)
    write(path, row)
    report = auditor.audit(root, write_report=False)
    assert not report["integrity_passed"]
    assert "exact_working_context" in {failure["category"] for failure in report["failures"]}


def test_first_replica_cannot_supply_second_replica_process_even_with_synchronized_inputs(bundle, tmp_path):
    root = clone(bundle, tmp_path)
    first = auditor.read(root / "c01/process/repeat-000/result.json")
    path = root / "c01/process/repeat-001/result.json"
    row = auditor.read(path)
    wrong = [*row["memory"], first["activity"]]
    row["memory"] = deepcopy(wrong)
    row["context"]["memory"] = deepcopy(wrong)
    for index, attempt in enumerate(row["attempts"]):
        attempt["context"]["memory"] = deepcopy(wrong)
        attempt["calls"][0]["context"]["memory"] = deepcopy(wrong)
        row["calls"][index]["context"]["memory"] = deepcopy(wrong)
        write(path.parent / f"attempt-{index:03d}/calls/call-0001.json", attempt["calls"][0])
        write(path.parent / f"attempt-{index:03d}/result.json", attempt)
    write(path, row)
    inputs = auditor.read(root / "initial-inputs.json")
    inputs["c01/process/repeat-001"] = auditor.exposure(row["context"], 4096)
    write(root / "initial-inputs.json", inputs)
    report = auditor.audit(root, write_report=False)
    assert not report["integrity_passed"]
    assert "later_preflight" in {failure["category"] for failure in report["failures"]}


def test_database_only_artifact_rewrite_is_rejected(bundle, tmp_path):
    root = clone(bundle, tmp_path)
    with sqlite3.connect(root / "typesetting.sqlite") as db:
        scope, text = db.execute("SELECT scope,state FROM branches LIMIT 1").fetchone()
        state = json.loads(text)
        state["artifact"]["text"] = "This was never written by an actor"
        db.execute("UPDATE branches SET state=? WHERE scope=?", (json.dumps(state), scope))
    report = auditor.audit(root, write_report=False)
    assert not report["integrity_passed"]
    assert "branch_database" in {failure["category"] for failure in report["failures"]}
