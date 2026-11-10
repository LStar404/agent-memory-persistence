"""Scripted whole-run audit regressions; none are live behavioral evidence."""

from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops import companion_intention_activity as study
from experience_loops.models import ModelError, ScriptedModel


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/audit_companion_intention_activity.py"
SPEC = importlib.util.spec_from_file_location("intention_activity_audit_under_test", SCRIPT)
auditor = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(auditor)


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def observe(root, checkpoint_sha256):
    assert not list(root.glob("origin-*/linked/step-003/result.json"))
    checkpoints = auditor.read(root / "checkpoints.json")
    origins = {}
    for origin, checkpoint in checkpoints.items():
        state = checkpoint["state"]
        origins[origin] = {"state_sha256": study.digest(state),
            "expression_event_ids": [event["id"] for event in state["memory"]["events"] if event["kind"] != "source"],
            "interpretation": "Scripted mechanism coverage; no semantic finding.", "nulls": [],
            "relevance": {change: {"classification": "undetermined", "reason": "No semantic assessment in this fixture."}
                          for change in ("reverse", "serial")}}
    write(root / "checkpoint-observation.json", {"checkpoint_sha256": checkpoint_sha256,
          "later_outputs_seen": False, "origins": origins, "kind": "scripted mechanism observer, not semantic evidence"})


class ActivityScript:
    def __init__(self, mode="normal"):
        self.mode = mode

    def generate(self, context, max_output_tokens):
        opportunity = max(event["source"]["number"] for event in context["events"]
                          if event["kind"] == "source" and event["source"].get("kind") == "opportunity")
        index = 3 - context["calls_left"]
        intent = sorted((event for event in context["events"] if event["kind"] == "intention"),
                        key=lambda event: event["sequence"])
        latest = intent[-1] if intent else None
        tool, args = "end_activity", {"reason": "机制终结，不代表情绪。"}
        if self.mode == "missing" and opportunity == 1 and index == 1:
            raise ModelError("Scripted unknown after durable intention", metadata={"provider_outcome": "unknown"})
        if self.mode == "overflow" and opportunity == 1:
            tool, args = "intend", {"text": "长" * 2000}
        elif self.mode == "missing" and opportunity == 1 and index == 0:
            tool, args = "intend", {"text": "可撤回的实际记录。"}
        elif self.mode == "invalid":
            if index == 0:
                tool, args = "appraise", {"text": "错误使用内层ID。", "refs": ["record-000001"]}
            elif index == 1:
                tool, args = "appraise", {"text": "没有来源引用也能记录当前评价。", "refs": []}
        elif self.mode == "normal":
            if opportunity == 1:
                tool, args = [("set_card", {"card": "a", "text": "甲😀\n"}),
                              ("set_card", {"card": "b", "text": "乙\n\n终"}),
                              ("intend", {"text": "让两句有次序。", "scope": "这两张卡", "refs": []})][index]
            elif opportunity == 2 and index == 0:
                tool, args = "appraise", {"text": "第二句收束。", "refs": ["event-000003"]}
            elif opportunity == 2 and index == 1:
                tool, args = "revise_intention", {"id": latest["intention_id"], "base_version": latest["version"], "scope": "当前短作"}
            elif opportunity == 3 and index == 0:
                tool, args = "interpret", {"text": "这可以是一问一答。"}
            elif opportunity == 3 and index == 1:
                tool, args = "revise_intention", {"id": latest["intention_id"], "base_version": latest["version"], "status": "paused"}
            elif opportunity == 4 and index == 0:
                tool, args = "revise_intention", {"id": latest["intention_id"], "base_version": latest["version"], "status": "active", "reason": "重新尝试"}
            elif opportunity == 4 and index == 1:
                tool, args = "arrange", {"order": list(reversed(context["export"]["order"]))}
            elif opportunity == 5 and index == 0:
                tool, args = "recall", {"event_id": "event-000002"}
            elif opportunity == 5 and index == 1:
                tool, args = "set_card", {"card": "a", "text": context["cards"]["a"]["text"]}
        decision = {"kind": "tool", "tool": tool, "arguments": args, "evidence_ids": ["diagnostic-only-unknown"]}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    base = tmp_path_factory.mktemp("intention-activity-audit")
    for mode in ("normal", "missing", "invalid", "budget", "overflow", "no_intent"):
        # A larger explicitly scripted budget exercises deep version and recall
        # mechanics; other fixtures exercise the actual 4096-byte rule.
        cap = 12000 if mode == "normal" else 1 if mode == "budget" else 4096
        study.evaluate_intention_activity(lambda mode=mode: ActivityScript(mode), base / mode,
            mechanism_only=True, context_bytes=cap, checkpoint_observer=observe)
    return base


def checked(bundle, mode):
    report = auditor.audit(bundle / mode, write_report=False)
    assert report["passed"] and report["integrity_passed"], report["failures"][:8]
    assert report["planned_positions"] == report["recorded_positions"] == report["positions"] == 36
    assert report["source_is_mechanism_stub"] and not report["provider_provenance_complete"]
    assert report["source_dependency_sha256"] == {}
    return report


def clone(bundle, tmp_path, mode="normal"):
    path = tmp_path / "tampered"
    shutil.copytree(bundle / mode, path)
    return path


def test_full_replay_versions_real_exports_recall_and_stable_actor_inventory(bundle):
    report = checked(bundle, "normal")
    assert report["counts"]["new_intentions"] == 4
    assert report["counts"]["intention_revisions"] == 16
    assert report["counts"]["actions"]["recall"] == 8
    assert report["counts"]["terminals"]["host_budget_end"] == 4
    assert report["calls"] == 92
    assert "fork-inputs.json" in report["audited_run_file_sha256"]
    assert "intention.sqlite" in report["audited_run_file_sha256"]
    write(bundle / "normal/semantic-postrun.json", {"not_actor_evidence": True})
    assert auditor.audit(bundle / "normal", write_report=False) == report


@pytest.mark.parametrize("mode", ["missing", "invalid", "budget", "overflow", "no_intent"])
def test_failures_null_formation_and_no_contrast_remain_in_complete_denominator(bundle, mode):
    report = checked(bundle, mode)
    if mode == "missing":
        assert report["counts"]["new_intentions"] == report["counts"]["unknown_calls"] == 4
        assert report["counts"]["terminals"]["missing"] == 4
        assert report["counts"]["usage"]["total_input_tokens"] is None
    elif mode == "invalid":
        assert report["counts"]["new_intentions"] == 0 and report["counts"]["rejected"] == 36
        assert report["counts"]["expression_records"]["appraisal"] == 36
    elif mode == "budget":
        assert report["calls"] == 0 and report["counts"]["terminals"]["input_budget_exceeded"] == 36
    elif mode == "overflow":
        assert report["calls"] == report["counts"]["new_intentions"] == 4
        assert report["counts"]["terminals"]["input_budget_exceeded"] == 36
    else:
        assert report["calls"] == 36 and report["counts"]["new_intentions"] == 0
        comparisons = auditor.read(bundle / mode / "first-fork-comparison.json")
        assert all(item["order_equal"] and item["same_event_fields"] for item in comparisons.values())


def test_synchronized_context_and_pair_forgery_cannot_introduce_hidden_source(bundle, tmp_path):
    root = clone(bundle, tmp_path)
    path = root / "origin-01/linked/step-003/result.json"
    row = auditor.read(path)
    attempt = row["attempts"][0]
    changed = deepcopy(attempt["context"])
    source = next(event for event in changed["events"] if event["kind"] == "source")
    source["source"]["unauthored"] = "inserted source story"
    attempt["context"] = changed
    attempt["calls"][0]["context"] = deepcopy(changed)
    row["calls"][0]["context"] = deepcopy(changed)
    attempt["pair"]["contexts"]["linked"] = deepcopy(changed)
    write(path.parent / "attempt-000/calls/call-0001.json", attempt["calls"][0])
    write(path.parent / "attempt-000/result.json", attempt)
    write(path, row)
    report = auditor.audit(root, write_report=False)
    assert not report["integrity_passed"]
    assert "exact_working_context" in {f["category"] for f in report["failures"]}


@pytest.mark.parametrize("target", ["database", "export", "checkpoint", "gate"])
def test_independent_state_export_fork_and_observation_gate_bindings_reject_tampering(bundle, tmp_path, target):
    root = clone(bundle, tmp_path)
    if target == "database":
        with sqlite3.connect(root / "intention.sqlite") as db:
            scope, raw = db.execute("SELECT scope,state FROM branches WHERE scope LIKE '%linked' LIMIT 1").fetchone()
            state = json.loads(raw)
            state["memory"]["events"][1]["source"]["arguments"]["text"] = "cross-branch substituted body"
            db.execute("UPDATE branches SET state=? WHERE scope=?", (json.dumps(state), scope))
    elif target == "export":
        (root / "origin-01/linked/step-003/final-export/reading-page.txt").write_text("not actually saved", encoding="utf-8")
    elif target == "checkpoint":
        data = auditor.read(root / "fork-inputs.json")
        data["origin-01"]["contexts"]["linked"]["cards"]["a"]["text"] = "unseen branch output"
        write(root / "fork-inputs.json", data)
    else:
        data = auditor.read(root / "checkpoint-observation.json")
        data["later_outputs_seen"] = True
        write(root / "checkpoint-observation.json", data)
    report = auditor.audit(root, write_report=False)
    assert not report["integrity_passed"]


def test_missing_assigned_result_is_not_silently_removed_from_denominator(bundle, tmp_path):
    root = clone(bundle, tmp_path)
    (root / "origin-04/chronological/step-005/result.json").unlink()
    report = auditor.audit(root, write_report=False)
    assert not report["passed"] and report["recorded_positions"] == 35 and report["planned_positions"] == 36


def test_extra_unassigned_raw_call_is_not_ignored(bundle, tmp_path):
    root = clone(bundle, tmp_path)
    raw = next((root / "origin-01").rglob("call-*.json"))
    shutil.copyfile(raw, root / "call-unassigned.json")
    report = auditor.audit(root, write_report=False)
    assert not report["integrity_passed"]
    assert "global_raw_call_coverage" in {failure["category"] for failure in report["failures"]}
