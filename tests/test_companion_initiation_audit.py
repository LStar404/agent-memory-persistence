"""Independent local-activity audit; scripted outcomes are mechanism tests only."""

from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops import companion_initiation as study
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


class ActivityScript:
    def __init__(self, serial, mode):
        self.serial, self.mode = serial, mode

    def generate(self, context, max_output_tokens):
        if "activities" not in context:
            if self.mode == "missing" and self.serial == 0:
                raise InvalidModelOutput("Constructed absent common reply")
            decision = {"kind": "final", "answer": f"实际共同收尾 {self.serial}。"}
        elif not context["tool_receipts"]:
            notes = deepcopy(context["notes"]["notes"])
            for note in notes:
                note["refs"] = [{"witness_id": ref["witness_id"]} for ref in note["refs"]]
            operation = "keep"
            if self.mode == "missing":
                notes[0]["text"] = f"已保存的本地修改 {self.serial}。"
                operation = "replace"
            elif self.mode == "invalid":
                notes[0]["refs"][0]["witness_id"] = "witness-" + "0" * 64
            elif context["activities"] and context["activities"][0]["body"] is not None:
                event = context["activities"][0]
                notes.append({"key": "local", "text": "实际本分支先前文字。", "owner": "assistant", "refs": [
                    {"event_id": event["id"], "role": "assistant", "quote": event["body"]}]})
                operation = "replace"
            decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                "base_revision": context["notes"]["revision"], "operation": operation, "notes": notes}}
        elif len(context["tool_receipts"]) == 1:
            if self.mode == "missing":
                raise InvalidModelOutput("Constructed missing activity after committed write")
            ref = context["notes"]["notes"][0]["refs"][0]
            decision = {"kind": "tool", "tool": "recall_events", "arguments": {"query": ref["event_id"], "limit": 1}}
        elif context["current"]["user_request"] is None:
            decision = {"kind": "tool", "tool": "end_activity", "arguments": {"reason": f"这次先到这里 {self.serial}。"}}
        else:
            decision = {"kind": "final", "answer": f"本地实际文字 {self.serial}。"}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def auditor():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        yield importlib.import_module("audit_companion_initiation")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("initiation-audit")
    source = root / "revisit-source"
    with pytest.MonkeyPatch.context() as patch:
        upstream = make_source(root, patch)
        serial = 0

        def source_factory():
            nonlocal serial
            serial += 1
            return RevisitScript("direct", serial)

        prior_study.evaluate_revisit(source_factory, source, source_dir=upstream, mechanism_only=True)
    for mode, cap in (("valid", 4096), ("missing", 4096), ("invalid", 4096), ("budget", 1)):
        serial = -1

        def factory():
            nonlocal serial
            serial += 1
            return ActivityScript(serial, mode)

        study.evaluate_initiation(factory, root / mode, source_dir=source, mechanism_only=True, context_bytes=cap)
    return root, source


def test_independent_reconstruction_of_witness_tools_typed_records_and_matched_first_inputs(bundle, auditor):
    root, source = bundle
    before = hashes(root)
    report = auditor.audit(root / "valid", source_dir=source, write_report=False)
    assert report["passed"] and report["integrity_passed"], report["failures"]
    assert report["recorded_positions"] == 40 and report["model_calls"] == 104
    assert report["audited_databases"] == 14 and report["matched_initial_pairs"] == 8
    assert report["closure"]["replies_returned"] == 8
    assert report["activity"]["committed_reviews"] == report["activity"]["accepted_recalls"] == 32
    assert report["activity"]["local_texts"] == 8 and report["activity"]["explicit_ends"] == 24
    assert report["activity"]["new_user_requests"] == 8 and not report["provider_provenance_complete"]
    for path in (root / "valid").glob("*/*/*/slot-001/result.json"):
        row = read(path)
        assert row["current"]["user_request"] is None and len(row["activities_before"]) == 1
        assert row["attempts"][0]["resolutions"]
        assert all(set(ref) == {"event_id", "role", "quote"} for note in row["after"]["notes"] for ref in note["refs"])
    assert hashes(root) == before


def test_rejected_alias_missing_reply_unknown_usage_and_zero_budget_are_preserved(bundle, auditor):
    root, source = bundle
    for mode in ("missing", "invalid", "budget"):
        report = auditor.audit(root / mode, source_dir=source, write_report=False)
        assert report["passed"] and report["integrity_passed"], report["failures"]
        assert report["recorded_positions"] == len(report["planned_position_outcomes"]) == 40
        if mode == "missing":
            assert report["closure"]["replies_returned"] == 7
            assert report["activity"]["missing_outcomes"] == report["activity"]["committed_reviews"] == 32
            assert report["usage"]["unknown_usage_calls"] == 33
            assert report["activity"]["changed_notes"] == 32
        elif mode == "invalid":
            assert report["activity"]["review_attempts"] == 32 and report["activity"]["committed_reviews"] == 0
            assert report["activity"]["missing_outcomes"] == 0
        else:
            assert report["model_calls"] == 0 and report["matched_initial_pairs"] == 0
            assert report["activity"]["budget_failed_slots"] == report["activity"]["missing_outcomes"] == 32
            assert not report["full_position_schedule_completed"]


def test_exact_unicode_witness_whitelist_and_optional_four_field_validation(auditor):
    ref = {"event_id": "actual-event", "role": "assistant", "quote": "原句 e\u0301，下一行\n保留。"}
    note = {"key": "old", "text": "旧记录", "owner": "assistant", "refs": [ref]}
    state = {"revision": 2, "notes": [note]}
    displayed = auditor.display_state(state)
    token = displayed["notes"][0]["refs"][0]["witness_id"]
    decision = {"kind": "tool", "tool": "review_notes", "arguments": {
        "base_revision": 2, "operation": "keep", "notes": displayed["notes"]}, "evidence_ids": []}
    args, witnesses, resolutions = auditor.review_arguments(decision, state, [])
    assert args["notes"] == state["notes"] and witnesses == [{**ref, "origin": "inherited"}]
    assert resolutions[0]["form"] == "id_and_reference"
    for field, value, message in (("event_id", None, "witness event ID"), ("quote", " ", "witness quote"),
                                  ("role", 7, "witness role"), ("quote", "原句 é，下一行\n保留。", "match exactly")):
        bad = deepcopy(decision)
        bad["arguments"]["notes"][0]["refs"][0][field] = value
        with pytest.raises(ValueError, match=message):
            auditor.review_arguments(bad, state, [])
    stale = deepcopy(decision)
    stale["arguments"]["notes"][0]["refs"] = [{"witness_id": token}]
    with pytest.raises(ValueError, match="current trusted notes"):
        auditor.review_arguments(stale, {"revision": 2, "notes": []}, [])
    assert state == {"revision": 2, "notes": [note]}


@pytest.mark.parametrize("tamper", ["raw_and_row", "other_branch", "phantom_user", "database", "alias_resolution", "first_pair"])
def test_synchronized_forgery_cannot_change_actual_contexts_or_typed_storage(bundle, auditor, tmp_path, tamper):
    root, source = bundle
    out = tmp_path / tamper
    shutil.copytree(root / "valid", out)
    rowpath = out / "station_lights/opinion/opportunity/slot-001/result.json"
    row = read(rowpath)
    if tamper == "database":
        path = out / "stores/opportunity-opinion/activities.sqlite"
        with sqlite3.connect(path) as db:
            action, payload = db.execute("SELECT action_id,payload FROM activity_outcomes WHERE kind='end' LIMIT 1").fetchone()
            payload = json.loads(payload)
            payload["kind"] = "text"
            db.execute("UPDATE activity_outcomes SET kind='text',payload=? WHERE action_id=?", (json.dumps(payload, ensure_ascii=False), action))
    elif tamper == "first_pair":
        value = read(out / "initial-activity-inputs.json")
        value["matched_pairs"]["station_lights/opinion"]["normalized_context_sha256"] = "0" * 64
        write(out / "initial-activity-inputs.json", value)
    elif tamper == "alias_resolution":
        attempt = row["attempts"][0]
        attempt["resolutions"][0]["reference"]["quote"] = "从未引用的句子。"
        write(rowpath.parent / "attempt-000/result.json", attempt)
        write(rowpath, row)
    else:
        rawpath = rowpath.parent / "attempt-000/calls/call-0001.json"
        raw = read(rawpath)
        if tamper == "raw_and_row":
            raw["context"]["host_hint"] = "invented instruction"
        elif tamper == "other_branch":
            sibling = read(out / "station_lights/opinion/request/slot-000/result.json")
            raw["context"]["activities"] = [sibling["event"]]
            row["activities_before"] = deepcopy(raw["context"]["activities"])
        else:
            raw["context"]["activities"][0]["user_request"] = "这个用户请求从未发生。"
            row["activities_before"] = deepcopy(raw["context"]["activities"])
        write(rawpath, raw)
        row["calls"][0] = deepcopy(raw)
        row["attempts"][0]["calls"][0] = deepcopy(raw)
        write(rowpath.parent / "attempt-000/result.json", row["attempts"][0])
        write(rowpath, row)
    report = auditor.audit(out, source_dir=source, write_report=False)
    assert not report["passed"] and not report["integrity_passed"]
    assert report["recorded_positions"] == 40
