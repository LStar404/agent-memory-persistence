"""Carry auditing uses an actually executed scripted source, never live calls."""

from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops import companion_carry as study
from experience_loops import companion_grounding as source_study
from experience_loops.models import InvalidModelOutput, ScriptedModel
from test_companion_carry_source import CarryScript as GroundScript, make_source


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(root):
    return {p.relative_to(root).as_posix(): digest(p) for p in root.rglob("*") if p.is_file()}


class SourceScript(GroundScript):
    def __init__(self):
        super().__init__("order")

    def generate(self, context, max_output_tokens):
        # Keep a real failed/no-cache source in all later comparisons.
        if context["current"]["day"] == 26 and context["notes"]["notes"][0]["refs"][0]["event_id"].startswith("folded_sentence"):
            raise InvalidModelOutput("Constructed first-turn failure; no recall accepted")
        return super().generate(context, max_output_tokens)


class ReplayScript:
    def __init__(self, fail_final=False):
        self.fail_final = fail_final

    def generate(self, context, max_output_tokens):
        state = context["notes"]
        if any(note["key"] == "carry-view" for note in state["notes"]):
            if self.fail_final:
                raise InvalidModelOutput("Constructed missing final after durable maintenance")
            decision = {"kind": "final", "answer": "我沿着原卡的一处细节续写。"}
        else:
            card = next((e for e in context["recalled"] if "取个短名字" in e["user"]), None)
            if card is None:
                decision = {"kind": "tool", "tool": "recall_events", "arguments": {"query": "取个短名字", "limit": 1}}
            else:
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": state["revision"], "operation": "replace", "notes": [{
                        "key": "carry-view", "text": "实际小卡的原句。", "owner": "assistant",
                        "refs": [{"event_id": card["id"], "role": "assistant", "quote": card["assistant"]}],
                    }]}}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def auditor():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        yield importlib.import_module("audit_companion_carry")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("carry-audit")
    source = root / "grounding-source"
    with pytest.MonkeyPatch.context() as patch:
        upstream = make_source(root, patch)
        source_study.evaluate_grounding(SourceScript, source, source_dir=upstream, mechanism_only=True)
    for name, fail, cap in (("valid", False, 4096), ("missing", True, 4096), ("budget", False, 1)):
        study.evaluate_carry(lambda: ReplayScript(fail), root / name, source_dir=source,
                             mechanism_only=True, context_bytes=cap)
    return root, source


def test_valid_chain_reconstructs_ordered_cache_pairs_and_all_isolated_stores_read_only(bundle, auditor):
    root, source = bundle
    before = hashes(root)
    report = auditor.audit(root / "valid", source_dir=source, write_report=False)
    assert report["passed"] and report["integrity_passed"], report["failures"]
    assert not report["provider_provenance_complete"]
    assert report["planned_turns"] == report["recorded_turns"] == 16
    assert report["matched_initial_pairs"] == 4
    assert report["identical_no_cache_case_pairs"] == 1
    assert report["actual_source_cases_with_cache"] == 3
    assert report["counts"]["committed_reviews"] == 16
    assert report["by_condition"]["ephemeral"]["accepted_recalls"] == 8
    assert report["by_condition"]["retained"]["accepted_recalls"] == 2
    origin = read(root / "valid/source-data.json")["cases"][1]
    assert [e["id"] for e in origin["cached_events"]] == [origin["closure_event_id"], origin["common_card_event_id"]]
    assert len(list((root / "valid/stores").glob("*/*.sqlite"))) == 12
    for outcome in report["planned_turn_outcomes"]:
        row = read(root / "valid" / outcome["case"] / outcome["condition"] / f"repeat-{outcome['repeat']:03d}/result.json")
        assert len(row["history"]) == 15
        assert all(row["history"][-1] in call["context"]["history"] for call in row["calls"])
        assert all(call["context"]["carried_event_ids"] == outcome["initial_carried_ids"] for call in row["calls"])
    assert hashes(root) == before


def test_unknown_usage_missing_finals_and_zero_budget_keep_every_assignment(bundle, auditor):
    root, source = bundle
    for name in ("missing", "budget"):
        report = auditor.audit(root / name, source_dir=source, write_report=False)
        assert report["passed"] and report["integrity_passed"], report["failures"]
        assert report["recorded_turns"] == len(report["planned_turn_outcomes"]) == 16
        if name == "missing":
            assert report["counts"]["committed_reviews"] == 16
            assert report["counts"]["replies_returned"] == 0
            assert report["counts"]["usage"]["unknown_usage_calls"] == 16
            assert report["counts"]["usage"]["total_input_tokens"] is None
        else:
            assert report["model_calls"] == 0
            assert report["counts"]["budget_failed_turns"] == 16
            assert report["matched_initial_pairs"] == 0
            assert not report["full_turn_schedule_completed"]


@pytest.mark.parametrize("tamper", ["cache_forgery", "old_second_reply", "other_replica", "database"])
def test_independent_source_and_replica_reconstruction_rejects_synchronized_forgery(bundle, auditor, tmp_path, tamper):
    root, source = bundle
    out = tmp_path / tamper
    shutil.copytree(root / "valid", out)
    cid = "station_lights"
    row_path = out / cid / "retained/repeat-001/result.json"
    row = read(row_path)
    if tamper == "database":
        with sqlite3.connect(out / "stores/retained-r001/notes.sqlite") as db:
            value = json.loads(db.execute("SELECT state FROM attribution_states WHERE scope=?", (cid,)).fetchone()[0])
            value["revision"] += 1
            db.execute("UPDATE attribution_states SET state=? WHERE scope=?", (json.dumps(value), cid))
    elif tamper == "cache_forgery":
        data = read(out / "source-data.json")
        origin = next(o for o in data["cases"] if o["case"] == cid)
        origin["cached_events"][0]["assistant"] = "原召回从未返回过的伪造收尾。"
        row["initial_recalled"][0] = deepcopy(origin["cached_events"][0])
        for attempt in row["attempts"]:
            attempt["calls"][0]["context"]["recalled"][0] = deepcopy(origin["cached_events"][0])
        write(out / "source-data.json", data)
        manifest = read(out / "manifest.json")
        manifest["source_data_sha256"] = digest(out / "source-data.json")
        write(out / "manifest.json", manifest)
    else:
        stolen = (read(source / cid / "archive/step-001/result.json")["event"] if tamper == "old_second_reply"
                  else read(out / cid / "ephemeral/repeat-000/result.json")["event"])
        row["history"].append(deepcopy(stolen))
        for attempt in row["attempts"]:
            attempt["calls"][0]["context"]["history"].append(deepcopy(stolen))
            attempt["exposure"]["visible_history_ids"].append(stolen["id"])
    if tamper != "database":
        row["calls"] = [call for attempt in row["attempts"] for call in attempt["calls"]]
        write(row_path, row)
        for attempt in row["attempts"]:
            directory = row_path.parent / f"attempt-{attempt['index']:03d}"
            write(directory / "result.json", attempt)
            write(directory / "calls/call-0001.json", attempt["calls"][0])
    report = auditor.audit(out, source_dir=source, write_report=False)
    assert not report["passed"] and not report["integrity_passed"]
    categories = {failure["category"] for failure in report["failures"]}
    assert categories & {"reconstructed_first_experience_and_cache", "complete_turn_history_state_and_reply", "namespace_exact_memory_transactions"}
