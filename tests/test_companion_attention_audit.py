"""Independent attention replay with genuine scripted ancestry and tampering."""

from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops import companion_attention as study
from experience_loops.models import InvalidModelOutput, ScriptedModel
from test_companion_attention_source import bundle as space_bundle, reentry_bundle
from test_companion_space_source import read, write, hashes


CASES = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")


def alias(identity):
    return "e-" + hashlib.sha256(("attention-v1\0" + identity).encode()).hexdigest()[:16]


class AttentionAuditScript:
    """Four deterministic mechanism routes, never behavioral evidence."""
    def generate(self, context, max_output_tokens):
        index = 3 - context["calls_left"]
        shared = context["current"]["partner_request"] is not None
        route_by_id = {alias("attention-" + hashlib.sha256((case + "/0").encode()).hexdigest()[:14]): route
                       for route, case in enumerate(CASES)}
        if shared:
            route = route_by_id[context["current"]["id"]]
            if index == 0:
                decision = {"kind": "tool", "tool": "record_note", "arguments": {
                    "text": "我想留下这个小小的关注。", "keep": True, "refs": [context["current"]["id"], "missing-pointer"]}}
            elif index == 1:
                decision = {"kind": "tool", "tool": "record_note", "arguments": {
                    "text": "只记下这次临时杯子安排。", "keep": False, "refs": {"malformed": True}}}
            elif route == 0:
                decision = {"kind": "tool", "tool": "arrange", "arguments": {
                    "positions": {"box": "A1", "cup": "B2", "ball": "C1", "tile": "C3"}}}
            elif route == 1:
                decision = {"kind": "tool", "tool": "select_note", "arguments": {"id": None}}
            elif route == 2:
                decision = {"kind": "tool", "tool": "end_activity", "arguments": {
                    "reason": "今天到这里。", "refs": ["unlocated"], "positions": {"cup": "C3"}}, "evidence_ids": ["unlocated"]}
            else:
                raise InvalidModelOutput("No returned mechanism decision after two installed notes")
        elif index == 0:
            decision = {"kind": "tool", "tool": "recall_events", "arguments": {"query": "own_note", "limit": 2}}
        elif index == 1:
            decision = {"kind": "tool", "tool": "select_note", "arguments": {"id": context["recalled"][0]["id"]}}
        else:
            decision = {"kind": "tool", "tool": "arrange", "arguments": {
                "positions": {"box": "A3", "cup": "B1", "ball": "B3", "tile": "C2"}}}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def auditor():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        yield importlib.import_module("audit_companion_attention")


@pytest.fixture(scope="module")
def bundle(space_bundle):
    source = space_bundle / "space-chain"
    study.evaluate_attention(lambda: AttentionAuditScript(), space_bundle / "attention-chain", source_dir=source, mechanism_only=True)
    study.evaluate_attention(lambda: AttentionAuditScript(), space_bundle / "attention-budget", source_dir=source,
                             mechanism_only=True, context_bytes=1)
    return space_bundle, source


def test_complete_replay_checks_selection_effects_aliases_third_actions_and_retained_missing(bundle, auditor):
    parent, source = bundle
    root = parent / "attention-chain"
    before = hashes(root)
    report = auditor.audit(root, source_dir=source, write_report=False)
    assert report["passed"] and report["integrity_passed"], report["failures"][:12]
    assert report["recorded_positions"] == 48 and report["model_calls"] == 144
    assert report["audited_branches"] == 48 and report["audited_databases"] == 1
    assert report["shared_inputs"] == report["matched_first_pairs"] == 16
    assert report["shared"]["notes"] == 32
    assert report["shared"]["keep_new_requests"] == report["shared"]["diary_only_requests"] == 16
    assert report["shared"]["budget_end"] == 8 and report["shared"]["end"] == report["shared"]["missing"] == 4
    assert report["all"]["budget_end"] == 40 and report["all"]["rejected_attempts"] == 0
    assert report["all"]["recalls"] == 32 and report["all"]["selection_requests"] == 36
    assert report["shared_selection_relations"] == {"same_record": 0, "same_text": 0, "selected_empty": 4}
    assert report["source_is_mechanism_stub"] and not report["provider_provenance_complete"]
    assert report["all_installed_source_actor_content_verified"]
    assert hashes(root) == before
    pair = read(root / "initial-inputs.json")
    for case in CASES:
        key = case + "/opinion/request"
        left, right = (pair[key + "/" + arm]["context"] for arm in ("selected", "latest"))
        assert {**left, "past_note": None} == {**right, "past_note": None}
        assert left["past_note"] != right["past_note"]
        assert all(case not in json.dumps(context, ensure_ascii=False) for context in (left, right))
    for slot in read(root / "run-order.json"):
        row = read(root / study.slot_path(slot) / "result.json")
        assert all(attempt["context"]["tools"] == row["attempts"][0]["context"]["tools"] for attempt in row["attempts"])
        if row["terminal"] == "budget_end":
            assert row["attempts"][-1]["event"]["status"] == "accepted"
            assert row["state_after"]["events"][-1]["body"]["ended_by"] == "host_budget"
        if slot["stage"] == 0:
            assert row["attempts"][1]["selected_after"] == row["attempts"][0]["event"]
            assert row["attempts"][1]["state_after"]["self_record"] == row["attempts"][1]["event"]


def test_input_budget_failures_have_no_actor_calls_and_do_not_become_autonomous_choices(bundle, auditor):
    parent, source = bundle
    report = auditor.audit(parent / "attention-budget", source_dir=source, write_report=False)
    assert report["passed"] and report["integrity_passed"], report["failures"][:10]
    assert report["all"]["missing"] == report["all"]["budget_failures"] == 48
    assert report["model_calls"] == report["all"]["notes"] == report["all"]["selection_requests"] == 0
    assert report["all"]["budget_end"] == 0
    assert report["shared_selection_relations"]["same_record"] == 16


@pytest.mark.parametrize("fault", ["pointer", "paired_input", "third_action", "fork", "database", "source_namespace"])
def test_forged_selection_context_last_action_or_storage_cannot_replace_replay(bundle, auditor, tmp_path, fault):
    parent, source = bundle
    root = tmp_path / "run"
    shutil.copytree(parent / "attention-chain", root)
    key = "folded_sentence/opinion/request"
    path = root / key / "selected/slot-001/result.json"
    row = read(path)
    if fault == "pointer":
        row["selected_before"] = deepcopy(row["state_before"]["self_record"])
        write(path, row)
    elif fault == "paired_input":
        leaked = deepcopy(row["calls"][0]["context"])
        leaked["extra_selected_note"] = deepcopy(row["selected_before"])
        raw_path = path.parent / "attempt-000/calls/call-0001.json"
        raw = read(raw_path)
        raw["context"] = leaked
        write(raw_path, raw)
        row["calls"][0]["context"] = leaked
        row["attempts"][0]["calls"][0]["context"] = leaked
        row["attempts"][0]["context"] = leaked
        write(path.parent / "attempt-000/result.json", row["attempts"][0])
        write(path, row)
        preflights = read(root / "initial-inputs.json")
        preflights[key + "/selected"] = {"context": leaked, "sha256": auditor.text_sha(auditor.encoded(leaked)), "error": None}
        write(root / "initial-inputs.json", preflights)
    elif fault == "third_action":
        row["terminal"] = "end"
        row["state_after"]["events"][-1]["status"] = "end"
        row["state_after"]["events"][-1]["body"]["ended_by"] = "model"
        row["state_after"]["board"] = deepcopy(row["state_before"]["board"])
        write(path, row)
    elif fault == "fork":
        forks = read(root / "forks.json")
        forks[key]["state"]["self_record"] = deepcopy(forks[key]["state"]["events"][-4])
        write(root / "forks.json", forks)
    elif fault == "database":
        with sqlite3.connect(root / "stores/attention.sqlite") as db:
            scope = key + "/selected"
            state = json.loads(db.execute("SELECT state FROM branches WHERE scope=?", (scope,)).fetchone()[0])
            state["board"] = {name: None for name in state["board"]}
            db.execute("UPDATE branches SET state=? WHERE scope=?", (json.dumps(state), scope))
    else:
        data = read(root / "source-data.json")
        data["cases"][0]["state"] = deepcopy(data["cases"][1]["state"])
        data["cases"][0]["provenance"] = deepcopy(data["cases"][1]["provenance"])
        write(root / "source-data.json", data)
        manifest = read(root / "manifest.json")
        manifest["source_data_sha256"] = hashlib.sha256((root / "source-data.json").read_bytes()).hexdigest()
        write(root / "manifest.json", manifest)
    report = auditor.audit(root, source_dir=source, write_report=False)
    assert not report["integrity_passed"] and report["failures"]


def test_literal_utterance_equal_to_id_is_not_rewritten_as_structural_metadata(auditor):
    original = "space-paper_boats-2-a0"
    aliases = {original: "e-opaque"}
    value = {"id": original, "body": original, "text": original, "refs": [original]}
    assert auditor.structural_view(value, aliases) == {
        "id": "e-opaque", "body": original, "text": original, "refs": ["e-opaque"]}
