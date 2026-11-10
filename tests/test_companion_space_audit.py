"""Independent tabletop replay with a genuinely audited scripted source chain."""

from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops import companion_space as study
from experience_loops.models import ScriptedModel
from test_companion_space import SpaceScript
from test_companion_space_source import bundle as source_bundle


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def hashes(root):
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


class ReferencesScript:
    def generate(self, context, max_output_tokens):
        index = len(context["receipts"])
        if index == 0:
            decision = {"kind": "tool", "tool": "recall_events", "arguments": {"query": context["current"]["id"], "limit": 1}}
        elif index == 1:
            decision = {"kind": "tool", "tool": "remember_self", "arguments": {
                "text": "我愿意暂时留下一点自己的想法。", "refs": [context["current"]["id"], "unlocated-reference"]},
                "evidence_ids": ["unlocated-extra-reference"]}
        else:
            decision = {"kind": "tool", "tool": "end_activity", "arguments": {}, "evidence_ids": ["unlocated-ending-reference"]}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def auditor():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        yield importlib.import_module("audit_companion_space")


@pytest.fixture(scope="module")
def bundle(source_bundle):
    source = source_bundle / "valid"
    for mode, cap in (("chain", 4096), ("references", 4096), ("budget", 1)):
        factory = (lambda: ReferencesScript()) if mode == "references" else (lambda: SpaceScript("chain"))
        study.evaluate_space(factory, source_bundle / ("space-" + mode), source_dir=source, context_bytes=cap, mechanism_only=True)
    return source_bundle, source


def paths(root):
    return [root / study.slot_path(slot) / "result.json" for slot in read(root / "run-order.json")]


def test_all_80_slots_actual_board_changes_forks_failures_and_storage_are_reconstructed(bundle, auditor):
    root, source = bundle
    directory = root / "space-chain"
    before = hashes(directory)
    report = auditor.audit(directory, source_dir=source, write_report=False)
    assert report["passed"] and report["integrity_passed"], report["failures"][:10]
    assert report["recorded_positions"] == report["planned_positions"] == 80
    assert report["audited_branches"] == 48 and report["audited_databases"] == 1
    assert report["formation_inputs"] == report["matched_first_pairs"] == 16
    assert report["model_calls"] == 176 and report["formation"]["missing"] == 4
    assert report["all"]["accepted_arrangements"] == report["all"]["changed_arrangements"] == 48
    assert report["all_installed_source_actor_content_verified"]
    assert report["source_is_mechanism_stub"] and not report["provider_provenance_complete"]
    assert hashes(directory) == before


def test_located_and_unlocated_references_preserve_self_expression_and_explicit_end(bundle, auditor):
    root, source = bundle
    directory = root / "space-references"
    report = auditor.audit(directory, source_dir=source, write_report=False)
    assert report["passed"] and report["integrity_passed"], report["failures"][:10]
    assert report["all"]["end"] == report["all"]["self_records"] == report["all"]["recalls"] == 80
    assert report["all"]["accepted_arrangements"] == report["all"]["rejected_attempts"] == 0
    for path in paths(directory):
        row = read(path)
        expression, ending = (row["attempts"][index]["event"] for index in (1, 2))
        assert expression["body"]["reference_status"] == {"located": [row["current"]["id"]],
            "unlocated": ["unlocated-reference"], "semantic_support_checked": False}
        assert expression["body"]["extra_reference_status"]["unlocated"] == ["unlocated-extra-reference"]
        assert ending["body"]["reference_status"]["unlocated"] == ["unlocated-ending-reference"]
        assert row["state_after"]["board"] == row["state_before"]["board"]


def test_zero_budget_keeps_all_openings_and_missing_outcomes_without_actor_calls(bundle, auditor):
    root, source = bundle
    report = auditor.audit(root / "space-budget", source_dir=source, write_report=False)
    assert report["passed"] and report["integrity_passed"], report["failures"][:10]
    assert report["all"]["missing"] == report["all"]["budget_failures"] == 80
    assert report["model_calls"] == report["all"]["accepted_arrangements"] == 0


@pytest.mark.parametrize("fault", ["raw_and_row", "old_request_leak", "phantom_board", "reference_certification",
                                   "database", "formation_fork", "source_namespace", "summary"])
def test_synchronized_artifact_forgery_cannot_replace_independent_replay(bundle, auditor, tmp_path, fault):
    root, source = bundle
    out = tmp_path / "run"
    shutil.copytree(root / ("space-references" if fault == "reference_certification" else "space-chain"), out)
    chosen = next(path for path in paths(out) if read(path)["stage"] == 2 and read(path)["arm"] == "archive")
    row = read(chosen)
    if fault == "database":
        with sqlite3.connect(out / "stores/space.sqlite") as db:
            scope, state = db.execute("SELECT scope,state FROM branches LIMIT 1").fetchone()
            state = json.loads(state)
            state["board"]["cup"] = "C3"
            db.execute("UPDATE branches SET state=? WHERE scope=?", (json.dumps(state), scope))
    elif fault == "formation_fork":
        forks = read(out / "forks.json")
        key = next(key for key in forks if "folded_sentence" in key)
        forks[key]["state"]["board"] = {name: None for name in study.OBJECTS}
        write(out / "forks.json", forks)
    elif fault == "source_namespace":
        data = read(out / "source-data.json")
        data["cases"][0]["archive"] = deepcopy(data["cases"][1]["archive"])
        data["cases"][0]["provenance"] = deepcopy(data["cases"][1]["provenance"])
        write(out / "source-data.json", data)
        manifest = read(out / "manifest.json")
        manifest["source_data_sha256"] = hashlib.sha256((out / "source-data.json").read_bytes()).hexdigest()
        write(out / "manifest.json", manifest)
    elif fault == "summary":
        summary = read(out / "summary.json")
        summary["all"]["changed_arrangements"] += 1
        write(out / "summary.json", summary)
    elif fault == "reference_certification":
        row["attempts"][1]["event"]["body"]["reference_status"]["semantic_support_checked"] = True
        write(chosen.parent / "attempt-001/result.json", row["attempts"][1])
        write(chosen, row)
    elif fault == "phantom_board":
        row["state_after"]["board"]["cup"] = "C3"
        row["attempts"][-1]["state_after"]["board"]["cup"] = "C3"
        write(chosen.parent / "attempt-000/result.json", row["attempts"][0])
        write(chosen, row)
        scope = row["scope_key"] + "/" + row["arm"]
        with sqlite3.connect(out / "stores/space.sqlite") as db:
            db.execute("UPDATE branches SET state=? WHERE scope=?", (json.dumps(row["state_after"]), scope))
    else:
        rawpath = chosen.parent / "attempt-000/calls/call-0001.json"
        raw = read(rawpath)
        if fault == "raw_and_row":
            raw["context"]["host_hint"] = "Invented extra instruction"
        else:
            raw["context"]["recent"] = [deepcopy(next(event for event in row["state_before"]["events"]
                if event["kind"] == "opportunity_opened" and event["body"]["stage"] == 1))]
        write(rawpath, raw)
        row["calls"][0] = deepcopy(raw)
        row["attempts"][0]["calls"][0] = deepcopy(raw)
        row["attempts"][0]["context"] = deepcopy(raw["context"])
        write(chosen.parent / "attempt-000/result.json", row["attempts"][0])
        write(chosen, row)
    report = auditor.audit(out, source_dir=source, write_report=False)
    assert not report["passed"] and not report["integrity_passed"]
    assert report["recorded_positions"] == 80


@pytest.mark.parametrize("mode", ["invalid_then_record_and_end", "candidate_budget", "nested_end_reference"])
def test_invalid_arrangement_and_candidate_fit_have_no_board_effect_but_preserve_actual_proposal(bundle, auditor, tmp_path, mode):
    root, _ = bundle
    old = read(paths(root / "space-chain")[0])
    metadata = {key: old[key] for key in ("scope_key", "arm", "stage", "target")}
    before, opportunity = old["state_before"], old["current"]
    prompts = {key: auditor.frozen_constant(root / "space-chain", "companion_space.py", name)
               for key, name in (("instructions", "INSTRUCTIONS"), ("tools", "TOOLS"), ("end", "END"))}
    actions = [
        {"kind": "tool", "tool": "arrange", "arguments": {"positions": {"box": "A1", "cup": "A1", "ball": None, "tile": None}}},
        {"kind": "tool", "tool": "remember_self", "arguments": {"text": "仍愿意保留这点想法。", "refs": ["not-located"]}},
        {"kind": "tool", "tool": "end_activity", "arguments": {}, "evidence_ids": ["not-located"]},
    ]
    cap = 4096
    if mode == "candidate_budget":
        cap = auditor.size(auditor.working_context(before, opportunity, "formation", len(before["events"]), [], [], 3, 100000, prompts))
        actions[0]["arguments"]["positions"]["cup"] = "A2"
    elif mode == "nested_end_reference":
        actions[0]["arguments"]["positions"]["cup"] = "A2"
        actions[-1] = {"kind": "tool", "tool": "end_activity", "arguments": {"refs": ["not-located"]}}
    queue = deepcopy(actions)
    store = study.SpaceStore(tmp_path / "slot.sqlite")
    scope = metadata["scope_key"] + "/formation"
    store.seed(scope, before)
    out = tmp_path / "slot"
    result = study.run_slot(lambda: ScriptedModel([queue.pop(0)]), out, store=store, scope=scope,
        current=opportunity, arm="formation", cap=cap, mechanism_only=True)
    write(out / "result.json", {**metadata, **result})
    failures = []
    checked = auditor.audit_slot(out, metadata, before, opportunity, cap=cap, output_tokens=700, mechanism=True,
        prompts=prompts, contracts=auditor.frozen_contracts(root / "space-chain"),
        check=lambda condition, category, detail: None if condition else failures.append((category, detail)))
    assert not failures
    if mode == "nested_end_reference":
        assert result["attempts"][0]["event"]["kind"] == "arrange"
        assert result["state_after"]["board"] == actions[0]["arguments"]["positions"]
    else:
        assert result["attempts"][0]["event"]["kind"] == "rejected_attempt"
        assert result["state_after"]["board"] == before["board"]
    assert checked["row"] == {**metadata, **result}
    if mode == "invalid_then_record_and_end":
        assert result["terminal"] == "end" and result["state_after"]["self_record"]["body"]["text"] == "仍愿意保留这点想法。"
    elif mode == "candidate_budget":
        assert result["terminal"] == "missing" and result["budget_failed"]
    else:
        assert result["terminal"] == "missing" and not result["budget_failed"]
        rejected_end = result["attempts"][-1]["event"]
        assert rejected_end["kind"] == "rejected_attempt"
        assert rejected_end["body"]["action"] == "end_activity"
        assert rejected_end["body"]["arguments"] == {"refs": ["not-located"]}
        assert rejected_end["body"]["reason"] == "End accepts empty arguments or a nonempty reason"
        assert result["state_after"]["self_record"]["body"]["text"] == "仍愿意保留这点想法。"


def test_auditor_does_not_import_runtime_transition_or_context_helpers(auditor):
    text = Path(auditor.__file__).read_text(encoding="utf-8")
    for forbidden in ("from experience_loops.companion_space import", "import companion_space as", "exec_module", "runpy"):
        assert forbidden not in text
