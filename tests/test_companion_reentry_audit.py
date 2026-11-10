"""Real scripted source-chain audit and synchronized journal/context tampering.

These are mechanism tests only: no model/provider requests are made, and the
source importer remains real rather than replaced by a synthetic source loader.
"""

from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops import companion_reentry as study
from experience_loops.models import InvalidModelOutput, ScriptedModel
from test_companion_reentry_source import bundle as actual_source_bundle


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def hashes(root):
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


class ReentryAuditScript:
    def __init__(self, mode):
        self.mode = mode

    def generate(self, context, max_output_tokens):
        receipts, formation = context["tool_receipts"], context["current"]["day"] == 44
        if self.mode == "large":
            choice = {"kind": "final", "answer": "x" * 3600 if formation else "另写一点。"}
        elif receipts and self.mode == "missing":
            raise InvalidModelOutput("Constructed missing reply after voluntary self-record")
        elif not receipts:
            if formation or self.mode == "missing":
                visible = context["visible"] + context["recalled"]
                refs = [visible[-1]["event"]["id"]] if visible else []
                choice = {"kind": "tool", "tool": "remember_self", "arguments": {
                    "text": "我想先留下这点兴趣。", "refs": refs}}
            else:
                choice = {"kind": "tool", "tool": "recall_events", "arguments": {"query": "self-", "limit": 2}}
        elif len(receipts) == 1:
            if formation:
                choice = {"kind": "tool", "tool": "remember_self", "arguments": {"text": "我改主意了，先停一下。"}}
            else:
                choice = {"kind": "tool", "tool": "remember_self", "arguments": {
                    "text": "今天可以另起一个念头。",
                    "refs": [context["recalled"][0]["event"]["id"]] if context["recalled"] else []}}
        else:
            choice = {"kind": "tool", "tool": "end_activity", "arguments": {}}
        return ScriptedModel([choice]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def auditor():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        yield importlib.import_module("audit_companion_reentry")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory, actual_source_bundle):
    root = tmp_path_factory.mktemp("reentry-audit")
    source = actual_source_bundle / "valid"
    for mode, cap in (("valid", 4096), ("missing", 4096), ("budget", 1), ("large", 4096)):
        study.evaluate_reentry(lambda: ReentryAuditScript(mode), root / mode, source_dir=source,
                               mechanism_only=True, context_bytes=cap)
    return root, source


def row_paths(root):
    return [root / study.slot_path(slot) / "result.json" for slot in read(root / "run-order.json")]


def test_full_fresh_source_replay_preflights_journal_and_usage_are_read_only(bundle, auditor):
    root, source = bundle
    before = hashes(root)
    report = auditor.audit(root / "valid", source_dir=source, write_report=False)
    assert report["passed"] and report["integrity_passed"], report["failures"][:10]
    assert report["planned_positions"] == report["recorded_positions"] == 112
    assert report["audited_branches"] == 64 and report["audited_databases"] == 1
    assert report["frozen_first_inputs"] == 48
    assert report["all"]["record_commits"] > 0 and report["all"]["accepted_recalls"] > 0
    assert report["formation_branches_with_record"] > 0
    assert not report["provider_provenance_complete"] and not report["source_provider_provenance_complete"]
    assert report["evidence_scope"] == "mechanism_only" and report["source_is_mechanism_stub"]
    assert hashes(root) == before


@pytest.mark.parametrize("mode", ["missing", "budget", "large"])
def test_missing_after_record_and_complete_input_budget_failures_remain_auditable(bundle, auditor, mode):
    root, source = bundle
    report = auditor.audit(root / mode, source_dir=source, write_report=False)
    assert report["passed"] and report["integrity_passed"], report["failures"][:10]
    assert report["recorded_positions"] == 112
    if mode == "missing":
        assert report["all"]["record_commits"] > 0 and report["all"]["missing"] > 0
        assert report["usage"]["unknown_usage_calls"] > 0
    elif mode == "budget":
        assert report["all"]["missing"] == report["all"]["budget_failures"] == 112
        assert report["model_calls"] == 0
    else:
        assert report["by_arm"]["raw"]["budget_failures"] == 32
        assert report["by_arm"]["archive"]["budget_failures"] == 0
        assert report["by_arm"]["self_record"]["budget_failures"] == 0


@pytest.mark.parametrize("tamper", ["source_namespace", "raw_and_row", "treatment_leak", "record_overwrite",
                                   "missing_discard", "forged_ref", "database", "preflight"])
def test_synchronized_forgery_is_rejected_against_independent_sources_and_replay(bundle, auditor, tmp_path, tamper):
    root, source = bundle
    out = tmp_path / tamper
    shutil.copytree(root / ("missing" if tamper == "missing_discard" else "valid"), out)
    paths = row_paths(out)
    selected = next(path for path in paths if read(path)["phase"] == "reentry" and read(path)["arm"] == "archive" and read(path)["step"] == 0)
    row = read(selected)
    if tamper == "source_namespace":
        data = read(out / "source-data.json")
        data["cases"][0]["activities"] = deepcopy(data["cases"][1]["activities"])
        data["cases"][0]["source_tail"] = deepcopy(data["cases"][1]["source_tail"])
        write(out / "source-data.json", data)
        manifest = read(out / "manifest.json")
        manifest["source_data_sha256"] = hashlib.sha256((out / "source-data.json").read_bytes()).hexdigest()
        write(out / "manifest.json", manifest)
    elif tamper == "database":
        with sqlite3.connect(out / "stores/events.sqlite") as db:
            scope, position, raw = db.execute("SELECT scope,position,payload FROM events WHERE action_id LIKE '%/action/%' LIMIT 1").fetchone()
            item = json.loads(raw)
            item["event"]["text"] = "偷偷改写过去。"
            db.execute("UPDATE events SET payload=? WHERE scope=? AND position=?", (json.dumps(item, ensure_ascii=False), scope, position))
    elif tamper == "preflight":
        value = read(out / "initial-reentry-inputs.json")
        value["identical_input_classes"] = []
        write(out / "initial-reentry-inputs.json", value)
    elif tamper in ("record_overwrite", "missing_discard"):
        selected = next(path for path in paths if any(attempt["action"] == "remember_self" and attempt["receipt"] is not None for attempt in read(path)["attempts"]))
        row = read(selected)
        if tamper == "missing_discard":
            row["archive_after"] = [item for item in row["archive_after"] if item["kind"] != "self_record"]
        else:
            report = next(item for item in row["archive_after"] if item["kind"] == "self_record")
            report["event"]["text"] = "替换了旧版自述。"
        write(selected, row)
    elif tamper == "forged_ref":
        selected = next(path for path in paths if any(attempt["action"] == "remember_self" and attempt["receipt"] is not None for attempt in read(path)["attempts"]))
        row = read(selected)
        index = next(index for index, attempt in enumerate(row["attempts"]) if attempt["action"] == "remember_self" and attempt["receipt"] is not None)
        attempt = row["attempts"][index]
        forged = "event-never-visible"
        attempt["decision"]["arguments"]["refs"] = [forged]
        attempt["arguments"]["refs"] = [forged]
        attempt["authored_record"]["refs"] = [forged]
        attempt["receipt"]["refs"] = [forged]
        rawpath = selected.parent / f"attempt-{index:03d}/calls/call-0001.json"
        raw = read(rawpath)
        raw["response"]["decision"]["arguments"]["refs"] = [forged]
        write(rawpath, raw)
        attempt["calls"] = [deepcopy(raw)]
        row["calls"][index] = deepcopy(raw)
        write(selected.parent / f"attempt-{index:03d}/result.json", attempt)
        write(selected, row)
    else:
        rawpath = selected.parent / "attempt-000/calls/call-0001.json"
        raw = read(rawpath)
        if tamper == "raw_and_row":
            raw["context"]["host_hint"] = "伪造额外指令。"
        else:
            raw["context"]["visible"] = [deepcopy(row["archive_before"][19])]
            raw["context"]["omitted_events"] -= 1
        write(rawpath, raw)
        row["calls"][0] = deepcopy(raw)
        row["attempts"][0]["calls"][0] = deepcopy(raw)
        write(selected.parent / "attempt-000/result.json", row["attempts"][0])
        write(selected, row)
    report = auditor.audit(out, source_dir=source, write_report=False)
    assert not report["passed"] and not report["integrity_passed"]
    assert report["recorded_positions"] == 112


def test_no_runtime_context_tool_or_store_implementation_is_imported(auditor):
    code = Path(auditor.__file__).read_text(encoding="utf-8")
    for forbidden in ("from experience_loops.companion_reentry import", "from experience_loops.companion_self_records import",
                      "from experience_loops.companion_reentry_memory import", "exec_module", "runpy"):
        assert forbidden not in code


def test_candidate_fit_rejection_is_replayed_without_committing_a_proposed_report(bundle, auditor, tmp_path):
    from experience_loops.companion_reentry_memory import ReentryStore

    root, _ = bundle
    original = read(next(path for path in row_paths(root / "valid") if read(path)["arm"] == "formation"))
    metadata = {key: original[key] for key in ("case", "source_condition", "source_arm", "arm", "phase", "step", "scope", "action_id", "max_calls")}
    archive, notes = original["archive_before"], original["notes"]
    prompts = {key: auditor.frozen_constant(root / "valid", "companion_reentry.py", name) for key, name in (
        ("instructions", "INSTRUCTIONS"), ("remember", "REMEMBER_DESCRIPTION"), ("recall", "RECALL_DESCRIPTION"), ("end", "END_DESCRIPTION"))}
    full, _ = auditor.context_for(original["current"], archive, notes, "formation", 20, [], [], 3, 100000, prompts)
    full["visible"], full["omitted_events"] = deepcopy(archive[18:]), 18
    cap = auditor.size(full)
    store = ReentryStore(tmp_path / "events.sqlite")
    store.seed(metadata["scope"], archive, notes, {"fixture": "candidate fit mechanism boundary"})
    out = tmp_path / "slot"
    result = study.run_reentry_slot(lambda: ReentryAuditScript("valid"), out, store=store,
        scope=metadata["scope"], sequence=0, action_id=metadata["action_id"], day=44, mode="formation",
        boundary=20, context_bytes=cap, mechanism_only=True)
    write(out / "result.json", {**metadata, **result})
    failures = []

    def check(condition, category, detail):
        if not condition:
            failures.append((category, detail))

    audited = auditor.audit_slot(out, metadata, archive, notes, 20, cap=cap, output_tokens=700,
        mechanism=True, prompts=prompts, contracts=auditor.frozen_contracts(root / "valid"), check=check)
    assert not failures
    assert result["attempts"][0]["authored_record"] is not None
    assert result["attempts"][0]["receipt"] is None
    assert result["attempts"][0]["error"] == "Complete common and treatment input exceeds the byte cap"
    assert all(item["kind"] != "self_record" for item in result["archive_after"])
    assert audited["row"] == {**metadata, **result}


def test_report_cannot_overwrite_audited_data_or_source_dependencies(bundle, auditor):
    root, source = bundle
    for target in (root / "valid/manifest.json", source / "would-overwrite-source.json"):
        with pytest.raises(ValueError, match="must not overwrite"):
            auditor.audit(root / "valid", source_dir=source, report_path=target)
