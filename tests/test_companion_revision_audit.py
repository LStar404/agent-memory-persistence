"""Independent replay accepts authentic scripted chains and rejects tampering."""

from copy import deepcopy
import json
from pathlib import Path
import shutil
import sqlite3
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import audit_companion_revision as verifier
from experience_loops.companion_revision import evaluate_revision
from experience_loops.models import ScriptedModel
from test_companion_revision import RevisionScript
from test_companion_revision_source import make_source


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class InvalidActions(RevisionScript):
    def generate(self, context, max_output_tokens):
        tools = [tool["name"] for tool in context["tools"]]
        if tools and tools[0] in ("replace_notes", "patch_notes") and len(context["history"]) == 3:
            state = context["memory"]
            if tools[0] == "replace_notes":
                args = {"base_revision": state["revision"], "entries": deepcopy(state["notes"])}
                args["entries"][0]["about"][0]["version"] = 999
            else:
                args = {"base_revision": state["revision"], "upsert": deepcopy(state["notes"][:1]), "retire": [state["notes"][0]["id"]]}
            decision = {"kind": "tool", "tool": tools[0], "arguments": args}
        elif tools and tools[0] == "set_text":
            index = len(context["activity"])
            if index == 0:
                decision = {"kind": "tool", "tool": "recall", "arguments": {"object_id": "unavailable-ancestor", "version": 1}}
            elif index == 1:
                decision = {"kind": "tool", "tool": "set_text", "arguments": {"text": "有效保存。"}}
            else:
                decision = {"kind": "tool", "tool": "end_activity", "arguments": {"reason": "到这里。", "refs": ["unlocated"]}, "evidence_ids": ["unlocated"]}
        else:
            return super().generate(context, max_output_tokens)
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    base = tmp_path_factory.mktemp("revision-audit")
    source = make_source(base)
    outputs = {}
    factories = {mode: (lambda mode=mode: RevisionScript(mode)) for mode in
                 ("normal", "third", "write_unknown", "shared_unknown")}
    factories.update(invalid=InvalidActions, budget=RevisionScript)
    for mode, factory in factories.items():
        root = base / mode
        evaluate_revision(factory, root, source_dir=source, mechanism_only=True,
                          **({"context_bytes": 1} if mode == "budget" else {}))
        outputs[mode] = root
    return base, source, outputs


def checked(bundle, mode):
    _, source, outputs = bundle
    report = verifier.audit(outputs[mode], source_dir=source, write_report=False)
    assert report["integrity_passed"], report["failures"][:5]
    assert report["passed"] and report["source_is_mechanism_stub"]
    assert not report["provider_provenance_complete"]
    assert report["planned_positions"] == report["recorded_positions"] == report["positions"] == 32
    return report


def test_complete_replay_and_actor_inventory_stays_stable_when_later_reports_are_added(bundle):
    report = checked(bundle, "normal")
    assert report["calls"] == 64 and report["counts"]["recalls"] == report["counts"]["changed_text"] == 16
    assert report["source_verification"]["checked_source_slots"] == 48
    assert report["source_dependency_sha256"] and "revision.sqlite" in report["audited_run_file_sha256"]
    root = bundle[2]["normal"]
    write(root / "semantic-review.json", {"kind": "mechanism post-run annotation"})
    write(root / "publication-bindings.json", {"later_report": True})
    repeated = verifier.audit(root, source_dir=bundle[1], write_report=False)
    assert repeated == report


@pytest.mark.parametrize("mode", ["third", "missing", "budget"])
def test_third_action_missing_reply_and_zero_dispatch_keep_actual_outcomes_and_all_denominators(bundle, mode):
    if mode == "third":
        report = checked(bundle, mode)
        assert report["counts"]["set_text"] == report["counts"]["changed_text"] == 48
        assert report["counts"]["terminals"]["host_budget_end"] == 16
    elif mode == "missing":
        report = checked(bundle, "write_unknown")
        assert report["counts"]["missing_decisions"] == 16 and report["counts"]["changed_text"] == 16
        assert report["counts"]["usage"]["total_input_tokens"] is None
        assert report["counts"]["unknown_calls"] == 16  # Explicit scripted metadata emulates an unknown outcome; not live evidence.
        shared = checked(bundle, "shared_unknown")
        assert shared["counts"]["missing_decisions"] == 4 and shared["counts"]["terminals"]["rejected"] == 8
    else:
        report = checked(bundle, mode)
        assert report["calls"] == 0 and report["counts"]["terminals"]["input_budget_exceeded"] == 32
        assert len([name for name in report["audited_run_file_sha256"] if name.endswith("budget-failure.json")]) == 32


def test_invalid_scopes_conflicting_patch_and_inaccessible_recall_reject_without_erasing_later_saved_text(bundle):
    report = checked(bundle, "invalid")
    assert report["counts"]["rejected_actions"] == 24
    assert report["counts"]["set_text"] == report["counts"]["terminals"]["end_activity"] == 16
    assert report["counts"]["recalls"] == 0


def test_implicit_source_path_cannot_escape_before_any_source_read(bundle, monkeypatch):
    base, _, outputs = bundle
    root = base / "tampered-source-path"
    shutil.copytree(outputs["normal"], root)
    original = read(root / "source-data.json")

    def forbidden_loader(*args, **kwargs):
        pytest.fail("Untrusted source path must be rejected before reading a source")

    monkeypatch.setattr(verifier, "load_revision_source", forbidden_loader)
    for name in ("../outside-source", "..\\outside-source", ".", "..", "", "nested/source"):
        source = {**original, "source_run": name}
        write(root / "source-data.json", source)
        with pytest.raises(ValueError, match="one nonempty directory name"):
            verifier.audit(root, write_report=False)
    write(root / "source-data.json", original)
    with pytest.raises(ValueError, match="within the run parent"):
        verifier.audit(root, source_dir=base.parent / "outside-source", write_report=False)


def test_complete_current_decisions_do_not_upgrade_incomplete_source_provenance():
    # Classification inputs only: this does not fabricate a provider response.
    complete = {"provider_provenance_complete": True, "ancestor_preface_provenance_complete": True}
    calls, rows = [object()], [{"terminal": "final"}]
    assert verifier.evidence_level(False, 1, calls, rows, complete) == "luna_pilot"
    for key in complete:
        partial = {**complete, key: False}
        assert verifier.evidence_level(False, 1, calls, rows, partial) == "incomplete_luna_pilot"
        assert verifier.evidence_level(True, 1, calls, rows, partial) == "mechanism_only"


@pytest.mark.parametrize("damage", ["raw_only", "false_scope", "database"])
def test_unsent_input_forged_scope_or_database_state_cannot_pass_independent_reconstruction(bundle, damage):
    base, source, outputs = bundle
    root = base / ("tampered-" + damage)
    shutil.copytree(outputs["normal"], root)
    order = read(root / "run-order.json")
    if damage == "database":
        scope = next(item["result_path"].removesuffix("/result.json") for item in order if item["phase"] == "later")
        with sqlite3.connect(root / "revision.sqlite") as db:
            state = json.loads(db.execute("SELECT state FROM branches WHERE scope=?", (scope,)).fetchone()[0])
            state["card"]["text"] = "Never actually saved"
            db.execute("UPDATE branches SET state=? WHERE scope=?", (json.dumps(state), scope))
    else:
        slot = next(item for item in order if item["phase"] == ("later" if damage == "raw_only" else "update")
                    and item["arm"] == "replace")
        row_path = root / slot["result_path"]
        attempt_path = row_path.parent / "attempt-000/result.json"
        raw_path = attempt_path.parent / "calls/call-0001.json"
        raw = read(raw_path)
        if damage == "raw_only":
            raw["context"]["current"]["pages"][0]["version"] = 999
        else:
            row, attempt = read(row_path), read(attempt_path)
            args = raw["response"]["decision"]["arguments"]
            args["entries"][0]["about"] = [{"object_id": "not-this-object", "version": 999}]
            attempt["decision"] = deepcopy(raw["response"]["decision"])
            attempt["calls"] = [deepcopy(raw)]
            row["attempts"][0] = deepcopy(attempt)
            row["calls"][0] = deepcopy(raw)
            write(attempt_path, attempt)
            write(row_path, row)
        write(raw_path, raw)
    report = verifier.audit(root, source_dir=source, write_report=False)
    assert not report["integrity_passed"] and report["failures"]
