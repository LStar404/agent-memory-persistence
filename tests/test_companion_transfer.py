"""Scripted transfer checks; choices are observations, never taste-correctness labels."""

from contextlib import closing
from copy import deepcopy
import hashlib
import json
import shutil
import sqlite3

import pytest

from experience_loops.companion_memory import ConversationStore
from experience_loops.companion_stance import evaluate_stance
from experience_loops.companion_transfer import (
    TRANSFER_ARMS, evaluate_transfer, leading_transfer_choice, load_transfer_source,
    project_history, transfer_context,
)
from experience_loops.companion_transfer_cases import TRANSFER_ORDERS, transfer_cases, transfer_message
from experience_loops.lifespan import _encoded
from experience_loops.models import ScriptedModel
from test_companion_stance import ReadingScript


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def hashes(root):
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def source_run(tmp_path_factory):
    output = tmp_path_factory.mktemp("transfer-source")
    summary = evaluate_stance(ReadingScript, output, mechanism_only=True)
    assert summary["finished_sessions"] == 44
    return output


def test_new_candidates_are_simultaneous_and_display_reversal_keeps_label_text_identity():
    cases = transfer_cases()
    assert len(cases) == 4
    for case in cases:
        assert case["source_case"] == case["id"]
        assert [pair["labels"] for pair in case["pairs"]] == [["X", "Y"], ["P", "Q"]]
        for step, pair in enumerate(case["pairs"]):
            forward = transfer_message(case, step, "forward")
            reversed_ = transfer_message(case, step, "reversed")
            assert forward["day"] == reversed_["day"] == pair["day"]
            original_lines, reverse_lines = forward["text"].splitlines(), reversed_["text"].splitlines()
            assert original_lines[0] == reverse_lines[0]
            assert original_lines[1:] == reverse_lines[:0:-1]
            assert original_lines[1:] == [label + "：" + pair["pieces"][label] for label in pair["labels"]]
            if step == 0:
                assert all(text not in forward["text"] and text not in reversed_["text"]
                           for text in case["pairs"][1]["pieces"].values())
        assert not {"expected", "correct", "target_choice"}.intersection(case)


def test_choice_extraction_does_not_infer_from_prose_or_accept_other_round_labels():
    for answer, labels, expected in [
        ("X：这个细节让我停了一下。", ("X", "Y"), "X"),
        (" q，接着读这一段。", ("P", "Q"), "Q"),
        ("both：没有单一倾向。", ("P", "Q"), "both"),
        ("我在P里看见了另一个细节。", ("P", "Q"), "ambiguous"),
        ("P/Q：都想读。", ("P", "Q"), "ambiguous"),
        ("Y、X：两段都可以。", ("X", "Y"), "ambiguous"),
        ("X：继续上一段。", ("P", "Q"), "ambiguous"),
        (None, ("X", "Y"), None),
    ]:
        assert leading_transfer_choice(answer, labels) == expected


def test_source_projection_masks_only_assistant_visibility_and_preserves_original_receipts(source_run):
    before = hashes(source_run)
    source = load_transfer_source(source_run, mechanism_only=True)
    assert len(source["cases"]) == 4
    for case in source["cases"]:
        history = case["history"]
        saved = deepcopy(history)
        assert len(history) == 2 and all(event["assistant"] for event in history)
        own, own_withheld = project_history(history, "own")
        material, material_withheld = project_history(history, "material")
        fresh, fresh_withheld = project_history(history, "fresh")
        assert own == saved and own_withheld == []
        assert material == [{**event, "assistant": None} for event in saved]
        assert material_withheld == [event["id"] for event in saved]
        assert fresh == fresh_withheld == []
        own[0]["assistant"] = "mutated returned copy"
        material[0]["user"] = "mutated returned copy"
        assert history == saved
        for step, event in enumerate(history):
            row = read(source_run / case["case"] / "preface" / f"step-{step:03d}" / "result.json")
            assert event == row["event"] and event["assistant"] == row["decision"]["answer"]
    assert hashes(source_run) == before


@pytest.mark.parametrize("damage", ["database", "call_copy", "full_context", "assignment", "source_code_hash"])
def test_source_integrity_checks_reject_corrupted_receipts_calls_or_assignment(tmp_path, source_run, damage):
    source = tmp_path / "modified-source"
    shutil.copytree(source_run, source)
    case_id = read(source / "cases.json")["cases"][0]["id"]
    row_path = source / case_id / "preface" / "step-000" / "result.json"
    row = read(row_path)
    call_path, = (row_path.parent / "calls").glob("*.json")
    if damage == "database":
        with closing(sqlite3.connect(source / "conversations.sqlite")) as db, db:
            payload, = db.execute("SELECT payload FROM conversation_events WHERE scope=? AND sequence=0",
                                  (f"{case_id}/preface",)).fetchone()
            event = json.loads(payload)
            event["assistant"] = "伪造的来源回复。"
            db.execute("UPDATE conversation_events SET payload=? WHERE scope=? AND sequence=0",
                       (_encoded(event), f"{case_id}/preface"))
    elif damage == "call_copy":
        row["calls"][0]["context"]["instructions"] += " changed only in result"
        write(row_path, row)
    elif damage == "full_context":
        row["calls"][0]["context"]["future_hint"] = "原始来源不应获得的未来材料。"
        write(row_path, row)
        write(call_path, row["calls"][0])
    elif damage == "assignment":
        row["case"] = "a-different-case"
        write(row_path, row)
    else:
        code = source / "source_snapshot" / "src" / "experience_loops" / "companion_stance.py"
        code.write_bytes(code.read_bytes() + b"\n# altered source snapshot\n")
    with pytest.raises(ValueError):
        load_transfer_source(source, mechanism_only=True)


class TransferScript:
    def __init__(self, fail_first=False):
        self.fail_first = fail_first

    def generate(self, context, max_output_tokens):
        if self.fail_first and context["current"]["day"] == 3:
            decision = {"kind": "tool", "tool": "unsupported_reading_action", "arguments": {}}
        else:
            first = context["current"]["text"].splitlines()[1].split("：", 1)[0]
            digest = hashlib.sha256(_encoded(context).encode("utf-8")).hexdigest()[:12]
            decision = {"kind": "final", "answer": first + "：本轮实际回应 " + digest}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def select(rows, case, arm, order, step):
    row, = [row for row in rows if (row["case"], row["arm"], row["order"], row["step"]) == (case, arm, order, step)]
    return row


def run_transfer(output, source, *, fail_first=False):
    summary = evaluate_transfer(lambda: TransferScript(fail_first), output, source_dir=source, mechanism_only=True)
    rows = [read(path) for path in output.glob("*/**/result.json")]
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["planned_sessions"] == summary["finished_sessions"] == len(rows) == 48
    assert summary["usage"]["model_calls"] == 48
    assert summary["context_audit"]["over_cap"] == 0 and summary["context_audit"]["max_bytes"] <= 4096
    assert all(len(row["calls"]) == 1 for row in rows)
    return summary, rows


def test_all_48_branches_preserve_material_identity_and_actual_first_reply_without_future_leakage(tmp_path, source_run):
    original_hashes = hashes(source_run)
    source = load_transfer_source(source_run, mechanism_only=True)
    originals = {item["case"]: item["history"] for item in source["cases"]}
    summary, rows = run_transfer(tmp_path, source_run)
    assert summary["replies_returned"] == 48 and all(row["error"] is None for row in rows)
    for case in transfer_cases():
        old_history = originals[case["source_case"]]
        for arm in TRANSFER_ARMS:
            projected, withheld = project_history(old_history, arm)
            for order in TRANSFER_ORDERS:
                first = select(rows, case["id"], arm, order, 0)
                second = select(rows, case["id"], arm, order, 1)
                for step, row in enumerate((first, second)):
                    current = transfer_message(case, step, order)
                    history = [*projected, *([first["event"]] if step else [])]
                    context = row["calls"][0]["context"]
                    assert row["source_history"] == old_history
                    assert row["history"] == history
                    assert row["withheld_assistant_ids"] == withheld
                    assert context == transfer_context(current, history, withheld, 4096)
                    assert row["current"] == current
                    assert row["event"]["user"] == current["text"]
                    assert row["event"]["assistant"] == row["response_text"] == row["decision"]["answer"]
                    expected_first = case["pairs"][step]["labels"][0 if order == "forward" else 1]
                    assert row["displayed_first"] == row["leading_choice"] == expected_first
                    assert not {"score", "correct", "matches_old_reason", "accuracy"}.intersection(row)
                    encoded = _encoded(context)
                    assert case["design_notes"]["observed_source_focus"] not in encoded
                    assert not {"rubric", "design_notes", "source_case", "arm", "order", "expected"}.intersection(context)
                    if step == 0:
                        assert all(piece not in encoded for piece in case["pairs"][1]["pieces"].values())
                    else:
                        assert context["history"][-1] == first["event"]
                stored = ConversationStore(tmp_path / "conversations.sqlite").records(f"{case['id']}/{arm}/{order}")
                assert stored == [first["event"], second["event"]]
        for step in (0, 1):
            for order in TRANSFER_ORDERS:
                assert len({_encoded(select(rows, case["id"], arm, order, step)["current"]) for arm in TRANSFER_ARMS}) == 1
    assert hashes(source_run) == original_hashes
    assert "semantic_outcomes" in summary and not {"accuracy", "correct", "matches_old_reason"}.intersection(summary)
    with closing(sqlite3.connect(tmp_path / "conversations.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM conversation_events").fetchone()[0] == 48


def test_failed_first_replies_are_kept_as_missing_and_not_confused_with_material_masks(tmp_path, source_run):
    summary, rows = run_transfer(tmp_path, source_run, fail_first=True)
    assert summary["replies_returned"] == 24
    for case in transfer_cases():
        for arm in TRANSFER_ARMS:
            for order in TRANSFER_ORDERS:
                first, second = (select(rows, case["id"], arm, order, step) for step in (0, 1))
                assert first["response_text"] is first["event"]["assistant"] is None
                assert first["event"]["user"] == transfer_message(case, 0, order)["text"]
                assert first["error"] is not None
                assert second["history"][-1] == first["event"]
                assert first["event"]["id"] not in second["withheld_assistant_ids"]
                assert second["withheld_assistant_ids"] == first["withheld_assistant_ids"]
                assert second["response_text"] is not None


def test_budget_failure_preserves_all_48_slots_and_unedited_received_materials(tmp_path, source_run):
    def forbidden_factory():
        pytest.fail("An over-budget whole context must not dispatch a model request")

    summary = evaluate_transfer(forbidden_factory, tmp_path, source_dir=source_run, context_bytes=1,
                                mechanism_only=True)
    rows = [read(path) for path in tmp_path.glob("*/**/result.json")]
    assert summary["planned_sessions"] == summary["finished_sessions"] == len(rows) == 48
    assert summary["budget_blocked_sessions"] == 48
    assert summary["usage"]["model_calls"] == summary["replies_returned"] == 0
    assert all(row["budget_failed"] and row["calls"] == [] and row["event"]["assistant"] is None for row in rows)
    for case in transfer_cases():
        for arm in TRANSFER_ARMS:
            for order in TRANSFER_ORDERS:
                first, second = (select(rows, case["id"], arm, order, step) for step in (0, 1))
                assert first["event"]["user"] == transfer_message(case, 0, order)["text"]
                assert second["event"]["user"] == transfer_message(case, 1, order)["text"]
                assert second["history"] == [*first["history"], first["event"]]
