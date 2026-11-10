"""Mechanism checks of committed maintenance and migration, not model efficacy."""

from contextlib import closing
from copy import deepcopy
import hashlib
import json
import sqlite3

import pytest

from experience_loops.companion_attribution import AttributionStore
from experience_loops.companion_attribution_memory import REVIEW_TOOL, review_arguments
from experience_loops.companion_consolidation import (
    CONSOLIDATION_ARMS, MEMORY_ARMS, consolidation_context, evaluate_consolidation,
)
from experience_loops.companion_memory import ConversationStore
from experience_loops.companion_stance import evaluate_stance
from experience_loops.companion_transfer import load_transfer_source
from experience_loops.companion_transfer_cases import transfer_cases, transfer_message
from experience_loops.lifespan import _encoded
from experience_loops.models import ScriptedModel
from test_companion_stance import ReadingScript


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hashes(root):
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def source_run(tmp_path_factory):
    output = tmp_path_factory.mktemp("consolidation-source")
    assert evaluate_stance(ReadingScript, output, mechanism_only=True)["finished_sessions"] == 44
    return output


def entry(format, key, text, event, role):
    if format == "linked":
        return {"key": key, "text": text, "source_ids": [event["id"]]}
    return {"key": key, "text": text, "owner": role,
            "refs": [{"event_id": event["id"], "role": role, "quote": event[role][:12]}]}


def proposed(state, notes, operation="replace"):
    return {"kind": "tool", "tool": REVIEW_TOOL,
            "arguments": {"base_revision": state["revision"], "operation": operation, "notes": notes}}


def wire(decision):
    return json.dumps({"kind": decision["kind"], "tool": decision.get("tool", ""),
                       "arguments_json": json.dumps(decision.get("arguments", {}), ensure_ascii=False),
                       "answer": decision.get("answer", ""), "evidence_ids": decision.get("evidence_ids", [])},
                      ensure_ascii=False)


class ConsolidationScript:
    def __init__(self, contract="final_decision_v1", fault=None):
        self.contract, self.fault = contract, fault

    def generate(self, context, max_output_tokens):
        if context["tools"]:
            history, state = context["history"], context["current_notes"]
            update = len(history) == 3
            format = "attributed" if "owner" in context["tools"][0]["description"] else "linked"
            prefix = "LEGACY ONLY" if self.contract == "legacy" else "FINAL ONLY"
            notes = [
                entry(format, "old-view", prefix + ": " + history[1]["assistant"], history[1], "assistant"),
                entry(format, "old-context", prefix + ": " + history[0]["user"][:20], history[0], "user"),
            ]
            if update:
                role = "assistant" if history[-1]["assistant"] is not None else "user"
                notes.append(entry(format, "new-turn", prefix + ": " + history[-1][role][:25], history[-1], role))
            if self.fault == "oversized_notes" and self.contract != "legacy":
                notes[0]["text"] = "超长笔记" * 1500
            decision = proposed(state, notes)
            commentary_notes = [entry(format, "commentary", "COMMENTARY ONLY", history[1], "assistant")]
            commentary = proposed(state, commentary_notes)
            if update and self.fault == "keep_update":
                decision = proposed(state, deepcopy(state["notes"]), "keep")
            response = ScriptedModel([decision]).generate(context, max_output_tokens)
            invalid = self.contract != "legacy" and (
                self.fault == "invalid_initial" and not update or self.fault == "invalid_update" and update)
            if invalid:
                response["decision"] = {"kind": "final", "tool": "", "arguments": {}, "answer": "", "evidence_ids": []}
            response["metadata"]["visible_messages"] = [
                {"phase": "commentary", "text": wire(commentary)},
                {"phase": "final_answer", "text": wire(response["decision"])},
            ]
        else:
            assert self.contract == "final_decision_v1"
            if self.fault == "failed_reply" and context["current"]["day"] == 3:
                decision = {"kind": "tool", "tool": "unsupported_reading_action", "arguments": {}}
            else:
                label = context["current"]["text"].splitlines()[1].split("：", 1)[0]
                digest = hashlib.sha256(_encoded(context).encode("utf-8")).hexdigest()[:12]
                decision = {"kind": "final", "answer": label + "：实际分支回复 " + digest}
            response = ScriptedModel([decision]).generate(context, max_output_tokens)
        response["metadata"]["submission_contract"] = self.contract
        return response


def select(rows, case, arm, stage, step=None):
    row, = [row for row in rows if (row["case"], row["arm"], row["stage"]) == (case, arm, stage)
            and (step is None or row["step"] == step)]
    return row


def run_consolidation(output, source, fault=None):
    summary = evaluate_consolidation(lambda: ConsolidationScript(fault=fault), output, source_dir=source,
                                     legacy_factory=lambda: ConsolidationScript("legacy"), mechanism_only=True)
    rows = [read(path) for path in output.glob("*/**/result.json")]
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["finished_sessions"] == summary["planned_sessions"] == len(rows) == 56
    assert summary["usage"]["model_calls"] == 56 and all(len(row["calls"]) == 1 for row in rows)
    assert summary["context_audit"]["over_cap"] == 0 and summary["context_audit"]["max_bytes"] <= 4096
    assert summary["legacy_initial_diagnostic"]["usage"]["model_calls"] == 8
    assert {arm: item["assigned_reply_sessions"] for arm, item in summary["by_arm"].items()} == {
        "linked": 8, "attributed": 8, "raw": 8, "fresh": 8,
    }
    return summary, rows


def test_probe_context_carries_validated_old_notes_without_requiring_the_raw_old_sources(source_run):
    history = load_transfer_source(source_run, mechanism_only=True)["cases"][0]["history"]
    current = transfer_message(transfer_cases()[0], 0, "forward")
    contexts = []
    for format in MEMORY_ARMS:
        notes = [entry(format, "old-view", "先前实际说出的看法。", history[1], "assistant")]
        args = review_arguments(proposed({"revision": 0, "notes": []}, notes),
                                {"revision": 0, "notes": []}, history, format)
        state = {"revision": 1, "notes": args["notes"]}
        context = consolidation_context(current, [], state, format, 4096)
        assert context["history"] == [] and context["notes"] == state
        assert set(context) == {"instructions", "tools", "history", "current", "notes"}
        size = len(_encoded(context).encode("utf-8"))
        assert consolidation_context(current, [], state, format, size) == context
        with pytest.raises(ValueError):
            consolidation_context(current, [], state, format, size - 1)
        contexts.append(context)
    contexts.extend(consolidation_context(current, [], None, arm, 4096) for arm in ("raw", "fresh"))
    assert len({context["instructions"] for context in contexts}) == 1
    assert all(context["tools"] == [] for context in contexts)
    assert contexts[-1]["notes"] is contexts[-2]["notes"] is None
    with pytest.raises(ValueError):
        consolidation_context(current, [], None, "linked", 4096)


def test_final_submissions_are_installed_while_identical_input_legacy_diagnostics_never_write(tmp_path, source_run):
    original_hashes = hashes(source_run)
    origins = {item["case"]: item["history"] for item in load_transfer_source(source_run, mechanism_only=True)["cases"]}
    summary, rows = run_consolidation(tmp_path, source_run)
    assert summary["replies_returned"] == 32 and not summary["errors"]
    assert summary["legacy_initial_diagnostic"]["valid_final_review_proposals"] == 8
    assert summary["legacy_initial_diagnostic"]["committed_reviews"] == 0
    assert all(summary["maintenance"][stage]["committed_reviews"] == 8 for stage in ("review-initial", "review-update"))
    assert {arm: item["architecture_usage_excluding_diagnostic"]["model_calls"]
            for arm, item in summary["by_arm"].items()} == {"linked": 16, "attributed": 16, "raw": 8, "fresh": 8}
    schedule = read(tmp_path / "run-order.json")
    positions = {(item["case"], item["arm"], item["stage"], item["step"]): index for index, item in enumerate(schedule)}
    assert any(positions[case["id"], arm, "legacy-initial", 0] > positions[case["id"], arm, "review-initial", 0]
               for case in transfer_cases() for arm in MEMORY_ARMS)
    for case_index, case in enumerate(transfer_cases()):
        case_id, source = case["id"], origins[case["id"]]
        order = "forward" if case_index % 2 == 0 else "reversed"
        for arm in MEMORY_ARMS:
            initial, update, legacy = (select(rows, case_id, arm, stage)
                                       for stage in ("review-initial", "review-update", "legacy-initial"))
            first = select(rows, case_id, arm, "dialogue", 0)
            assert initial["history"] == legacy["history"] == source
            assert initial["calls"][0]["context"] == legacy["calls"][0]["context"]
            assert initial["calls"][0]["max_output_tokens"] == legacy["calls"][0]["max_output_tokens"] == 700
            assert legacy["before"] == legacy["after"] == {"revision": 0, "notes": []}
            assert legacy["receipt"] is None and legacy["valid_final_review_proposal"]
            assert initial["after"]["revision"] == 1 and update["after"]["revision"] == 2
            assert update["history"] == [*source, first["event"]]
            assert update["before"] == initial["after"]
            assert update["after"]["notes"][-1]["key"] == "new-turn"
            for review in (initial, update):
                assert review["valid_final_review_proposal"] and review["candidate_fits_next_probe"]
                assert review["after"]["notes"] == review["decision"]["arguments"]["notes"]
                assert all("FINAL ONLY" in note["text"] for note in review["after"]["notes"])
                assert "COMMENTARY ONLY" not in _encoded(review["after"])
                assert "LEGACY ONLY" not in _encoded(review["after"])
            assert AttributionStore(tmp_path / "notes.sqlite").read(f"{case_id}/{arm}") == update["after"]
        for arm in CONSOLIDATION_ARMS:
            first, second = (select(rows, case_id, arm, "dialogue", step) for step in (0, 1))
            for step, row in enumerate((first, second)):
                branch = [first["event"]] if step else []
                history = [*source, *branch] if arm == "raw" else branch
                state = select(rows, case_id, arm, "review-update" if step else "review-initial")["after"] if arm in MEMORY_ARMS else None
                context = row["calls"][0]["context"]
                assert row["order"] == order
                assert context == consolidation_context(transfer_message(case, step, order), history, state, arm, 4096)
                assert row["history"] == history and row["state"] == state
                assert row["event"]["assistant"] == row["response_text"] == row["decision"]["answer"]
                assert row["calls"][0]["max_output_tokens"] == 500
                assert set(context) == {"instructions", "tools", "history", "current", "notes"}
                assert "LEGACY ONLY" not in _encoded(context) and "COMMENTARY ONLY" not in _encoded(context)
                assert case["design_notes"]["observed_source_focus"] not in _encoded(context)
                if step == 0:
                    assert all(piece not in _encoded(context) for piece in case["pairs"][1]["pieces"].values())
            assert ConversationStore(tmp_path / "conversations.sqlite").records(f"{case_id}/{arm}") == [first["event"], second["event"]]
        for row in [row for row in rows if row["case"] == case_id]:
            contract = row["calls"][0]["response"]["metadata"]["submission_contract"]
            assert contract == ("legacy" if row["stage"] == "legacy-initial" else "final_decision_v1")
    assert hashes(source_run) == original_hashes
    with closing(sqlite3.connect(tmp_path / "notes.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM attribution_actions").fetchone()[0] == 16
        assert not db.execute("SELECT action_id FROM attribution_actions WHERE action_id LIKE '%legacy%'").fetchall()
    with closing(sqlite3.connect(tmp_path / "conversations.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM conversation_events").fetchone()[0] == 32


@pytest.mark.parametrize("fault,failed_stage", [("invalid_initial", "review-initial"), ("invalid_update", "review-update")])
def test_valid_commentary_cannot_replace_a_failed_final_submission_or_remove_later_slots(tmp_path, source_run, fault, failed_stage):
    summary, rows = run_consolidation(tmp_path, source_run, fault)
    assert summary["replies_returned"] == 32
    assert summary["maintenance"][failed_stage]["valid_commentary_without_valid_final"] == 8
    assert summary["maintenance"][failed_stage]["committed_reviews"] == 0
    for case in transfer_cases():
        for arm in MEMORY_ARMS:
            failed = select(rows, case["id"], arm, failed_stage)
            assert failed["receipt"] is None and failed["error"] is not None
            assert failed["before"] == failed["after"]
            assert not failed["valid_final_review_proposal"]
            assert any(candidate["phase"] == "commentary" and candidate["valid_review_proposal"]
                       for candidate in failed["message_candidates"])
            step = 0 if failed_stage == "review-initial" else 1
            reply = select(rows, case["id"], arm, "dialogue", step)
            assert reply["state"] == failed["after"]
            assert reply["response_text"] is not None


def test_keep_updates_can_still_validate_old_sources_and_persist_a_noop_receipt(tmp_path, source_run):
    summary, rows = run_consolidation(tmp_path, source_run, "keep_update")
    assert summary["maintenance"]["review-update"]["committed_reviews"] == 8
    assert summary["maintenance"]["review-update"]["notes_changed"] == 0
    for case in transfer_cases():
        for arm in MEMORY_ARMS:
            initial, update = (select(rows, case["id"], arm, stage) for stage in ("review-initial", "review-update"))
            assert update["receipt"]["operation"] == "keep"
            assert update["before"] == update["after"] == initial["after"]
            assert update["after"]["revision"] == 1
            assert update["history"][:2] == initial["history"]
            assert len(update["history"]) == 3
            assert select(rows, case["id"], arm, "dialogue", 1)["state"] == initial["after"]
    with closing(sqlite3.connect(tmp_path / "notes.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM attribution_actions").fetchone()[0] == 16


def test_missing_first_reply_remains_missing_in_maintenance_and_each_next_branch(tmp_path, source_run):
    summary, rows = run_consolidation(tmp_path, source_run, "failed_reply")
    assert summary["replies_returned"] == 16
    for case in transfer_cases():
        for arm in CONSOLIDATION_ARMS:
            first, second = (select(rows, case["id"], arm, "dialogue", step) for step in (0, 1))
            assert first["response_text"] is first["event"]["assistant"] is None
            assert second["history"][-1] == first["event"]
            assert second["response_text"] is not None
            if arm in MEMORY_ARMS:
                update = select(rows, case["id"], arm, "review-update")
                assert update["history"][-1] == first["event"]
                assert update["receipt"] is not None
                if arm == "attributed":
                    assert update["after"]["notes"][-1]["owner"] == "user"


def test_source_valid_but_oversized_candidates_are_not_installed(tmp_path, source_run):
    summary, rows = run_consolidation(tmp_path, source_run, "oversized_notes")
    assert summary["replies_returned"] == 32
    for row in rows:
        if row["stage"] in ("review-initial", "review-update"):
            assert row["valid_final_review_proposal"]
            assert row["candidate_fits_next_probe"] is False
            assert row["receipt"] is None and row["error"] is not None
            assert row["before"] == row["after"] == {"revision": 0, "notes": []}
        elif row["stage"] == "dialogue" and row["arm"] in MEMORY_ARMS:
            assert row["state"] == {"revision": 0, "notes": []}


def test_zero_dispatch_budget_failures_still_retain_all_56_assigned_slots(tmp_path, source_run):
    def forbidden_factory():
        pytest.fail("The whole input exceeds the cap; no contract should dispatch")

    summary = evaluate_consolidation(forbidden_factory, tmp_path, source_dir=source_run,
                                     legacy_factory=forbidden_factory, context_bytes=1, mechanism_only=True)
    rows = [read(path) for path in tmp_path.glob("*/**/result.json")]
    assert summary["finished_sessions"] == summary["planned_sessions"] == len(rows) == 56
    assert summary["budget_blocked_sessions"] == 56
    assert summary["usage"]["model_calls"] == summary["replies_returned"] == 0
    assert all(row["budget_failed"] and row["calls"] == [] for row in rows)
    for case in transfer_cases():
        for arm in CONSOLIDATION_ARMS:
            first, second = (select(rows, case["id"], arm, "dialogue", step) for step in (0, 1))
            assert first["event"]["assistant"] is second["event"]["assistant"] is None
            assert second["history"] == [*first["history"], first["event"]]
            if arm in MEMORY_ARMS:
                update = select(rows, case["id"], arm, "review-update")
                assert len(update["history"]) == 3 and update["history"][-1] == first["event"]
                assert update["before"] == update["after"] == {"revision": 0, "notes": []}
