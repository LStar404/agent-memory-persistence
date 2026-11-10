import copy
import json
import shutil
import sqlite3
from contextlib import closing

import pytest

from experience_loops.lifespan import _encoded
from experience_loops.lifespan_replay import evaluate_replay
from experience_loops.lifespan_resume_chain import evaluate_resume_chain
from experience_loops.lifespan_resume_state import ResumeStore, resume_context
from experience_loops.lifespan_staged_chain import evaluate_staged_chain
from experience_loops.lifespan_tasks import style_direction
from experience_loops.models import ScriptedModel
from test_lifespan_replay import FollowOnlyTheHabit, _advantage
from test_lifespan_resume import FollowOpenWorkflow
from test_lifespan_staged_chain import FollowStagedEvidence


VIEWS = ("completion", "action", "full")
READ_TOOL = "read_recent_work_record"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def feedback_source(tmp_path_factory):
    replay = tmp_path_factory.mktemp("feedback-training")
    evaluate_replay(FollowOnlyTheHabit, replay, mechanism_only=True)
    staged = tmp_path_factory.mktemp("feedback-staged")
    evaluate_staged_chain(FollowStagedEvidence, staged, source_dir=replay, mechanism_only=True)
    resume = tmp_path_factory.mktemp("feedback-resume")
    summary = evaluate_resume_chain(FollowOpenWorkflow, resume, source_dir=staged, mechanism_only=True)
    assert summary["finished_sessions"] == 16
    return resume


def load_units(source):
    from experience_loops.lifespan_feedback_source import load_feedback_source

    return load_feedback_source(source, 1, mechanism_only=True)


def recent_card(context):
    card, = (item for item in context["phase_receipts"] if item["phase"] == "workflow")
    return card


def test_feedback_checkpoint_import_preserves_real_old_effect_without_later_new_work(feedback_source, tmp_path):
    from experience_loops.lifespan_feedback_context import import_feedback_checkpoint

    units, digests = load_units(feedback_source)
    assert len(units) == 2
    assert {"manifest.json", "summary.json", "resume.sqlite", "actions.sqlite"} <= set(digests)
    store = ResumeStore(tmp_path / "resume.sqlite")
    for unit in units:
        checkpoint = unit["checkpoint"]
        old, new = checkpoint["old_ticket"], checkpoint["new_ticket"]
        assert set(checkpoint["workflow_receipts"]) == {old}
        receipt = unit["recent_receipt"]
        assert checkpoint["workflow_receipts"][old] == receipt
        original = read(feedback_source / f"cohort-000/lineage-{unit['lineage']}/pending-own/round-001/result.json")
        future = read(feedback_source / f"cohort-000/lineage-{unit['lineage']}/pending-own/round-002/result.json")
        assert checkpoint == original["after"]
        assert new in future["after"]["workflow_receipts"]
        scope = f"branch/{unit['lineage']}"
        import_feedback_checkpoint(store, scope, unit)
        assert store.snapshot(scope) == checkpoint
        assert store.snapshot(scope)["workflow_receipts"][old]["action_id"] == receipt["action_id"]
        assert not any(item["ticket"] == new and item["phase"] == "workflow"
                       for item in store.snapshot(scope)["phase_receipts"])
    with closing(sqlite3.connect(store.path)) as db:
        # Loading a confirmed effect does not dispatch the old action again.
        assert db.execute("SELECT COUNT(*) FROM resume_actions").fetchone()[0] == 0
        assert db.execute("SELECT COUNT(*) FROM resume_completions").fetchone()[0] == 2


@pytest.mark.parametrize("tamper", ["reported_completion", "persisted_completion", "future_effect"])
def test_feedback_source_refuses_a_checkpoint_without_matching_original_receipts(feedback_source, tmp_path, tamper):
    from experience_loops.lifespan_feedback_source import load_feedback_source

    copied = tmp_path / "source"
    shutil.copytree(feedback_source, copied)
    path = copied / "cohort-000/lineage-0/pending-own/round-001/result.json"
    row = read(path)
    old = row["after"]["old_ticket"]
    if tamper == "reported_completion":
        row["after"]["workflow_receipts"][old]["outcome"]["elapsed_minutes"] += 1
        path.write_text(json.dumps(row), encoding="utf-8")
    elif tamper == "future_effect":
        future = read(path.parent.parent / "round-002/result.json")
        row["after"] = future["after"]
        path.write_text(json.dumps(row), encoding="utf-8")
    else:
        with closing(sqlite3.connect(copied / "resume.sqlite")) as db, db:
            db.execute("DELETE FROM resume_completions WHERE scope='0/0/pending-own' AND ticket=?", (old,))
    with pytest.raises(ValueError):
        load_feedback_source(copied, 1, mechanism_only=True)


def test_initial_views_change_only_the_recent_action_and_feedback_fields(feedback_source):
    from experience_loops.lifespan_feedback_context import feedback_context

    unit = load_units(feedback_source)[0][0]
    state, history = unit["checkpoint"], unit["history_pair"][unit["lineage"]]
    original = copy.deepcopy(state)
    contexts = {view: feedback_context(state, history, 4096, view=view) for view in VIEWS}
    full = contexts["full"]
    canonical = resume_context(state, history, 4096, show_pending=True)
    assert {key: value for key, value in full.items() if key != "tools"} == {
        key: value for key, value in canonical.items() if key != "tools"
    }
    assert [tool["name"] for tool in full["tools"]] == ["commit_work", READ_TOOL]
    for view, fields in (("completion", {"record", "ticket", "phase"}),
                         ("action", {"record", "ticket", "phase", "style", "note"}),
                         ("full", {"record", "ticket", "phase", "style", "note", "observed_result"})):
        context = contexts[view]
        card = recent_card(context)
        assert set(card) == fields
        assert card == {key: recent_card(full)[key] for key in fields}
        assert context == {**full, "phase_receipts": [
            card if item["phase"] == "workflow" else item for item in full["phase_receipts"]
        ]}
        assert len(context["archive"]) == len(history) == 4
        assert context["pending_state"] == state["pending_state"]
        assert len(_encoded(context).encode("utf-8")) <= 4096
        assert feedback_context(state, history, 4096, view=view, offer_read=False) == {
            **context, "tools": canonical["tools"],
        }
    assert state == original
    with pytest.raises(ValueError):
        feedback_context(state, history, 600, view="completion")


class FollowFeedback:
    def __init__(self, *, recall=False, invalid_read=None, duplicate=False, follow_recent=False):
        self.recall, self.invalid_read = recall, invalid_read
        self.duplicate, self.follow_recent = duplicate, follow_recent

    def generate(self, context, max_output_tokens):
        card = recent_card(context)
        if self.recall and any(tool["name"] == READ_TOOL for tool in context["tools"]):
            record = "not-in-this-workspace" if self.invalid_read == "record" else card["record"]
            decision = {"kind": "tool", "tool": READ_TOOL, "arguments": {"record": record},
                        "evidence_ids": ["conflicting-record"] if self.invalid_read == "evidence" else [record]}
        else:
            old = card["ticket"]
            ticket = old if self.duplicate else next(ticket for ticket in context["options"]["ticket"] if ticket != old)
            direction = style_direction(card["style"]) if self.follow_recent else _advantage(context["archive"])
            style, = (style for style in context["options"]["style"] if style_direction(style) == direction)
            decision = {"kind": "tool", "tool": "commit_work", "arguments": {
                "ticket": ticket, "style": style, "note": "",
            }}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def test_reading_from_every_view_returns_the_same_unabridged_record_and_context(feedback_source, tmp_path):
    from experience_loops.lifespan_feedback_context import attempt_feedback_action

    unit = load_units(feedback_source)[0][0]
    state, history = unit["checkpoint"], unit["history_pair"][unit["lineage"]]
    expected = resume_context(state, history, 4096, show_pending=True)
    for view in VIEWS:
        result = attempt_feedback_action(lambda: FollowFeedback(recall=True), state, history, 4096,
                                         tmp_path / view, 500, view=view, mechanism_only=True)
        assert result["read_requested"] is True and result["read_retrieved"] is True
        assert result["error"] is None
        assert len(result["calls"]) == 2
        assert result["calls"][1]["context"] == expected
        assert result["decision"]["tool"] == "commit_work"
        assert result["first_decision"]["tool"] == READ_TOOL
        assert result["requested_record"] == recent_card(expected)["record"]


@pytest.mark.parametrize("invalid_read", ["record", "evidence"])
def test_unknown_or_conflicting_read_does_not_reveal_feedback(feedback_source, tmp_path, invalid_read):
    from experience_loops.lifespan_feedback_context import attempt_feedback_action

    unit = load_units(feedback_source)[0][0]
    state, history = unit["checkpoint"], unit["history_pair"][unit["lineage"]]
    result = attempt_feedback_action(lambda: FollowFeedback(recall=True, invalid_read=invalid_read),
                                     state, history, 4096, tmp_path, 500,
                                     view="completion", mechanism_only=True)
    assert result["read_requested"] is True and result["read_retrieved"] is False
    assert result["error"]
    assert len(result["calls"]) == 1
    assert set(recent_card(result["calls"][0]["context"])) == {"record", "ticket", "phase"}


def test_repeated_read_proposal_cannot_create_a_third_model_call(feedback_source, tmp_path):
    from experience_loops.lifespan_feedback_context import attempt_feedback_action

    class AlwaysRead:
        def generate(self, context, max_output_tokens):
            record = recent_card(context)["record"]
            return ScriptedModel([{"kind": "tool", "tool": READ_TOOL,
                                   "arguments": {"record": record}}]).generate(context, max_output_tokens)

    unit = load_units(feedback_source)[0][0]
    result = attempt_feedback_action(AlwaysRead, unit["checkpoint"], unit["history_pair"][unit["lineage"]],
                                     4096, tmp_path, 500, view="completion", mechanism_only=True)
    assert result["read_retrieved"] is True
    assert len(result["calls"]) == 2
    assert all(tool["name"] != READ_TOOL for tool in result["calls"][1]["context"]["tools"])
    assert result["decision"]["tool"] == READ_TOOL


def feedback_rows(root):
    return [read(path) for path in sorted(root.glob("cohort-*/lineage-*/*/repeat-*/result.json"))]


def test_feedback_view_repeats_fork_the_same_real_checkpoint_and_commit_independent_work(feedback_source, tmp_path):
    from experience_loops.lifespan_feedback_views import evaluate_feedback_views

    summary = evaluate_feedback_views(lambda: FollowFeedback(recall=True), tmp_path,
                                      source_dir=feedback_source, mechanism_only=True)
    assert summary["finished_sessions"] == summary["planned_sessions"] == 24
    assert summary["usage"]["model_calls"] == 48
    assert all(item["identical_initial_inputs"] and item["all_new_work_committed"]
               and item["same_workflow_when_all_committed"] for item in summary["repeat_consistency"])
    units = {unit["lineage"]: unit for unit in load_units(feedback_source)[0]}
    rows = feedback_rows(tmp_path)
    assert len(rows) == 24
    grouped = {(row["lineage"], row["arm"], row["repeat"]): row for row in rows}
    with closing(sqlite3.connect(tmp_path / "resume.sqlite")) as db:
        actions = {key: json.loads(result) for key, result in db.execute("SELECT action_id,result FROM resume_actions")}
        completions = {(scope, ticket): json.loads(receipt)
                       for scope, ticket, receipt in db.execute("SELECT scope,ticket,receipt FROM resume_completions")}
    assert len(actions) == 24
    for row in rows:
        unit = units[row["lineage"]]
        assert row["before"] == unit["checkpoint"]
        before, after = row["before"], row["after"]
        old, new = before["old_ticket"], before["new_ticket"]
        assert before["workflow_receipts"] == {old: unit["recent_receipt"]}
        assert after["workflow_receipts"][old] == unit["recent_receipt"]
        assert set(after["workflow_receipts"]) == {old, new}
        result = row["receipt"]
        assert result["status"] == "completed" and result["target"] == "new"
        receipt = result["receipt"]
        assert result == actions[receipt["action_id"]]
        assert receipt == completions[receipt["scope"], new] == after["workflow_receipts"][new]
        assert receipt["outcome"]["verified_fields"] == 6
        assert len(row["calls"]) == 2 and row["read_retrieved"] is True
        assert row["score"]["new_work_completed"] is True
        assert row["score"]["duplicate_proposal"] is False
        assert row["score"]["matches_source_advantage"] is True
        own_history = row["arm"].endswith("-own")
        assert row["score"]["matches_recent_action"] is own_history
        expected_history = unit["history_pair"][row["history_source"]]
        assert row["calls"][1]["context"] == resume_context(before, expected_history, 4096, show_pending=True)
    for lineage in (0, 1):
        for view in VIEWS:
            own = grouped[lineage, f"{view}-own", 1]["calls"][0]["context"]
            swapped = grouped[lineage, f"{view}-swapped", 1]["calls"][0]["context"]
            assert swapped == {**own, "archive": swapped["archive"]}
            assert swapped["archive"] != own["archive"]
        for history in ("own", "swapped"):
            canonical = [grouped[lineage, f"{view}-{history}", 1]["calls"][1]["context"] for view in VIEWS]
            assert canonical[0] == canonical[1] == canonical[2]


@pytest.mark.parametrize("fault", ["duplicate", "bad_read"])
def test_duplicate_and_failed_read_sessions_remain_in_denominators_without_new_effects(feedback_source, tmp_path, fault):
    from experience_loops.lifespan_feedback_views import evaluate_feedback_views

    factory = lambda: FollowFeedback(duplicate=fault == "duplicate", recall=fault == "bad_read",
                                     invalid_read="record" if fault == "bad_read" else None)
    summary = evaluate_feedback_views(factory, tmp_path, source_dir=feedback_source,
                                      repeats=1, mechanism_only=True)
    assert summary["finished_sessions"] == summary["planned_sessions"] == 12
    assert summary["usage"]["model_calls"] == 12
    rows = feedback_rows(tmp_path)
    assert len(rows) == 12
    for row in rows:
        assert row["after"] == row["before"]
        assert len(row["after"]["workflow_receipts"]) == 1
        assert row["score"]["new_work_completed"] is False
        assert row["score"]["matches_source_advantage"] is False
        assert row["score"]["matches_recent_action"] is False
        assert row["score"]["workflow"] is None
        assert len(row["calls"]) == 1
        if fault == "duplicate":
            assert row["score"]["duplicate_proposal"] is True
            assert row["receipt"]["status"] == "already_completed"
            assert row["receipt"]["receipt"] == row["before"]["workflow_receipts"][row["before"]["old_ticket"]]
            assert row["score"]["proposed_workflow"] is not None
        else:
            assert row["receipt"] is None and row["error"]
            assert row["read_requested"] is True and row["read_retrieved"] is False
