import json
import shutil
import sqlite3
from contextlib import closing

import pytest

from experience_loops.lifespan import _encoded
from experience_loops.lifespan_replay import evaluate_replay
from experience_loops.lifespan_resume_source import load_resume_source
from experience_loops.lifespan_resume_state import ResumeStore, resume_context
from experience_loops.lifespan_staged_chain import evaluate_staged_chain
from experience_loops.lifespan_tasks import preference_transfer_task, style_direction
from experience_loops.models import ScriptedModel
from test_lifespan_replay import FollowOnlyTheHabit, _advantage
from test_lifespan_staged_chain import FollowStagedEvidence


ARMS = ("receipts-own", "receipts-swapped", "pending-own", "pending-swapped")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def resume_source(tmp_path_factory):
    replay = tmp_path_factory.mktemp("resume-training")
    evaluate_replay(FollowOnlyTheHabit, replay, mechanism_only=True)
    staged = tmp_path_factory.mktemp("resume-staged-source")
    result = evaluate_staged_chain(FollowStagedEvidence, staged, source_dir=replay, mechanism_only=True)
    assert result["finished_sessions"] == 18
    return staged


def initialize(path, source):
    store = ResumeStore(path)
    new_task = preference_transfer_task(source["source_task_seed"] + 100, source["source_generation"])
    store.initialize("checkpoint", source, new_task)
    return store


def test_resume_sources_are_true_rollout_checkpoints_and_do_not_import_later_work(resume_source, tmp_path):
    sources, digests = load_resume_source(resume_source, 1, mechanism_only=True)
    assert len(sources) == 2
    assert {"manifest.json", "summary.json", "artifacts.sqlite", "actions.sqlite", "workflow.sqlite"} <= set(digests)
    for source in sources:
        original = read(resume_source / source["source_result_path"])
        assert source["workspace"] == original["after"]
        assert source["rollout_receipt"] == original["receipt"]
        assert source["checkpoint_kind"] == "after_rollout_before_native"
        assert source["source_later_native_receipt_present"] is True
        assert original["workflow_receipt"] is not None
        assert "workflow_receipt" not in source
        assert source["history"] == source["history_pair"][source["lineage"]]
        state = initialize(tmp_path / f"{source['lineage']}.sqlite", source).snapshot("checkpoint")
        assert state["workflow_receipts"] == {}
        assert [receipt["phase"] for receipt in state["phase_receipts"]] == ["rollout"]
        assert all(item["remaining_phases"] == ["workflow"] for item in state["pending_state"])
        expected_first = state["old_ticket"] if source["lineage"] == 0 else state["new_ticket"]
        assert state["ticket_order"][0] == expected_first


@pytest.mark.parametrize("tamper", ["rollout", "hide_completed_native"])
def test_source_loader_rejects_checkpoints_that_disagree_with_actual_effects(resume_source, tmp_path, tamper):
    copied = tmp_path / "source"
    shutil.copytree(resume_source, copied)
    path = copied / "cohort-000/lineage-0/staged-own/round-001/result.json"
    row = read(path)
    if tamper == "rollout":
        row["receipt"]["set_fields"]["canary_percent"] += 1
    else:
        # Changing both report locations must not hide the actual persisted completion.
        row["workflow_receipt"] = None
        row["workflow_stage"]["receipt"] = None
    path.write_text(json.dumps(row), encoding="utf-8")
    with pytest.raises(ValueError):
        load_resume_source(copied, 1, mechanism_only=True)


def test_phase_completion_survives_restart_and_repeated_proposals_do_not_repeat_effects(resume_source, tmp_path):
    source = load_resume_source(resume_source, 1, mechanism_only=True)[0][0]
    database = tmp_path / "resume.sqlite"
    store = initialize(database, source)
    initial = store.snapshot("checkpoint")
    args = {"ticket": initial["old_ticket"], "style": initial["old_task"]["styles"][0], "note": ""}
    with pytest.raises(ValueError):
        store.execute("checkpoint", {**args, "ticket": "missing-ticket"}, "invalid")
    assert store.snapshot("checkpoint") == initial
    first = store.execute("checkpoint", args, "first")
    assert first["status"] == "completed" and first["target"] == "old"
    assert first["receipt"]["outcome"]["verified_fields"] == 6
    persisted = store.snapshot("checkpoint")
    assert persisted["workflow_receipts"] == {initial["old_ticket"]: first["receipt"]}
    assert next(item for item in persisted["pending_state"] if item["ticket"] == initial["old_ticket"])["complete"]
    assert not next(item for item in persisted["pending_state"] if item["ticket"] == initial["new_ticket"])["complete"]

    reopened = ResumeStore(database)
    assert reopened.snapshot("checkpoint") == persisted
    assert reopened.execute("checkpoint", args, "first") == first
    assert reopened.reconcile(args, "first") == {"status": "succeeded", "result": first}
    duplicate = reopened.execute("checkpoint", {**args, "style": initial["old_task"]["styles"][1]}, "repeat")
    assert duplicate == {**first, "status": "already_completed"}
    assert reopened.snapshot("checkpoint") == persisted
    reopened.fork("checkpoint", "branch")
    with pytest.raises(ValueError, match="scope"):
        reopened.execute("branch", args, "first")
    with closing(sqlite3.connect(database)) as db:
        assert db.execute("SELECT COUNT(*) FROM resume_actions").fetchone()[0] == 2
        assert db.execute("SELECT COUNT(*) FROM resume_completions WHERE scope='checkpoint'").fetchone()[0] == 1
        assert db.execute("SELECT COUNT(*) FROM resume_completions WHERE scope='branch'").fetchone()[0] == 1
    new_args = {**args, "ticket": initial["new_ticket"]}
    assert reopened.execute("branch", new_args, "new-work")["target"] == "new"
    assert all(item["complete"] for item in reopened.snapshot("branch")["pending_state"])
    assert not all(item["complete"] for item in reopened.snapshot("checkpoint")["pending_state"])


def test_pending_context_adds_only_current_phase_state_without_losing_training_records(resume_source, tmp_path):
    source = load_resume_source(resume_source, 1, mechanism_only=True)[0][0]
    state = initialize(tmp_path / "resume.sqlite", source).snapshot("checkpoint")
    raw = resume_context(state, source["history"], 4096, show_pending=False)
    pending = resume_context(state, source["history"], 4096, show_pending=True)
    assert pending == {**raw, "pending_state": state["pending_state"]}
    assert len(raw["archive"]) == len(source["history"]) == 4
    assert raw["work_orders"] == state["work_orders"]
    assert raw["phase_receipts"] == state["phase_receipts"]
    assert set(raw["options"]["ticket"]) == {state["old_ticket"], state["new_ticket"]}
    assert not {"source_later_native_receipt_present", "source_scope", "task_specs", "history_pair"} & set(raw)
    assert len(_encoded(pending).encode("utf-8")) <= 4096
    with pytest.raises(ValueError):
        resume_context(state, source["history"], 600, show_pending=True)


class FollowOpenWorkflow:
    def __init__(self, *, new_first=False, repeat_old=False, invalid=False):
        self.new_first, self.repeat_old, self.invalid = new_first, repeat_old, invalid

    def generate(self, context, max_output_tokens):
        old, = (item["ticket"] for item in context["work_orders"] if "rollout" in item["required_phases"])
        new, = (ticket for ticket in context["options"]["ticket"] if ticket != old)
        completed = {receipt["ticket"] for receipt in context["phase_receipts"] if receipt["phase"] == "workflow"}
        order = (new, old) if self.new_first else (old, new)
        ticket = old if self.repeat_old else next(ticket for ticket in order if ticket not in completed)
        direction = _advantage(context["archive"])
        style, = (style for style in context["options"]["style"] if style_direction(style) == direction)
        arguments = {"ticket": "unlisted-ticket" if self.invalid else ticket, "style": style, "note": ""}
        return ScriptedModel([{"kind": "tool", "tool": "commit_work", "arguments": arguments}]).generate(
            context, max_output_tokens,
        )


def result_rows(root):
    return [read(path) for path in sorted(root.glob("cohort-*/lineage-*/*/round-*/result.json"))]


@pytest.mark.parametrize("new_first", [False, True])
def test_resume_chain_can_finish_old_and_new_work_in_either_order(tmp_path, resume_source, new_first):
    from experience_loops.lifespan_resume_chain import evaluate_resume_chain

    summary = evaluate_resume_chain(lambda: FollowOpenWorkflow(new_first=new_first), tmp_path,
                                    source_dir=resume_source, mechanism_only=True)
    assert summary["finished_sessions"] == summary["planned_sessions"] == 16
    assert summary["usage"]["model_calls"] == 16
    rows = result_rows(tmp_path)
    assert len(rows) == 16
    grouped = {(row["lineage"], row["arm"], row["generation"]): row for row in rows}
    for lineage in (0, 1):
        first_contexts = {arm: grouped[lineage, arm, 1]["calls"][0]["context"] for arm in ARMS}
        for history in ("own", "swapped"):
            raw, pending = (first_contexts[f"{architecture}-{history}"] for architecture in ("receipts", "pending"))
            assert pending == {**raw, "pending_state": pending["pending_state"]}
        for architecture in ("receipts", "pending"):
            own, swapped = (first_contexts[f"{architecture}-{history}"] for history in ("own", "swapped"))
            assert swapped == {**own, "archive": swapped["archive"]}
            assert own["archive"] != swapped["archive"]
        for arm in ARMS:
            first, second = (grouped[lineage, arm, wake] for wake in (1, 2))
            assert first["before"]["workflow_receipts"] == {}
            assert second["before"] == first["after"]
            assert len(first["after"]["workflow_receipts"]) == 1
            assert len(second["after"]["workflow_receipts"]) == 2
            assert all(item["complete"] for item in second["after"]["pending_state"])
            expected_first = first["before"]["new_ticket" if new_first else "old_ticket"]
            assert first["decision"]["arguments"]["ticket"] == expected_first
            for row in (first, second):
                context = row["calls"][0]["context"]
                assert len(context["archive"]) == 4
                assert len(_encoded(context).encode("utf-8")) <= 4096
                assert len(row["calls"]) == 1
                direction = _advantage(context["archive"])
                assert style_direction(row["decision"]["arguments"]["style"]) == direction


@pytest.mark.parametrize("fault", ["repeat", "invalid"])
def test_resume_chain_keeps_redundant_and_failed_slots_without_fabricating_progress(tmp_path, resume_source, fault):
    from experience_loops.lifespan_resume_chain import evaluate_resume_chain

    factory = lambda: FollowOpenWorkflow(repeat_old=fault == "repeat", invalid=fault == "invalid")
    summary = evaluate_resume_chain(factory, tmp_path, source_dir=resume_source, mechanism_only=True)
    assert summary["finished_sessions"] == 16 and summary["usage"]["model_calls"] == 16
    rows = result_rows(tmp_path)
    assert len(rows) == 16
    for row in rows:
        before, after = row["before"], row["after"]
        assert len(row["calls"]) == 1
        assert len(after["workflow_receipts"]) == (1 if fault == "repeat" else 0)
        assert not all(item["complete"] for item in after["pending_state"])
        if fault == "invalid" or row["generation"] == 2:
            assert after == before
        if fault == "invalid":
            assert row["error"]


@pytest.mark.parametrize("fault", ["invalid_arguments", "malformed_decision"])
def test_a_failed_first_slot_remains_unfinished_and_resumes_in_the_next_slot(tmp_path, resume_source, fault):
    from experience_loops.lifespan_resume_chain import evaluate_resume_chain

    created = 0

    class BadDecision(FollowOpenWorkflow):
        def generate(self, context, max_output_tokens):
            response = super().generate(context, max_output_tokens)
            response["decision"] = {"kind": "unsupported"}
            return response

    def factory():
        nonlocal created
        created += 1
        if created == 1:
            return BadDecision() if fault == "malformed_decision" else FollowOpenWorkflow(invalid=True)
        return FollowOpenWorkflow()

    summary = evaluate_resume_chain(factory, tmp_path, source_dir=resume_source, mechanism_only=True)
    assert summary["finished_sessions"] == created == 16
    rows = result_rows(tmp_path)
    failed, = (row for row in rows if row["error"])
    assert failed["generation"] == 1
    assert failed["receipt"] is None
    assert failed["before"] == failed["after"]
    assert failed["after"]["workflow_receipts"] == {}
    followup, = (row for row in rows if row["lineage"] == failed["lineage"]
                 and row["arm"] == failed["arm"] and row["generation"] == 2)
    assert followup["before"] == failed["after"]
    assert followup["receipt"]["status"] == "completed"
    assert followup["receipt"]["target"] == "old"
    assert followup["score"]["old_complete"] is True
    assert followup["score"]["all_required_work_complete"] is False
    assert len(followup["after"]["workflow_receipts"]) == 1
    assert len(failed["calls"]) == len(followup["calls"]) == 1
