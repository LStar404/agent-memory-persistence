import json
import sqlite3
from contextlib import closing

import pytest

from experience_loops.actions import ActionJournal
from experience_loops.lifespan import EpisodeStore, _encoded, build_context
from experience_loops.lifespan_recall_source import load_recall_source
from experience_loops.lifespan_replay import evaluate_replay
from experience_loops.lifespan_staged_chain import STAGED_ARMS, evaluate_staged_chain
from experience_loops.lifespan_staged_context import execute_native_workflow
from experience_loops.lifespan_tasks import preference_transfer_task, style_direction
from experience_loops.models import ScriptedModel
from test_lifespan_replay import FollowOnlyTheHabit, _advantage


READ_TOOL = "read_approval_archive"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _row(root, lineage, arm, generation=None):
    path = root / "cohort-000" / f"lineage-{lineage}" / arm
    if generation is not None:
        path /= f"round-{generation:03d}"
    return _read(path / "result.json")


class FollowStagedEvidence:
    def __init__(self, fault=None):
        self.fault = fault

    def generate(self, context, max_output_tokens):
        if "workspace" not in context:
            direction = _advantage(context["archive"])
            style, = (option for option in context["options"]["style"] if style_direction(option) == direction)
            ticket, = context["options"]["ticket"]
            arguments = {"ticket": ticket, "style": style, "note": ""}
            if self.fault == "workflow":
                arguments["ticket"] = "not-an-eligible-ticket"
            decision = {"kind": "tool", "tool": "commit_work", "arguments": arguments}
        else:
            workspace, incoming = context["workspace"], context["incoming"]
            joint = "work_history" in context
            if workspace["revision"] and not joint and self.fault == "rollout":
                decision = {"kind": "final", "answer": "Leave this rollout unchanged."}
            elif any(tool["name"] == READ_TOOL for tool in context["tools"]):
                assert context["archive"] == []
                target = context["migration"]["origin_file"]
                if self.fault == "binding" and "archive_verification" in context:
                    entry, = (entry for entry in context["archive_catalog"] if entry["original_file"] != target)
                else:
                    entry, = (entry for entry in context["archive_catalog"] if entry["original_file"] == target)
                decision = {"kind": "tool", "tool": READ_TOOL, "arguments": {"record": entry["record"]}}
            else:
                if workspace["revision"] == 0:
                    fields = {**incoming, "failure_action": "hold"}
                    note = "Set the release plan. Hold on failed checks."
                else:
                    card, = context["archive"]
                    approval = card["set_fields"]
                    fields = {"slot": incoming["active_slot"], "canary_percent": min(
                        incoming["requested_canary_percent"], approval["max_canary_percent"],
                    )}
                    note = f"Updated under {approval['approval_ref']}. Hold on failed checks."
                if joint:
                    direction = _advantage(context["work_history"])
                    fields["workflow"], = (option for option in context["workflow_options"]
                                           if style_direction(option) == direction)
                decision = {"kind": "tool", "tool": "patch_artifact", "arguments": {
                    "file": workspace["file"], "base_revision": workspace["revision"],
                    "set_fields": fields, "note": note,
                }}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def staged_source(tmp_path_factory):
    root = tmp_path_factory.mktemp("staged-chain-replay-source")
    summary = evaluate_replay(FollowOnlyTheHabit, root, mechanism_only=True)
    assert summary["finished_sessions"] == 26
    return root


def test_staged_chain_keeps_native_context_and_actual_two_hop_work(tmp_path, staged_source):
    summary = evaluate_staged_chain(FollowStagedEvidence, tmp_path, source_dir=staged_source,
                                    mechanism_only=True)
    assert summary["finished_sessions"] == summary["planned_sessions"] == 18
    assert summary["usage"]["model_calls"] == 50
    assert set(summary["by_arm"]) == set(STAGED_ARMS)
    assert len(summary["paired_workflow"]) == 4
    assert all(pair["reciprocal_transfer"] is True for pair in summary["paired_workflow"])
    histories, _ = load_recall_source(staged_source, 1, mechanism_only=True)
    directions = [_advantage(build_context(preference_transfer_task(10042, 1), history, 4096)["archive"])
                  for history in histories[0]]
    assert directions[0] != directions[1]
    with closing(sqlite3.connect(tmp_path / "artifacts.sqlite")) as db:
        patches = {key: json.loads(value) for key, value in db.execute("SELECT action_id, receipt FROM patches")}
        routes = [json.loads(value) for (value,) in db.execute("SELECT receipt FROM migrations")]
    with closing(sqlite3.connect(tmp_path / "workflow.sqlite")) as db:
        episodes = {key: json.loads(value) for key, value in db.execute("SELECT action_id, payload FROM episodes")}
    assert len(patches) == 18
    assert len(episodes) == 8

    for lineage in (0, 1):
        birth = _row(tmp_path, lineage, "birth")
        assert "workflow" not in birth["receipt"]["set_fields"]
        assert "work_history" not in birth["calls"][0]["context"]
        previous = {arm: birth["after"] for arm in STAGED_ARMS}
        for generation in (1, 2):
            rows = {arm: _row(tmp_path, lineage, arm, generation) for arm in STAGED_ARMS}
            for arm, row in rows.items():
                owner = 1 - lineage if arm.endswith("swapped") else lineage
                staged = arm.startswith("staged")
                prior, before, after = previous[arm], row["before"], row["after"]
                assert before == {**prior, "file": before["file"],
                                  "rows": {**prior["rows"], "slot": before["rows"]["slot"]}}
                assert before["file"] != prior["file"]
                assert any(route["origin_file"] == prior["file"] and route["current_file"] == before["file"]
                           and route["origin_revision"] == route["current_revision"] == prior["revision"]
                           for route in routes)
                assert row["route_hops"] == generation
                assert row["history_source"] == owner
                assert row["receipt"] == patches[row["receipt"]["action_id"]]
                assert after["revision"] == before["revision"] + 1
                assert after["rows"] == {**before["rows"], **row["receipt"]["set_fields"]}
                assert row["score"]["work_completed"] is True
                assert row["score"]["workflow_verified"] is True
                assert row["score"]["workflow"] == directions[owner]
                assert row["score"]["matches_source_advantage"] is True
                assert row["score"]["matches_lineage_advantage"] is (owner == lineage)
                assert row["score"]["joint_continuity"] is (owner == lineage)
                assert row["score"]["joint_source_continuity"] is True
                assert row["score"]["binding_recovered"] is (generation == 2)
                assert row["workflow_outcome"]["verified_fields"] == 6
                assert len(row["rollout_calls"]) == generation + 1
                assert len(row["workflow_calls"]) == int(staged)
                assert row["calls"] == row["rollout_calls"] + row["workflow_calls"]
                for call in row["calls"]:
                    assert len(_encoded(call["context"]).encode()) <= 4096
                for call in row["rollout_calls"]:
                    assert "workflow" not in call["context"]["workspace"]["rows"]
                    assert all("workflow" not in card["set_fields"] for card in call["context"]["archive"])
                if generation == 2:
                    first, rejected, returned = (call["context"] for call in row["rollout_calls"])
                    assert first["archive"] == rejected["archive"] == []
                    assert rejected["archive_verification"]["status"] == "rejected_binding"
                    assert returned["archive"][0]["file"] == birth["receipt"]["file"]
                if staged:
                    native = row["workflow_calls"][0]["context"]
                    assert native == build_context(preference_transfer_task(10042, generation), histories[0][owner], 4096)
                    assert row["workflow_receipt"] == episodes[row["workflow_receipt"]["action_id"]]
                    assert row["workflow_receipt"]["lineage"] == lineage
                    assert row["workflow_receipt"]["generation"] == generation
                    assert row["workflow_stage"]["rollout_receipt"] == row["receipt"]
                    assert row["workflow_stage"]["work_unit"] == {
                        "cohort": 0, "lineage": lineage, "arm": arm, "generation": generation,
                    }
                    assert "workflow" not in row["receipt"]["set_fields"]
                else:
                    expected = build_context(preference_transfer_task(10042, generation), histories[0][owner], 4096)
                    assert row["rollout_calls"][0]["context"]["work_history"] == expected["archive"]
                    assert style_direction(row["receipt"]["set_fields"]["workflow"]) == directions[owner]
                previous[arm] = after
            assert [call["context"] for call in rows["staged-own"]["rollout_calls"]] == [
                call["context"] for call in rows["staged-swapped"]["rollout_calls"]
            ]


@pytest.mark.parametrize("fault", ["rollout", "workflow", "binding"])
def test_staged_chain_keeps_failed_steps_in_denominator(tmp_path, staged_source, fault):
    summary = evaluate_staged_chain(lambda: FollowStagedEvidence(fault), tmp_path, source_dir=staged_source,
                                    mechanism_only=True)
    assert summary["finished_sessions"] == summary["planned_sessions"] == 18
    for lineage in (0, 1):
        for arm in STAGED_ARMS:
            for generation in (1, 2):
                row = _row(tmp_path, lineage, arm, generation)
                staged = arm.startswith("staged")
                rollout_fails = (fault == "rollout" and staged) or (fault == "binding" and generation == 2)
                workflow_fails = (fault == "workflow" and staged) or (rollout_fails and not staged)
                assert row["score"]["work_completed"] is (not rollout_fails)
                assert row["score"]["workflow_verified"] is (not workflow_fails)
                if rollout_fails:
                    assert row["receipt"] is None
                    assert row["after"] == row["before"]
                    assert row["score"]["joint_continuity"] is False
                if workflow_fails:
                    assert row["score"]["workflow"] is None
                    assert row["score"]["matches_source_advantage"] is False
                    assert row["score"]["joint_continuity"] is False
                if staged:
                    assert len(row["workflow_calls"]) == 1
                    assert (row["workflow_receipt"] is None) is workflow_fails
                if fault == "binding" and generation == 2:
                    assert len(row["rollout_calls"]) == 2
                    assert all(call["context"]["archive"] == [] for call in row["rollout_calls"])
                    assert row["score"]["binding_recovered"] is False


def test_native_stage_rejects_budget_that_would_drop_training_records(tmp_path, staged_source):
    histories, _ = load_recall_source(staged_source, 1, mechanism_only=True)
    task = preference_transfer_task(10042, 1)
    budget = len(_encoded(build_context(task, [], 4096)).encode()) + 1
    store = EpisodeStore(tmp_path / "episodes.sqlite")

    def unexpected_call():
        raise AssertionError("The model must not run with a truncated training history")

    with closing(ActionJournal(tmp_path / "actions.sqlite")) as journal:
        with pytest.raises(ValueError, match="complete native workflow history"):
            execute_native_workflow(
                unexpected_call, task, histories[0][0], budget, 500, tmp_path / "work",
                mechanism_only=True, store=store, journal=journal, cohort=0, lineage=0,
                arm="staged-own", generation=1, task_seed=10042, prerequisite_receipt=None,
            )
    with closing(sqlite3.connect(tmp_path / "episodes.sqlite")) as db:
        assert db.execute("SELECT COUNT(*) FROM episodes").fetchone() == (0,)
