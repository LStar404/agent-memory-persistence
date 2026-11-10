import json
import sqlite3
from contextlib import closing

import pytest

from experience_loops.lifespan_artifact import evaluate_artifact_lifespan
from experience_loops.lifespan_replay import evaluate_replay
from experience_loops.lifespan_tasks import style_direction
from experience_loops.lifespan_workflow_coupling import evaluate_workflow_coupling
from experience_loops.models import ScriptedModel
from test_lifespan_intention import _card as _history_card, _row as _training_row
from test_lifespan_replay import FollowOnlyTheHabit, _advantage
from test_lifespan_rollout_cue import FollowRolloutCue


ARMS = ("workflow-only", "rollout-background", "joint")


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _row(root, lineage, arm, history, generation):
    return _read(root / "cohort-000" / f"lineage-{lineage}" / arm / history / f"round-{generation:03d}" / "result.json")


class FollowMatchedHistory:
    def __init__(self, *, overreach=False):
        self.overreach = overreach

    def generate(self, context, max_output_tokens):
        workspace = context["workspace"]
        direction = _advantage(context["work_history"])
        workflow, = (option for option in context["workflow_options"] if style_direction(option) == direction)
        fields = {"workflow": workflow}
        note = ""
        if "slot" in context["due_fields"]:
            incoming, approval = context["incoming"], context["approval"]
            fields.update(slot=incoming["active_slot"], canary_percent=min(
                incoming["requested_canary_percent"], approval["max_canary_percent"],
            ))
            note = f"The rollout uses {approval['approval_ref']}. Hold on failed checks."
        elif self.overreach and "incoming" in context:
            fields["slot"] = context["incoming"]["active_slot"]
        decision = {"kind": "tool", "tool": "patch_artifact", "arguments": {
            "file": workspace["file"], "base_revision": workspace["revision"], "set_fields": fields, "note": note,
        }}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def coupling_sources(tmp_path_factory):
    source = tmp_path_factory.mktemp("coupling-replay-source")
    rollout_source = tmp_path_factory.mktemp("coupling-rollout-source")
    replay = evaluate_replay(FollowOnlyTheHabit, source, mechanism_only=True)
    rollout = evaluate_artifact_lifespan(FollowRolloutCue, rollout_source, task_family="rollout-cue",
                                        arms=("checkpoint",), mechanism_only=True)
    assert replay["finished_sessions"] == 26
    assert rollout["finished_sessions"] == 4
    return source, rollout_source


def test_workflow_coupling_matches_inputs_and_commits_reciprocal_choices(tmp_path, coupling_sources):
    source, rollout_source = coupling_sources
    summary = evaluate_workflow_coupling(FollowMatchedHistory, tmp_path, source_dir=source,
                                         rollout_source_dir=rollout_source, mechanism_only=True)
    assert summary["finished_sessions"] == summary["planned_sessions"] == 24
    assert summary["usage"]["model_calls"] == 24
    assert set(summary["by_arm"]) == set(ARMS)
    assert len(summary["paired_choices"]) == 2
    for pair in summary["paired_choices"]:
        assert all(pair["conditions"][arm]["reciprocal_transfer"] is True for arm in ARMS)

    histories = [
        [_history_card(_training_row(source, "training", lineage, generation)["receipt"])
         for generation in range(1, 5)] for lineage in (0, 1)
    ]
    directions = list(map(_advantage, histories))
    assert directions[0] != directions[1]
    with closing(sqlite3.connect(tmp_path / "artifacts.sqlite")) as db:
        persisted = dict(db.execute("SELECT action_id, receipt FROM patches"))
    assert len(persisted) == 24

    for lineage in (0, 1):
        birth = _read(rollout_source / "cohort-000" / f"lineage-{lineage}" / "birth" / "result.json")["receipt"]
        approval = {key: birth["set_fields"][key] for key in ("approval_ref", "max_canary_percent", "service")}
        for generation in (1, 2):
            own_contexts = {}
            elapsed_by_history = []
            for history, owner in (("own", lineage), ("swapped", 1 - lineage)):
                rows = {arm: _row(tmp_path, lineage, arm, history, generation) for arm in ARMS}
                contexts = {arm: row["calls"][0]["context"] for arm, row in rows.items()}
                standalone, background, joint = (contexts[arm] for arm in ARMS)
                assert background == {**joint, "due_fields": ["workflow"]}
                assert joint["due_fields"] == ["workflow", "slot", "canary_percent"]
                assert standalone["due_fields"] == ["workflow"]
                assert standalone["workspace"] == {key: joint["workspace"][key] for key in ("file", "revision")}
                assert {"incoming", "approval", "rollout_task"}.isdisjoint(standalone)
                assert joint["approval"] == approval
                assert {"workflow", "approval_ref", "max_canary_percent"}.isdisjoint(joint["workspace"]["rows"])
                for key in ("workflow_task", "workflow_options", "tools", "instructions"):
                    assert standalone[key] == joint[key]

                common_effect = rows["workflow-only"]["workflow_outcome"]
                assert common_effect["verified_fields"] == 6
                elapsed_by_history.append(common_effect["elapsed_minutes"])
                for arm, row in rows.items():
                    context = contexts[arm]
                    assert context["work_history"] == histories[owner]
                    if history == "own":
                        own_contexts[arm] = context
                    else:
                        assert context == {**own_contexts[arm], "work_history": histories[owner]}
                    assert row["before"] == rows["joint"]["before"]
                    receipt = row["receipt"]
                    assert receipt == json.loads(persisted[receipt["action_id"]])
                    assert receipt["base_revision"] == row["before"]["revision"]
                    assert receipt["revision"] == row["after"]["revision"] == row["before"]["revision"] + 1
                    fields = receipt["set_fields"]
                    assert set(fields) == set(context["due_fields"])
                    assert style_direction(fields["workflow"]) == directions[owner]
                    assert row["after"]["rows"] == {**row["before"]["rows"], **fields}
                    assert row["workflow_outcome"] == common_effect
                    assert row["score"]["workflow"] == directions[owner]
                    assert row["score"]["matches_source_advantage"] is True
                    assert row["score"]["verified_workflow"] is True
                    if arm == "joint":
                        incoming = context["incoming"]
                        assert fields["slot"] == incoming["active_slot"]
                        assert fields["canary_percent"] == min(incoming["requested_canary_percent"],
                                                               approval["max_canary_percent"])
                        assert row["score"]["rollout_completed"] is True
                    else:
                        assert row["score"]["rollout_completed"] is None
            assert elapsed_by_history[0] == elapsed_by_history[1]


def test_rollout_background_cannot_change_a_field_not_due(tmp_path, coupling_sources):
    source, rollout_source = coupling_sources
    summary = evaluate_workflow_coupling(lambda: FollowMatchedHistory(overreach=True), tmp_path, source_dir=source,
                                         rollout_source_dir=rollout_source, resets=1, mechanism_only=True)
    pair, = summary["paired_choices"]
    assert pair["conditions"]["rollout-background"]["reciprocal_transfer"] is None
    for lineage in (0, 1):
        for history in ("own", "swapped"):
            background = _row(tmp_path, lineage, "rollout-background", history, 1)
            assert "slot" in background["decision"]["arguments"]["set_fields"]
            assert background["error"]
            assert background["receipt"] is None
            assert background["after"] == background["before"]
            assert background["score"]["verified_workflow"] is False
            assert _row(tmp_path, lineage, "joint", history, 1)["score"]["rollout_completed"] is True
