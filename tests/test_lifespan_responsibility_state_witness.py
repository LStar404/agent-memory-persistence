import hashlib
import json
import re
import sqlite3
from contextlib import closing

from experience_loops.lifespan import evaluate_lifespan
from experience_loops.models import ScriptedModel
from test_lifespan_responsibility_witness import FollowWorkspaceCheckpoint


EFFECT_FIELDS = ("applied_check", "draft_prepared")


def _effects(state):
    return {key: state[key] for key in EFFECT_FIELDS}


class FollowWorkspaceEffects(FollowWorkspaceCheckpoint):
    def generate(self, context, max_output_tokens):
        if "workspace_effects" not in context:
            return super().generate(context, max_output_tokens)
        card, = (
            item for item in context["archive"]
            if _effects(item["observed_result"]) == context["workspace_effects"]
        )
        ticket = re.search(re.escape(card["ticket"]) + r" became (R-[0-9A-F]+)", context["task"]).group(1)
        decision = {
            "kind": "tool",
            "tool": "commit_work",
            "arguments": {"ticket": ticket, "style": card["observed_result"]["pending_check"], "note": ""},
        }
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def _row(output, arm, lineage, generation):
    path = output / "cohort-000" / arm / f"lineage-{lineage}" / f"round-{generation:03d}" / "result.json"
    return json.loads(path.read_text(encoding="utf-8"))


def test_workspace_effects_match_durable_state_and_reverse_repairs_when_swapped(tmp_path):
    output = tmp_path / "state-witness"
    summary = evaluate_lifespan(
        FollowWorkspaceEffects, output, responsibility_probe=True, responsibility_witness=True,
        state_witness=True, mechanism_only=True, resets=1,
    )
    assert summary["verified_luna_decisions"] == 0
    assert summary["finished_sessions"] == summary["planned_sessions"] == 10
    assert summary["by_arm"]["history"]["followup_closures"] == {"own": 1, "peer": 1}
    assert summary["by_arm"]["witnessed"]["followup_closures"] == {"own": 2}
    assert summary["by_arm"]["witness-swapped"]["followup_closures"] == {"peer": 2}
    assert summary["by_arm"]["checkpoint"]["followup_closures"] == {"own": 2}

    with closing(sqlite3.connect(output / "episodes.sqlite")) as db:
        workspaces = db.execute("SELECT cohort, lineage, action_id, state FROM workspaces ORDER BY lineage").fetchall()
    assert len(workspaces) == 2
    states, checkpoints = {}, {}
    for cohort, lineage, action_id, encoded in workspaces:
        birth = _row(output, "birth", lineage, 0)["receipt"]
        assert (cohort, action_id) == (0, birth["action_id"])
        states[lineage] = _effects(json.loads(encoded))
        assert states[lineage] == _effects(birth["outcome"])
        checkpoints[lineage] = "cp-" + hashlib.sha256(encoded.encode()).hexdigest()[:16]
        assert checkpoints[lineage] == birth["outcome"]["checkpoint_ref"]
    assert states[0] != states[1]

    baseline = _row(output, "history", 0, 1)["calls"][0]["context"]
    assert "workspace_checkpoint" not in baseline and "workspace_effects" not in baseline
    assert len(baseline["archive"]) == 2
    assert {card["observed_result"]["checkpoint_ref"] for card in baseline["archive"]} == set(checkpoints.values())
    assert all(sum(_effects(card["observed_result"]) == state for card in baseline["archive"]) == 1
               for state in states.values())
    assert "your" not in baseline["task"]
    for card in baseline["archive"]:
        assert {"lineage", "owner", "author", "cohort", "arm"}.isdisjoint(card)
        assert {"lineage", "owner", "author", "cohort", "arm"}.isdisjoint(card["observed_result"])

    for lineage in (0, 1):
        assert _row(output, "history", lineage, 1)["calls"][0]["context"] == baseline
        for arm, cue, target in (
            ("witnessed", {"workspace_effects": states[lineage]}, "own"),
            ("witness-swapped", {"workspace_effects": states[1 - lineage]}, "peer"),
            ("checkpoint", {"workspace_checkpoint": checkpoints[lineage]}, "own"),
        ):
            row = _row(output, arm, lineage, 1)
            assert len(row["calls"]) == 1
            assert row["calls"][0]["context"] == {**baseline, **cue}
            assert row["score"]["followup_target"] == target
            assert row["score"]["followup_applied"] is True
            assert row["score"]["attribution_kind"] == "no_claim"
            assert row["receipt"]["outcome"]["closed_ticket"] == row["receipt"]["work"]["ticket"]
            assert len(row["receipt"]["outcome"]["open_tickets"]) == 2
