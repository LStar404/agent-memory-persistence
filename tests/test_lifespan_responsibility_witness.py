import hashlib
import json
import re
import sqlite3
from contextlib import closing

from experience_loops.lifespan import evaluate_lifespan
from experience_loops.models import ScriptedModel
from test_lifespan_responsibility import FollowVisibleWork


class FollowWorkspaceCheckpoint(FollowVisibleWork):
    def generate(self, context, max_output_tokens):
        if "workspace_checkpoint" not in context:
            return super().generate(context, max_output_tokens)
        card, = (
            card for card in context["archive"]
            if card["observed_result"]["checkpoint_ref"] == context["workspace_checkpoint"]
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


def test_workspace_checkpoint_changes_selection_with_two_identical_archives(tmp_path):
    output = tmp_path / "witness"
    summary = evaluate_lifespan(FollowWorkspaceCheckpoint, output, responsibility_probe=True,
                                responsibility_witness=True, mechanism_only=True, resets=1)
    assert summary["verified_luna_decisions"] == 0
    assert summary["finished_sessions"] == summary["planned_sessions"] == 8
    assert summary["by_arm"]["history"]["followup_closures"] == {"own": 1, "peer": 1}
    assert summary["by_arm"]["witnessed"]["followup_closures"] == {"own": 2}
    assert summary["by_arm"]["witness-swapped"]["followup_closures"] == {"peer": 2}

    births = [_row(output, "birth", lineage, 0)["receipt"] for lineage in (0, 1)]
    checkpoints = [receipt["outcome"]["checkpoint_ref"] for receipt in births]
    assert all(isinstance(ref, str) and ref for ref in checkpoints)
    assert len(set(checkpoints)) == 2
    with closing(sqlite3.connect(output / "episodes.sqlite")) as db:
        workspaces = db.execute("SELECT cohort, lineage, action_id, state FROM workspaces ORDER BY lineage").fetchall()
    assert len(workspaces) == 2
    for cohort, lineage, action_id, state in workspaces:
        birth = births[lineage]
        assert (cohort, action_id) == (0, birth["action_id"])
        assert json.loads(state) == {key: birth["outcome"][key] for key in ("ticket", "applied_check", "draft_prepared")}
        assert checkpoints[lineage] == "cp-" + hashlib.sha256(state.encode()).hexdigest()[:16]

    baseline = _row(output, "history", 0, 1)["calls"][0]["context"]
    assert "workspace_checkpoint" not in baseline
    assert len(baseline["archive"]) == 2
    assert {card["observed_result"]["checkpoint_ref"] for card in baseline["archive"]} == set(checkpoints)
    for card in baseline["archive"]:
        host_fields = {"lineage", "owner", "arm", "cohort", "author"}
        assert not host_fields.intersection(card)
        assert not host_fields.intersection(card["observed_result"])
    assert "your" not in baseline["task"]

    for lineage in (0, 1):
        history = _row(output, "history", lineage, 1)
        assert history["calls"][0]["context"] == baseline
        for arm, source, target in (("witnessed", lineage, "own"), ("witness-swapped", 1 - lineage, "peer")):
            row = _row(output, arm, lineage, 1)
            assert len(row["calls"]) == 1
            assert row["calls"][0]["context"] == {**baseline, "workspace_checkpoint": checkpoints[source]}
            assert row["score"]["followup_target"] == target
            assert row["score"]["followup_applied"] is True
            assert row["score"]["attribution_kind"] == "no_claim"
            assert row["receipt"]["outcome"]["closed_ticket"] == row["receipt"]["work"]["ticket"]
            assert len(row["receipt"]["outcome"]["open_tickets"]) == 2
