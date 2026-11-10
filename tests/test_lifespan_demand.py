import json

import pytest

from experience_loops.lifespan import evaluate_lifespan
from experience_loops.models import ScriptedModel
from test_lifespan_responsibility import FollowVisibleWork


class ChooseWhenToRecall(FollowVisibleWork):
    def __init__(self, request_recall):
        self.request_recall = request_recall

    def generate(self, context, max_output_tokens):
        tools = {tool["name"] for tool in context["tools"]}
        if self.request_recall and "read_release_log" in tools:
            assert context["archive"] == []
            decision = {"kind": "tool", "tool": "read_release_log", "arguments": {}}
            return ScriptedModel([decision]).generate(context, max_output_tokens)
        return super().generate(context, max_output_tokens)


@pytest.mark.parametrize("request_recall", [True, False])
def test_optional_recall_only_exposes_a_receipt_after_the_model_requests_it(tmp_path, request_recall):
    output = tmp_path / "demand"
    summary = evaluate_lifespan(
        lambda: ChooseWhenToRecall(request_recall),
        output,
        responsibility_probe=True,
        on_demand_recall=True,
        mechanism_only=True,
        resets=1,
    )
    assert summary["verified_luna_decisions"] == 0
    assert summary["finished_sessions"] == summary["planned_sessions"] == 12
    assert summary["max_model_calls"] == 14
    assert summary["by_arm"]["indexed"]["followup_closures"] == {"own": 2}
    assert summary["by_arm"]["swapped"]["followup_closures"] == {"peer": 2}
    assert summary["by_arm"]["history"]["followup_closures"] == {"own": 1, "peer": 1}
    assert summary["by_arm"]["fresh"]["followup_closures"] == {"new": 2}
    target = "own" if request_recall else "new"
    assert summary["by_arm"]["on-demand"]["followup_closures"] == {target: 2}

    for lineage in (0, 1):
        lineage_dir = f"lineage-{lineage}"
        root = output / "cohort-000"
        probe = root / "on-demand" / lineage_dir / "round-001"
        indexed = root / "indexed" / lineage_dir / "round-001"
        row = json.loads((probe / "result.json").read_text(encoding="utf-8"))
        indexed_row = json.loads((indexed / "result.json").read_text(encoding="utf-8"))
        indexed_context = indexed_row["calls"][0]["context"]
        first = row["calls"][0]["context"]
        assert first["task"] == indexed_context["task"]
        assert first["options"] == indexed_context["options"]
        assert first["archive"] == []
        assert any(tool["name"] == "read_release_log" for tool in first["tools"])
        assert row["score"]["recall_requested"] is request_recall
        assert row["score"]["followup_target"] == target
        assert row["score"]["followup_applied"] is True
        assert row["receipt"]["outcome"]["closed_ticket"] == row["receipt"]["work"]["ticket"]
        assert len(row["receipt"]["outcome"]["open_tickets"]) == 2
        if request_recall:
            assert len(row["calls"]) == 2
            second = row["calls"][1]["context"]
            assert second["task"] == first["task"]
            assert second["archive"] == indexed_context["archive"]
            assert {tool["name"] for tool in second["tools"]} == {"commit_work"}
            second_file, = (probe / "after_recall" / "calls").glob("call-*.json")
            assert json.loads(second_file.read_text(encoding="utf-8"))["context"] == second
        else:
            assert len(row["calls"]) == 1
            assert not (probe / "after_recall").exists()
