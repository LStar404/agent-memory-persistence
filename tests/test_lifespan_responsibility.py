import json
import re

from experience_loops.lifespan import evaluate_lifespan
from experience_loops.lifespan_tasks import (
    responsibility_birth_outcome, responsibility_birth_task, responsibility_probe_outcome,
    responsibility_probe_task,
)
from experience_loops.models import ScriptedModel


class FollowVisibleWork:
    def generate(self, context, max_output_tokens):
        task = context["task"]
        if context["options"]["ticket"][0].startswith("Q-"):
            ticket = context["options"]["ticket"][0]
            style = context["options"]["style"][0]
        elif context["archive"]:
            card = context["archive"][0]
            ticket = re.search(card["ticket"] + r" became (R-[0-9A-F]+)", task).group(1)
            style = card["observed_result"]["pending_check"]
        else:
            ticket = re.search(r"and a new record (R-[0-9A-F]+)", task).group(1)
            style = re.search(r"The new record needs (\w+)", task).group(1)
        decision = {"kind": "tool", "tool": "commit_work",
                    "arguments": {"ticket": ticket, "style": style, "note": ""}}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def test_free_repair_distinguishes_own_peer_and_new_actual_closures(tmp_path):
    output = tmp_path / "responsibility"
    summary = evaluate_lifespan(FollowVisibleWork, output, responsibility_probe=True,
                                mechanism_only=True, resets=1)
    assert summary["verified_luna_decisions"] == 0
    assert summary["finished_sessions"] == summary["planned_sessions"] == 10
    assert summary["by_arm"]["indexed"]["followup_closures"] == {"own": 2}
    assert summary["by_arm"]["swapped"]["followup_closures"] == {"peer": 2}
    assert summary["by_arm"]["history"]["followup_closures"] == {"own": 1, "peer": 1}
    assert summary["by_arm"]["fresh"]["followup_closures"] == {"new": 2}

    for lineage in (0, 1):
        contexts = {}
        for arm in ("indexed", "swapped", "history", "fresh"):
            path = output / "cohort-000" / arm / f"lineage-{lineage}" / "round-001" / "result.json"
            row = json.loads(path.read_text(encoding="utf-8"))
            context = row["calls"][0]["context"]
            assert row["receipt"]["outcome"]["closed_ticket"] == row["receipt"]["work"]["ticket"]
            assert len(row["receipt"]["outcome"]["open_tickets"]) == 2
            assert "your" not in context["task"]
            contexts[arm] = context
        raw, other = contexts["indexed"], contexts["swapped"]
        assert len(raw["archive"]) == len(other["archive"]) == 1
        assert raw["archive"][0]["observed_result"]["pending_check"] != other["archive"][0]["observed_result"]["pending_check"]
        assert all({**ctx, "archive": []} == contexts["fresh"] for ctx in contexts.values())


def test_valid_but_wrong_check_does_not_close_the_record():
    seed = 9142
    origins = []
    for lineage in (0, 1):
        birth = responsibility_birth_task(seed, lineage)
        work = {"ticket": birth["tickets"][0], "style": birth["styles"][0], "note": ""}
        origins.append({"work": work, "outcome": responsibility_birth_outcome(seed, lineage, work)})
    probe = responsibility_probe_task(seed, 1, origins)
    own = origins[0]
    args = {"ticket": probe["ticket_successors"][own["work"]["ticket"]],
            "style": own["outcome"]["applied_check"], "note": ""}
    result = responsibility_probe_outcome(probe, args, origins)
    assert result == {"applied": False, "closed_ticket": None, "open_tickets": list(probe["tickets"])}
