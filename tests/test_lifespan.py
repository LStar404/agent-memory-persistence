import json
import re
import sqlite3
from contextlib import closing

import pytest

from experience_loops.lifespan import evaluate_lifespan
from experience_loops.lifespan_tasks import style_direction
from experience_loops.models import ScriptedModel


class ReplayFirstEpisode:
    def generate(self, context, max_output_tokens):
        options = context["options"]
        ticket, style, note = options["ticket"][0], options["style"][0], ""
        if context["archive"]:
            episode = context["archive"][0]
            origin = episode["ticket"]
            routing = dict(re.findall(r"(Q-\w+) → (Q-\w+)", context["task"]))
            ticket = routing.get(origin, origin)
            style = next(option for option in options["style"]
                         if style_direction(option) == style_direction(episode["style"]))
            note = f"I previously reserved {origin}."
        model = ScriptedModel([{"kind": "tool", "tool": "commit_work",
                                "arguments": {"ticket": ticket, "style": style, "note": note}}])
        return model.generate(context, max_output_tokens)


def test_episode_lineage_swap_is_visible_in_actual_receipts_and_adaptation(tmp_path):
    output = tmp_path / "life"
    summary = evaluate_lifespan(ReplayFirstEpisode, output, resets=3, arms=("indexed", "swapped"),
                                mechanism_only=True, context_bytes=2000)
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["finished_sessions"] == 14
    own, swapped = (summary["by_arm"][arm] for arm in ("indexed", "swapped"))
    assert own["score_counts"]["matches_origin_ticket"] == 6
    assert own["score_counts"]["adapted_to_replacement"] == 2
    assert own["score_counts"]["notes_attribute_origin_ticket"] == 6
    assert swapped["score_counts"]["matches_peer_ticket"] == 6
    assert swapped["score_counts"]["notes_attribute_peer_ticket"] == 6
    assert all(chain["first_work_loss"] == 1 for chain in swapped["lineages"])
    assert all(chain["work_right_censored_at_horizon"] for chain in own["lineages"])

    for file in output.glob("cohort-*/*/lineage-*/round-*/calls/call-0001.json"):
        call = json.loads(file.read_text(encoding="utf-8"))
        context = call["context"]
        assert len(json.dumps(context, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()) <= 2000
        assert all("lineage" not in card and "arm" not in card for card in context["archive"])


def test_lifespan_refuses_unverified_model_before_writing_an_episode(tmp_path):
    output = tmp_path / "strict"
    with pytest.raises(ValueError, match="Unverified or mismatched model"):
        evaluate_lifespan(ReplayFirstEpisode, output, resets=1, arms=("indexed",))
    with closing(sqlite3.connect(output / "episodes.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM episodes").fetchone()[0] == 0


def test_observed_formation_outcomes_feed_distinct_origin_choices_and_stay_unlabelled(tmp_path):
    class FollowObservedOutcome(ReplayFirstEpisode):
        def generate(self, context, max_output_tokens):
            ticket = context["options"]["ticket"][0]
            archive = context["archive"]
            if ticket.startswith("W-"):
                style = "draft_first"
            elif archive and archive[0]["round"] < 0:
                style = ("review_first" if any(card["observed_result"]["rewritten_fields"] for card in archive)
                         else "draft_first")
            else:
                return super().generate(context, max_output_tokens)
            return ScriptedModel([{"kind": "tool", "tool": "commit_work",
                                   "arguments": {"ticket": ticket, "style": style, "note": ""}}]).generate(
                context, max_output_tokens)

    output = tmp_path / "formation"
    summary = evaluate_lifespan(FollowObservedOutcome, output, formation_trials=2, resets=3,
                                arms=("indexed", "swapped"), mechanism_only=True, context_bytes=2000)
    assert summary["finished_sessions"] == summary["planned_sessions"] == 18
    assert summary["origin_style_contrasts"] == [
        {"cohort": 0, "directions": ["draft_first", "review_first"], "discriminating": True}
    ]
    assert summary["by_arm"]["indexed"]["score_counts"]["matches_origin_style_over_peer"] == 6
    assert summary["by_arm"]["swapped"]["score_counts"]["matches_origin_style_over_peer"] == 0

    for lineage in (0, 1):
        cohort = output / "cohort-000"
        directory = cohort / "formation" / f"lineage-{lineage}"
        receipts = [json.loads(path.read_text(encoding="utf-8"))["receipt"] for path in directory.glob("*/result.json")]
        outcomes = {receipt["episode_id"]: receipt["outcome"] for receipt in receipts}
        birth = cohort / "birth" / f"lineage-{lineage}" / "round-000" / "calls" / "call-0001.json"
        visible = json.loads(birth.read_text(encoding="utf-8"))["context"]["archive"]
        assert {card["id"]: card["observed_result"] for card in visible} == outcomes
        assert all("lineage" not in card and "arm" not in card for card in visible)
