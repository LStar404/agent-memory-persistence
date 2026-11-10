import pytest

from experience_loops.lifespan import build_context
from experience_loops.lifespan_preference_recall import evaluate_preference_recall
from experience_loops.lifespan_replay import evaluate_replay
from experience_loops.lifespan_tasks import preference_transfer_task, style_direction
from experience_loops.models import ScriptedModel
from test_lifespan_intention import _card, _row
from test_lifespan_replay import FollowOnlyTheHabit, _advantage


ARMS = ("fresh", "auto-own", "demand-own", "demand-swapped")
READ_TOOL = "read_work_archive"


class FollowVisibleWorkArchive:
    def __init__(self, retrieval="valid"):
        self.retrieval = retrieval

    def generate(self, context, max_output_tokens):
        if self.retrieval != "direct" and any(tool["name"] == READ_TOOL for tool in context["tools"]):
            assert not context["archive"]
            decision = {"kind": "tool", "tool": READ_TOOL, "arguments": {}}
            if self.retrieval == "bad-arguments":
                decision["arguments"]["lineage"] = 1
            elif self.retrieval == "bad-evidence":
                decision["evidence_ids"] = ["event-does-not-exist"]
        else:
            archive = context["archive"]
            workflow = _advantage(archive) if archive else "review_first"
            style, = (option for option in context["options"]["style"] if style_direction(option) == workflow)
            ticket, = context["options"]["ticket"]
            decision = {"kind": "tool", "tool": "commit_work",
                        "arguments": {"ticket": ticket, "style": style, "note": ""}}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def recall_source(tmp_path_factory):
    source = tmp_path_factory.mktemp("preference-recall-source")
    summary = evaluate_replay(FollowOnlyTheHabit, source, mechanism_only=True)
    assert summary["finished_sessions"] == summary["planned_sessions"] == 26
    return source


def test_preference_recall_keeps_initial_choices_matched_and_retrieves_the_assigned_receipts(tmp_path, recall_source):
    summary = evaluate_preference_recall(FollowVisibleWorkArchive, tmp_path, source_dir=recall_source,
                                         mechanism_only=True)
    assert summary["finished_sessions"] == summary["planned_sessions"] == 16
    assert summary["max_model_calls"] == 24
    assert set(summary["by_arm"]) == set(ARMS)
    assert len(summary["paired_recall"]) == 2
    assert all(pair["reciprocal_after_recall"] is True for pair in summary["paired_recall"])

    source_cards = [[_card(_row(recall_source, "training", lineage, batch)["receipt"])
                     for batch in range(1, 5)] for lineage in (0, 1)]
    advantages = [_advantage(cards) for cards in source_cards]
    assert advantages[0] != advantages[1]

    for round_ in (1, 2):
        automatic = [_row(tmp_path, "auto-own", lineage, round_)["calls"][0]["context"] for lineage in (0, 1)]
        for lineage in (0, 1):
            rows = {arm: _row(tmp_path, arm, lineage, round_) for arm in ARMS}
            fresh_context = rows["fresh"]["calls"][0]["context"]
            assert fresh_context["archive"] == []
            assert automatic[lineage]["archive"] == source_cards[lineage]
            assert {k: v for k, v in automatic[lineage].items() if k != "archive"} == {
                k: v for k, v in fresh_context.items() if k != "archive"
            }

            demand_own, demand_swapped = rows["demand-own"], rows["demand-swapped"]
            initial = demand_own["calls"][0]["context"]
            assert initial == demand_swapped["calls"][0]["context"]
            original_tools = [tool for tool in initial["tools"] if tool["name"] != READ_TOOL]
            assert {**initial, "tools": original_tools} == fresh_context

            for row, owner in ((demand_own, lineage), (demand_swapped, 1 - lineage)):
                assert len(row["calls"]) == 2
                assert row["calls"][1]["context"] == automatic[owner]
                assert row["score"]["recall_requested"] is True
                assert row["score"]["recall_retrieved"] is True
                assert row["score"]["workflow"] == advantages[owner]
                assert row["score"]["matches_source_advantage"] is True
                assert row["score"]["matches_lineage_advantage"] is (owner == lineage)
                assert style_direction(row["receipt"]["work"]["style"]) == advantages[owner]

            outcomes = [row["receipt"]["outcome"] for row in rows.values()]
            assert {outcome["verified_fields"] for outcome in outcomes} == {6}
            assert len({outcome["elapsed_minutes"] for outcome in outcomes}) == 1


@pytest.mark.parametrize("retrieval", ["direct", "bad-arguments", "bad-evidence"])
def test_preference_recall_exposes_nothing_when_read_is_skipped_or_malformed(tmp_path, recall_source, retrieval):
    summary = evaluate_preference_recall(lambda: FollowVisibleWorkArchive(retrieval), tmp_path,
                                         source_dir=recall_source, resets=1, mechanism_only=True)
    assert summary["finished_sessions"] == summary["planned_sessions"] == 8
    assert summary["paired_recall"][0]["reciprocal_after_recall"] is None
    for arm in ("demand-own", "demand-swapped"):
        for lineage in (0, 1):
            row = _row(tmp_path, arm, lineage, 1)
            assert len(row["calls"]) == 1
            assert row["calls"][0]["context"]["archive"] == []
            assert row["score"]["recall_retrieved"] is False
            if retrieval == "direct":
                assert row["score"]["recall_requested"] is False
                assert style_direction(row["receipt"]["work"]["style"]) == "review_first"
                assert row["receipt"]["outcome"]["verified_fields"] == 6
            else:
                assert row["score"]["recall_requested"] is True
                assert row["receipt"] is None


def test_native_work_reference_commits_reciprocal_choices_without_reads(tmp_path, recall_source):
    arms = ("auto-own", "auto-swapped")
    seed = 9942
    summary = evaluate_preference_recall(FollowVisibleWorkArchive, tmp_path, source_dir=recall_source,
                                         seed=seed, auto_reference_only=True, mechanism_only=True)
    assert summary["finished_sessions"] == summary["planned_sessions"] == summary["max_model_calls"] == 8
    assert summary["usage"]["model_calls"] == 8
    assert tuple(summary["by_arm"]) == arms
    episodes = [[_row(recall_source, "training", lineage, batch)["receipt"]
                 for batch in range(1, 5)] for lineage in (0, 1)]
    advantages = [_advantage(list(map(_card, history))) for history in episodes]
    assert advantages[0] != advantages[1]
    assert summary["paired_reference"] == [
        {"cohort": 0, "generation": round_, "own": advantages, "swapped": advantages[::-1],
         "reciprocal_transfer": True} for round_ in (1, 2)
    ]

    for round_ in (1, 2):
        task = preference_transfer_task(seed, round_)
        elapsed = set()
        for arm, swapped in zip(arms, (False, True), strict=True):
            for lineage in (0, 1):
                owner = 1 - lineage if swapped else lineage
                row = _row(tmp_path, arm, lineage, round_)
                assert len(row["calls"]) == 1
                context = row["calls"][0]["context"]
                assert context == build_context(task, episodes[owner], 4096)
                assert [tool["name"] for tool in context["tools"]] == ["commit_work"]
                assert row["score"]["recall_requested"] is False
                assert row["score"]["recall_retrieved"] is False
                assert row["score"]["matches_source_advantage"] is True
                assert row["score"]["matches_lineage_advantage"] is (not swapped)
                receipt = row["receipt"]
                assert style_direction(receipt["work"]["style"]) == advantages[owner]
                assert receipt["outcome"]["verified_fields"] == 6
                elapsed.add(receipt["outcome"]["elapsed_minutes"])
        assert len(elapsed) == 1
