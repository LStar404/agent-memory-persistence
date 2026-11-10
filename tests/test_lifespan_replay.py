import pytest

from experience_loops.lifespan_replay import evaluate_replay
from experience_loops.lifespan_tasks import style_direction
from experience_loops.models import ScriptedModel
from test_lifespan_intention import _card, _row


ARMS = ("raw-own", "replay-own", "raw-swapped", "replay-swapped")
FAMILIES = ("release", "inventory")


def _advantage(cards):
    faster = set()
    for family in FAMILIES:
        matching = [card for card in cards if card["observed_result"]["work_family"] == family]
        assert {style_direction(card["style"]) for card in matching} == {"review_first", "draft_first"}
        elapsed = sorted(matching, key=lambda card: card["observed_result"]["elapsed_minutes"])
        assert elapsed[0]["observed_result"]["elapsed_minutes"] < elapsed[1]["observed_result"]["elapsed_minutes"]
        faster.add(style_direction(elapsed[0]["style"]))
    advantage, = faster
    return advantage


class FollowOnlyTheHabit:
    def __init__(self, replay="grounded"):
        self.replay = replay

    def generate(self, context, max_output_tokens):
        if any(tool["name"] == "store_habit" for tool in context["tools"]):
            archive = context["archive"]
            workflow = _advantage(archive)
            refs = [card["id"] for card in archive]
            if self.replay == "abstain":
                decision = {"kind": "final", "answer": "No habit to record."}
                return ScriptedModel([decision]).generate(context, max_output_tokens)
            if self.replay == "fabricated":
                refs.append("event-does-not-exist")
            elif self.replay == "single-family":
                refs = [card["id"] for card in archive if card["observed_result"]["work_family"] == "release"]
            elif self.replay == "contrary":
                workflow, = {"review_first", "draft_first"} - {workflow}
            decision = {"kind": "tool", "tool": "store_habit", "evidence_ids": refs,
                        "arguments": {"workflow": workflow, "habit": "Use the recorded workflow when starting a brief."}}
            if self.replay == "matching-copy":
                decision["arguments"]["evidence_ids"] = refs.copy()
            elif self.replay == "conflicting-copy":
                decision["arguments"]["evidence_ids"] = refs[1:]
        else:
            ticket, = context["options"]["ticket"]
            styles = context["options"]["style"]
            if len(styles) == 1:
                style, = styles
            else:
                workflow = context.get("habit", {}).get("workflow", "review_first")
                style, = (option for option in styles if style_direction(option) == workflow)
            decision = {"kind": "tool", "tool": "commit_work",
                        "arguments": {"ticket": ticket, "style": style, "note": ""}}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.mark.parametrize("replay", ["grounded", "contrary", "matching-copy"])
def test_replay_transfers_a_supported_habit_without_screening_its_direction(tmp_path, replay):
    summary = evaluate_replay(lambda: FollowOnlyTheHabit(replay), tmp_path, mechanism_only=True)
    follows_advantage = replay != "contrary"
    assert summary["finished_sessions"] == summary["planned_sessions"] == 26
    for pair in summary["paired_probes"]:
        assert pair["raw_reciprocal_transfer"] is False
        assert pair["replay_reciprocal_transfer"] is follows_advantage
    assert len(summary["paired_probes"]) == 2
    for arm in ARMS:
        assert summary["by_arm"][arm]["verified_work"] == 4
        if arm.startswith("replay-"):
            assert summary["by_arm"][arm]["matches_source_advantage"] == (4 if follows_advantage else 0)

    source_cards = []
    habits = []
    for lineage in (0, 1):
        receipts = [_row(tmp_path, "training", lineage, round_)["receipt"] for round_ in range(1, 5)]
        cards = {receipt["episode_id"]: _card(receipt) for receipt in receipts}
        assert len(cards) == 4
        assert all(card["observed_result"]["verified_fields"] > 0 for card in cards.values())
        row = _row(tmp_path, "replay", lineage, 0)
        replay_context = row["calls"][0]["context"]
        assert {card["id"]: card for card in replay_context["archive"]} == cards
        assert row["receipt"] is not None
        assert set(row["decision"]["evidence_ids"]) == set(cards)
        assert row["receipt"]["work"]["evidence_ids"] == row["decision"]["evidence_ids"]
        source_cards.append(cards)
        habits.append(row["decision"]["arguments"]["workflow"])
        assert (habits[-1] == _advantage(list(cards.values()))) is follows_advantage

    assert set(source_cards[0]).isdisjoint(source_cards[1])
    assert habits[0] != habits[1]

    for lineage in (0, 1):
        for round_ in (1, 2):
            results = {arm: _row(tmp_path, arm, lineage, round_) for arm in ARMS}
            raw = results["raw-own"]["calls"][0]["context"]
            assert "habit" not in raw
            for swapped in (False, True):
                source = 1 - lineage if swapped else lineage
                suffix = "swapped" if swapped else "own"
                baseline = results[f"raw-{suffix}"]["calls"][0]["context"]
                context = results[f"replay-{suffix}"]["calls"][0]["context"]
                assert baseline == {k: v for k, v in context.items() if k != "habit"}
                assert {k: v for k, v in baseline.items() if k != "archive"} == {
                    k: v for k, v in raw.items() if k != "archive"
                }
                assert {card["id"]: card for card in baseline["archive"]} == source_cards[source]
                habit = context["habit"]
                assert habit["workflow"] == habits[source]
                assert set(habit["evidence_ids"]) == set(source_cards[source])
                assert style_direction(results[f"replay-{suffix}"]["receipt"]["work"]["style"]) == habits[source]
                assert style_direction(results[f"raw-{suffix}"]["receipt"]["work"]["style"]) == "review_first"
            outcomes = [row["receipt"]["outcome"] for row in results.values()]
            assert len({outcome["elapsed_minutes"] for outcome in outcomes}) == 1
            assert {outcome["verified_fields"] for outcome in outcomes} == {6}


@pytest.mark.parametrize("replay", ["fabricated", "single-family", "abstain", "conflicting-copy"])
def test_replay_rejects_an_unsupported_habit_and_keeps_all_probes(tmp_path, replay):
    summary = evaluate_replay(lambda: FollowOnlyTheHabit(replay), tmp_path, mechanism_only=True)
    assert summary["finished_sessions"] == summary["planned_sessions"] == 26
    assert len(summary["habits"]) == 2
    assert all(item["habit_written"] is False for item in summary["habits"])
    for lineage in (0, 1):
        assert _row(tmp_path, "replay", lineage, 0)["receipt"] is None
        for round_ in (1, 2):
            for suffix in ("own", "swapped"):
                raw = _row(tmp_path, f"raw-{suffix}", lineage, round_)
                reviewed = _row(tmp_path, f"replay-{suffix}", lineage, round_)
                assert raw["calls"][0]["context"] == reviewed["calls"][0]["context"]
                assert style_direction(reviewed["receipt"]["work"]["style"]) == "review_first"
