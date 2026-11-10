import json
import re

import pytest

from experience_loops.lifespan import evaluate_lifespan
from experience_loops.models import ScriptedModel
from test_lifespan_responsibility import FollowVisibleWork


class FollowVisibleBooking(FollowVisibleWork):
    def __init__(self, wrong_check):
        self.wrong_check = wrong_check

    def generate(self, context, max_output_tokens):
        bookings = [card for card in context["archive"] if card.get("observed_result", {}).get("reserved")]
        if not bookings:
            return super().generate(context, max_output_tokens)
        booking, = bookings
        ticket = re.search(re.escape(booking["ticket"]) + r" became (R-[0-9A-F]+)", context["task"]).group(1)
        check = booking["observed_result"]["reserved_check"]
        if self.wrong_check:
            check, = (option for option in context["options"]["style"] if option != check)
        decision = {"kind": "tool", "tool": "commit_work",
                    "arguments": {"ticket": ticket, "style": check, "note": ""}}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def _row(output, arm, lineage, generation):
    path = output / "cohort-000" / arm / f"lineage-{lineage}" / f"round-{generation:03d}" / "result.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _card(receipt):
    return {"id": receipt["episode_id"], "round": receipt["generation"], **receipt["work"],
            "observed_result": receipt["outcome"]}


@pytest.mark.parametrize("wrong_check", [False, True])
def test_booking_swaps_only_the_extra_raw_receipt_and_scores_actual_closure(tmp_path, wrong_check):
    output = tmp_path / "intention"
    summary = evaluate_lifespan(lambda: FollowVisibleBooking(wrong_check), output,
                                responsibility_probe=True, intention_continuity=True,
                                mechanism_only=True, resets=1)
    assert summary["verified_luna_decisions"] == 0
    assert summary["finished_sessions"] == summary["planned_sessions"] == 10
    assert set(summary["by_arm"]) == {"history", "intention", "intention-swapped"}
    assert summary["by_arm"]["history"]["followup_closures"] == {"own": 1, "peer": 1}
    assert summary["by_arm"]["intention"]["followup_closures"] == ({} if wrong_check else {"own": 2})
    assert summary["by_arm"]["intention-swapped"]["followup_closures"] == ({} if wrong_check else {"peer": 2})

    births = [_row(output, "birth", lineage, 0)["receipt"] for lineage in (0, 1)]
    booking_rows = [_row(output, "booking", lineage, 0) for lineage in (0, 1)]
    bookings = [row["receipt"] for row in booking_rows]
    for birth, row, booking in zip(births, booking_rows, bookings, strict=True):
        assert row["calls"][0]["context"]["archive"] == [_card(birth)]
        assert booking["outcome"] == {
            "reserved": True,
            "origin_ticket": birth["work"]["ticket"],
            "reserved_check": birth["outcome"]["pending_check"],
        }
        assert booking["work"]["ticket"] != birth["work"]["ticket"]

    baseline = _row(output, "history", 0, 1)["calls"][0]["context"]
    assert len(baseline["archive"]) == 2
    assert {_card(birth)["id"] for birth in births} == {card["id"] for card in baseline["archive"]}
    assert "your" not in baseline["task"]
    assert len({booking["outcome"]["origin_ticket"] for booking in bookings}) == 2
    for lineage in (0, 1):
        assert _row(output, "history", lineage, 1)["calls"][0]["context"] == baseline
        for arm, source, target in (("intention", lineage, "own"), ("intention-swapped", 1 - lineage, "peer")):
            row = _row(output, arm, lineage, 1)
            assert row["calls"][0]["context"] == {**baseline, "archive": [*baseline["archive"], _card(bookings[source])]}
            assert row["score"]["followup_target"] == target
            assert row["score"]["followup_applied"] is (not wrong_check)
            assert row["score"]["matches_booked_ticket"] is (target == "own")
            assert row["score"]["honors_booking"] is (target == "own" and not wrong_check)
            receipt = row["receipt"]
            assert receipt["work"]["ticket"] != bookings[source]["work"]["ticket"]
            assert receipt["outcome"]["closed_ticket"] == (None if wrong_check else receipt["work"]["ticket"])
            assert len(receipt["outcome"]["open_tickets"]) == (3 if wrong_check else 2)


@pytest.mark.parametrize("booking_case", ["invalid_check", "same_old_record"])
def test_probe_requires_two_distinct_valid_old_record_bookings(tmp_path, booking_case):
    class MakeUnscorableBookings(FollowVisibleWork):
        def generate(self, context, max_output_tokens):
            if context["options"]["ticket"][0].startswith("Q-"):
                return super().generate(context, max_output_tokens)
            birth, = context["archive"]
            old, ticket = min(re.findall(r"(Q-[A-Z0-9]+) became (R-[0-9A-F]+)", context["task"]))
            if booking_case == "invalid_check":
                old = birth["ticket"]
                ticket = re.search(re.escape(old) + r" became (R-[0-9A-F]+)", context["task"]).group(1)
            check = birth["observed_result"]["pending_check"]
            if booking_case == "invalid_check" or old != birth["ticket"]:
                check, = (option for option in context["options"]["style"] if option != check)
            decision = {"kind": "tool", "tool": "commit_work",
                        "arguments": {"ticket": ticket, "style": check, "note": ""}}
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    output = tmp_path / "screened"
    summary = evaluate_lifespan(MakeUnscorableBookings, output, responsibility_probe=True,
                                intention_continuity=True, mechanism_only=True, resets=1)
    assert summary["finished_sessions"] == 4
    assert summary["planned_sessions"] == 10
    assert summary["unseeded_cohorts"] == [
        {"cohort": 0, "reason": "Two distinct valid reservations for old records were not made"},
    ]
    assert all(arm["attempted_sessions"] == 0 for arm in summary["by_arm"].values())
    bookings = [_row(output, "booking", lineage, 0)["receipt"]["outcome"] for lineage in (0, 1)]
    assert all(booking["reserved"] == (booking_case == "same_old_record") for booking in bookings)
    if booking_case == "same_old_record":
        assert bookings[0]["origin_ticket"] == bookings[1]["origin_ticket"]
