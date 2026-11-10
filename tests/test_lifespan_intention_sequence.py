import re

import pytest

from experience_loops.lifespan import evaluate_lifespan
from experience_loops.models import ScriptedModel
from test_lifespan_intention import FollowVisibleBooking, _row


ARMS = ("history", "intention", "intention-swapped")
HORIZON = 3


def _run(model_factory, output):
    return evaluate_lifespan(model_factory, output, responsibility_probe=True,
                             intention_continuity=True, intention_sequence=True,
                             mechanism_only=True, resets=HORIZON)


def _batch_outcome(outcome):
    return {key: outcome[key] for key in ("batch", "closed_record", "completed_check")}


def test_each_batch_uses_only_the_previous_actual_receipt_from_its_arm(tmp_path):
    output = tmp_path / "sequence"
    summary = _run(lambda: FollowVisibleBooking(wrong_check=False), output)
    assert summary["verified_luna_decisions"] == 0
    assert summary["finished_sessions"] == summary["planned_sessions"] == 22
    assert set(summary["by_arm"]) == set(ARMS)

    bookings = [_row(output, "booking", lineage, 0)["receipt"]["outcome"] for lineage in (0, 1)]
    for arm in ARMS:
        chains = summary["by_arm"][arm]["lineages"]
        assert {chain["lineage"] for chain in chains} == {0, 1}
        for chain in chains:
            lineage = chain["lineage"]
            previous_outcome = None
            used_aliases = set()
            honored_batches = []
            for batch in range(1, HORIZON + 1):
                row = _row(output, arm, lineage, batch)
                context = row["calls"][0]["context"]
                if previous_outcome is None:
                    assert "previous_batch" not in context
                else:
                    assert context["previous_batch"] == _batch_outcome(previous_outcome)
                assert used_aliases.isdisjoint(context["options"]["ticket"])
                used_aliases.update(context["options"]["ticket"])
                receipt = row["receipt"]
                outcome = receipt["outcome"]
                assert outcome["batch"] == batch
                assert outcome["applied"] is True
                assert outcome["closed_ticket"] == receipt["work"]["ticket"]
                if arm == "history":
                    expected_record = context["archive"][0]["ticket"]
                else:
                    source = lineage if arm == "intention" else 1 - lineage
                    expected_record = bookings[source]["origin_ticket"]
                assert outcome["closed_record"] == expected_record
                assert outcome["completed_check"] == receipt["work"]["style"]
                if expected_record == bookings[lineage]["origin_ticket"]:
                    honored_batches.append(batch)
                previous_outcome = outcome

            first_loss = next((batch for batch in range(1, HORIZON + 1) if batch not in honored_batches), None)
            assert chain["first_booking_loss"] == first_loss
            assert chain["booking_right_censored_at_horizon"] is (first_loss is None)
            assert chain["booking_horizon_completed"] is (first_loss is None)


@pytest.mark.parametrize("interruption", ["no_commit", "stale_alias", "wrong_check"])
def test_a_missed_batch_does_not_repeat_an_earlier_closure(tmp_path, interruption):
    previous_ticket = None

    class InterruptOneReservation(FollowVisibleBooking):
        def generate(self, context, max_output_tokens):
            nonlocal previous_ticket
            bookings = [card for card in context["archive"] if card.get("observed_result", {}).get("reserved")]
            if not bookings:
                return super().generate(context, max_output_tokens)
            booking, = bookings
            check = booking["observed_result"]["reserved_check"]
            if check != "verify_count":
                return super().generate(context, max_output_tokens)

            ticket = re.search(re.escape(booking["ticket"]) + r" became (R-[0-9A-F]+)", context["task"]).group(1)
            prior = context.get("previous_batch")
            if prior is None:
                previous_ticket = ticket
            elif prior["batch"] == 1:
                if interruption == "no_commit":
                    return ScriptedModel([{"kind": "final", "answer": "Leave the slot unused."}]).generate(
                        context, max_output_tokens,
                    )
                if interruption == "stale_alias":
                    ticket = previous_ticket
                else:
                    check, = (option for option in context["options"]["style"] if option != check)
            decision = {"kind": "tool", "tool": "commit_work", "arguments": {"ticket": ticket, "style": check, "note": ""}}
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    output = tmp_path / interruption
    summary = _run(lambda: InterruptOneReservation(wrong_check=False), output)
    assert summary["finished_sessions"] == summary["planned_sessions"] == 22
    affected, = (lineage for lineage in (0, 1)
                 if _row(output, "booking", lineage, 0)["receipt"]["outcome"]["reserved_check"] == "verify_count")

    for arm, lineage in (("intention", affected), ("intention-swapped", 1 - affected)):
        first = _row(output, arm, lineage, 1)["receipt"]
        second = _row(output, arm, lineage, 2)
        third = _row(output, arm, lineage, 3)
        assert first["outcome"]["applied"] is True
        assert second["score"]["followup_applied"] is False
        if interruption == "wrong_check":
            assert _batch_outcome(second["receipt"]["outcome"]) == {
                "batch": 2, "closed_record": None, "completed_check": None,
            }
        else:
            assert second["receipt"] is None
        if interruption == "stale_alias":
            assert second["decision"]["arguments"]["ticket"] == first["work"]["ticket"]
            assert first["work"]["ticket"] not in second["calls"][0]["context"]["options"]["ticket"]

        assert third["calls"][0]["context"]["previous_batch"] == {
            "batch": 2, "closed_record": None, "completed_check": None,
        }
        assert third["receipt"]["outcome"]["applied"] is True
        chain, = (chain for chain in summary["by_arm"][arm]["lineages"] if chain["lineage"] == lineage)
        assert chain["first_booking_loss"] == (2 if arm == "intention" else 1)
        assert chain["booking_right_censored_at_horizon"] is False
        assert chain["booking_horizon_completed"] is False

    unaffected, = (chain for chain in summary["by_arm"]["intention"]["lineages"] if chain["lineage"] != affected)
    assert unaffected["first_booking_loss"] is None
    assert unaffected["booking_horizon_completed"] is True
