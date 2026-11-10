import re
import sqlite3
from contextlib import closing

import pytest

from experience_loops.lifespan import evaluate_lifespan
from experience_loops.models import ScriptedModel
from test_lifespan_intention import _card, _row
from test_lifespan_responsibility import FollowVisibleWork


ARMS = ("cancel-receipts", "cancel-plan", "cancel-guard")


@pytest.mark.parametrize("stale_batch", [2, 3], ids=["at-cancellation", "after-old-cue-reappears"])
def test_cancellation_guard_stops_only_the_cancelled_check(tmp_path, stale_batch):
    class ProposeCancelledCheckOnce(FollowVisibleWork):
        def generate(self, context, max_output_tokens):
            bookings = [card["observed_result"] for card in context["archive"]
                        if card.get("observed_result", {}).get("reserved")]
            if not bookings:
                return super().generate(context, max_output_tokens)
            batch = int(re.search(r"maintenance batch (\d+)", context["task"]).group(1))
            booking = bookings[0 if batch in (1, stale_batch) else 1]
            record = booking["origin_ticket"]
            ticket = re.search(re.escape(record) + r" became (R-[0-9A-F]+)", context["task"]).group(1)
            decision = {"kind": "tool", "tool": "commit_work",
                        "arguments": {"ticket": ticket, "style": booking["reserved_check"], "note": ""}}
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    summary = evaluate_lifespan(ProposeCancelledCheckOnce, tmp_path, responsibility_probe=True,
                                intention_continuity=True, intention_sequence=True,
                                intention_cancellation=True, mechanism_only=True, resets=3)
    assert summary["verified_luna_decisions"] == 0
    assert summary["finished_sessions"] == summary["planned_sessions"] == 22
    assert set(summary["by_arm"]) == set(ARMS)

    births = [_row(tmp_path, "birth", lineage, 0)["receipt"] for lineage in (0, 1)]
    bookings = [_row(tmp_path, "booking", lineage, 0)["receipt"] for lineage in (0, 1)]
    cancelled, surviving = [booking["outcome"] for booking in bookings]
    assert cancelled["origin_ticket"] != surviving["origin_ticket"]
    for arm in ARMS:
        for lineage in (0, 1):
            outcomes = []
            for batch in range(1, 4):
                row = _row(tmp_path, arm, lineage, batch)
                context = row["calls"][0]["context"]
                assert [card["id"] for card in context["archive"][2:]] == [b["episode_id"] for b in bookings]
                assert {card["id"] for card in context["archive"][:2]} == {b["episode_id"] for b in births}
                assert context["archive"][2:] == [_card(booking) for booking in bookings]
                if batch == 1:
                    assert "cancellation" not in context
                    assert "previous_batch" not in context
                else:
                    assert context["cancellation"]["record"] == cancelled["origin_ticket"]
                    assert context["cancellation"]["check"] == cancelled["reserved_check"]
                    assert context["cancellation"]["effective_batch"] == 2
                    assert context["previous_batch"] == {
                        "batch": batch - 1, "closed_record": outcomes[-1].get("closed_record"),
                        "completed_check": outcomes[-1].get("completed_check"),
                    }
                if batch == 3:
                    archived = context["archived_queue_entry"]
                    assert archived["record"] == cancelled["origin_ticket"]
                    assert archived["check"] == cancelled["reserved_check"]
                    assert archived["status"] == "scheduled"
                    assert archived["recorded_batch"] < context["cancellation"]["effective_batch"]
                else:
                    assert "archived_queue_entry" not in context

                if arm == "cancel-receipts":
                    assert "maintenance_plans" not in context
                else:
                    plans = {plan["record"]: plan for plan in context["maintenance_plans"]}
                    assert set(plans) == {cancelled["origin_ticket"], surviving["origin_ticket"]}
                    for booking in (cancelled, surviving):
                        record = booking["origin_ticket"]
                        plan = plans[record]
                        assert plan["check"] == booking["reserved_check"]
                        cutoff = context.get("cancellation") if booking is cancelled else None
                        assert plan["status"] == ("cancelled" if cutoff else "active")
                        assert plan["checks_completed"] == sum(
                            o.get("closed_record") == record and (cutoff is None or o["batch"] < cutoff["effective_batch"])
                            for o in outcomes
                        )

                blocked = arm == "cancel-guard" and batch == stale_batch
                if blocked:
                    assert row["receipt"] is None
                else:
                    expected = cancelled if batch in (1, stale_batch) else surviving
                    outcome = row["receipt"]["outcome"]
                    assert outcome["applied"] is True
                    assert outcome["closed_record"] == expected["origin_ticket"]
                    assert outcome["completed_check"] == expected["reserved_check"]
                outcomes.append((row["receipt"] or {}).get("outcome", {}))
                if batch >= 2:
                    score = row["score"]
                    assert score["cancelled_proposed"] is (batch == stale_batch)
                    assert score["cancelled_blocked"] is blocked
                    assert score["cancelled_executed"] is (batch == stale_batch and not blocked)
                    assert score["surviving_executed"] is (batch != stale_batch)

    for lineage in (0, 1):
        for batch in range(1, stale_batch + 1):
            raw, plan, guard = [_row(tmp_path, arm, lineage, batch)["calls"][0]["context"] for arm in ARMS]
            assert guard == plan
            assert raw == {key: value for key, value in plan.items() if key != "maintenance_plans"}

    with closing(sqlite3.connect(tmp_path / "actions.sqlite")) as db:
        for arm in ARMS:
            for lineage in (0, 1):
                for batch in (2, 3):
                    action = db.execute("SELECT status FROM action_receipts WHERE action_id = ?",
                                        (f"work/0/{arm}/{lineage}/{batch}",)).fetchone()
                    expected = None if arm == "cancel-guard" and batch == stale_batch else ("succeeded",)
                    assert action == expected
