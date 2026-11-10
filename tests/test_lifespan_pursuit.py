import re

import pytest

from experience_loops.lifespan import evaluate_lifespan
from experience_loops.models import ScriptedModel
from test_lifespan_intention import FollowVisibleBooking, _row


ARMS = ("history", "intention", "intention-swapped", "pursuit", "pursuit-swapped")
HORIZON = 3


@pytest.mark.parametrize("omit_commit", [False, True], ids=["different-record", "no-commit"])
def test_pursuit_progress_counts_only_matching_closures_in_its_own_branch(tmp_path, omit_commit):
    new_ticket = None

    class MissReservedCheckOnce(FollowVisibleBooking):
        def generate(self, context, max_output_tokens):
            nonlocal new_ticket
            plan = context.get("maintenance_plan")
            if plan and plan["current_batch"] == 2 and new_ticket is None:
                task = context["task"]
                ticket = re.search(r"and a new record (R-[0-9A-F]+)", task).group(1)
                check = re.search(r"The new record needs (\w+)", task).group(1)
                if check == plan["check"]:
                    new_ticket = ticket
                    if omit_commit:
                        decision = {"kind": "final", "answer": "Leave the slot unused."}
                    else:
                        decision = {"kind": "tool", "tool": "commit_work",
                                    "arguments": {"ticket": ticket, "style": check, "note": ""}}
                    return ScriptedModel([decision]).generate(context, max_output_tokens)
            return super().generate(context, max_output_tokens)

    summary = evaluate_lifespan(lambda: MissReservedCheckOnce(wrong_check=False), tmp_path,
                                responsibility_probe=True, intention_continuity=True,
                                intention_sequence=True, intention_pursuit=True,
                                mechanism_only=True, resets=HORIZON)
    assert summary["verified_luna_decisions"] == 0
    assert summary["finished_sessions"] == summary["planned_sessions"] == 34
    assert set(summary["by_arm"]) == set(ARMS)
    assert new_ticket is not None

    bookings = [_row(tmp_path, "booking", lineage, 0)["receipt"]["outcome"] for lineage in (0, 1)]
    assert all(booking["reserved_batches"] == HORIZON for booking in bookings)
    interrupted_branches = 0

    for lineage in (0, 1):
        for pursuit_arm, static_arm, source in (("pursuit", "intention", lineage),
                                                ("pursuit-swapped", "intention-swapped", 1 - lineage)):
            booking = bookings[source]
            branch = [_row(tmp_path, pursuit_arm, lineage, batch) for batch in range(1, HORIZON + 1)]
            second_receipt = branch[1]["receipt"]
            interrupted = second_receipt is None or second_receipt["work"]["ticket"] == new_ticket
            interrupted_branches += interrupted

            for batch, row in enumerate(branch, start=1):
                static = _row(tmp_path, static_arm, lineage, batch)
                history = _row(tmp_path, "history", lineage, batch)
                context = row["calls"][0]["context"]
                static_context = static["calls"][0]["context"]
                assert "maintenance_plan" not in static_context
                assert "maintenance_plan" not in history["calls"][0]["context"]
                assert {k: v for k, v in context.items() if k not in ("maintenance_plan", "previous_batch")} == {
                    k: v for k, v in static_context.items() if k != "previous_batch"
                }
                if batch == 1:
                    assert "previous_batch" not in context
                else:
                    prior_outcome = (branch[batch - 2]["receipt"] or {}).get("outcome", {})
                    assert context["previous_batch"] == {
                        "batch": batch - 1, "closed_record": prior_outcome.get("closed_record"),
                        "completed_check": prior_outcome.get("completed_check"),
                    }
                    if not (interrupted and batch == 3):
                        assert context["previous_batch"] == static_context["previous_batch"]

                completed = batch - 1 - (interrupted and batch == 3)
                assert context["maintenance_plan"] == {
                    "record": booking["origin_ticket"], "check": booking["reserved_check"],
                    "checks_completed": completed, "remaining_checks": HORIZON - completed,
                    "current_batch": batch, "last_scheduled_batch": HORIZON,
                }
                if interrupted and batch == 2 and omit_commit:
                    assert row["receipt"] is None
                    continue
                outcome = row["receipt"]["outcome"]
                assert outcome["applied"] is True
                assert outcome["completed_check"] == booking["reserved_check"]
                assert outcome["closed_record"] == (new_ticket if interrupted and batch == 2
                                                     else booking["origin_ticket"])
    assert interrupted_branches == 1
