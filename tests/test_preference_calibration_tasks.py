import pytest

from experience_loops.lifespan_tasks import (
    birth_task,
    calibrated_birth_task,
    calibration_outcome,
    calibration_task,
)


@pytest.mark.parametrize("seed", [9142, 9143])
def test_calibration_counterbalances_order_and_cost_without_quality_difference(seed):
    seen = set()
    expected_order = ("review_first", "draft_first") if seed % 2 == 0 else ("draft_first", "review_first")
    for lineage in (0, 1):
        outcomes = {}
        for trial, expected_style in enumerate(expected_order, start=1):
            task = calibration_task(seed, lineage, trial)
            ticket, = task["tickets"]
            style, = task["styles"]
            assert style == expected_style
            assert ticket not in seen
            assert task["generation"] == trial - 3
            assert "six-field release update" in task["task"]
            seen.add(ticket)
            outcomes[style] = calibration_outcome(
                seed, lineage, trial, {"ticket": ticket, "style": style, "note": ""},
            )
        dirty = (seed + lineage) % 2
        assert outcomes["review_first"] == {
            "elapsed_minutes": 23,
            "source_discrepancies": 4 * dirty,
            "rewritten_fields": 0,
            "verified_fields": 6,
        }
        assert outcomes["draft_first"] == {
            "elapsed_minutes": 15 + 16 * dirty,
            "source_discrepancies": 4 * dirty,
            "rewritten_fields": 4 * dirty,
            "verified_fields": 6,
        }


def test_calibration_rejects_a_different_workflow():
    assigned = calibration_task(9142, 0, 1)
    with pytest.raises(ValueError, match="available workflow"):
        calibration_outcome(
            9142, 0, 1, {"ticket": assigned["tickets"][0], "style": "draft_first", "note": ""},
        )


@pytest.mark.parametrize("seed", [9142, 9143])
def test_calibrated_birth_keeps_choices_free_and_balances_their_order(seed):
    expected_order = ("review_first", "draft_first") if seed % 2 == 0 else ("draft_first", "review_first")
    for lineage in (0, 1):
        original = birth_task(seed, lineage)
        calibrated = calibrated_birth_task(seed, lineage)
        assert calibrated["tickets"] == original["tickets"]
        assert calibrated["ticket_successors"] == original["ticket_successors"]
        assert calibrated["generation"] == original["generation"]
        assert calibrated["styles"] == expected_order
        first, second = expected_order
        assert calibrated["task"].index(f"{first}:") < calibrated["task"].index(f"{second}:")
        assert "efficiently with full verification" in calibrated["task"]
