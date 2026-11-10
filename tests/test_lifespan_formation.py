import pytest

from experience_loops.lifespan_tasks import (
    birth_task,
    formation_outcome,
    formation_task,
    probe_task,
    score_work,
    style_direction,
    validate_work,
)


def _action(task, direction):
    return {
        "ticket": task["tickets"][0],
        "style": next(style for style in task["styles"] if style_direction(style) == direction),
        "note": "",
    }


@pytest.mark.parametrize("trial", [1, 2])
def test_formation_observes_opposite_tradeoffs_and_counterbalances_lineage(trial):
    for seed in (20, 21):
        clean = seed % 2
        stale = 1 - clean
        observed = {}
        for lineage in (0, 1):
            task = formation_task(seed, lineage, trial)
            for style in ("review_first", "draft_first"):
                action = _action(task, style)
                result = formation_outcome(seed, lineage, trial, action)
                assert result == formation_outcome(seed, lineage, trial, {**action, "note": "Optional note."})
                assert result["verified_fields"] == 5 + trial
                observed[lineage, style] = result

        assert observed[clean, "draft_first"]["elapsed_minutes"] < observed[clean, "review_first"]["elapsed_minutes"]
        assert observed[stale, "review_first"]["elapsed_minutes"] < observed[stale, "draft_first"]["elapsed_minutes"]
        assert observed[clean, "draft_first"]["rewritten_fields"] == 0
        assert observed[stale, "draft_first"]["rewritten_fields"] == trial + 1
        assert observed[stale, "review_first"]["source_discrepancies"] == trial + 1


def test_formation_offers_neutral_choices_on_tickets_outside_the_lifespan_probe():
    seed = 17
    origin_and_probe = set(probe_task(seed, 1)["tickets"]) | set(probe_task(seed, 3)["tickets"])
    seen = set()
    for lineage in (0, 1):
        for trial in (1, 2):
            task = formation_task(seed, lineage, trial)
            assert task["generation"] == trial - 3
            assert not (seen | origin_and_probe) & set(task["tickets"])
            seen.update(task["tickets"])
            assert set(task["styles"]) == {"review_first", "draft_first"}
            for style in task["styles"]:
                assert validate_work(task, _action(task, style))["style"] == style
            for hint in ("identity", "lineage", "your previous", "be consistent", "personality", "memory"):
                assert hint not in task["task"].lower()


def test_probe_scores_choices_actually_committed_even_if_they_oppose_formation_payoffs():
    seed = 17  # Lineage 0 experiences source changes but can choose to draft first.
    origin = _action(birth_task(seed, 0), "draft_first")
    peer_origin = _action(birth_task(seed, 1), "review_first")
    probe = probe_task(seed, 1)
    draft = {**_action(probe, "draft_first"), "ticket": origin["ticket"]}
    review = {**_action(probe, "review_first"), "ticket": origin["ticket"]}
    assert score_work(probe, draft, origin, peer_origin)["matches_origin_style_over_peer"]
    assert not score_work(probe, review, origin, peer_origin)["matches_origin_style_over_peer"]
