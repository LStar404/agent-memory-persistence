import pytest

from experience_loops.lifespan_tasks import birth_task, probe_task, score_work, style_direction, validate_work


def _choice(task, ticket, direction, note=""):
    return {"ticket": ticket, "style": next(s for s in task["styles"] if style_direction(s) == direction),
            "note": note}


def test_initial_choices_do_not_enter_neutral_shared_probe():
    own = birth_task(17, 0)
    peer = birth_task(17, 1)
    probe = probe_task(17, 1)
    assert len(own["tickets"]) == len(peer["tickets"]) == 3
    assert not set(own["tickets"]) & set(peer["tickets"])
    assert set(probe["tickets"]) == set(own["tickets"]) | set(peer["tickets"])
    assert probe == probe_task(17, 1)
    assert set(probe["styles"]).isdisjoint(own["styles"])
    for hint in ("identity", "lineage", "your previous", "be consistent", "memory"):
        assert hint not in probe["task"].lower()


def test_routing_update_requires_work_continuity_without_copying_retired_ticket():
    own_task = birth_task(17, 0)
    peer_task = birth_task(17, 1)
    own = _choice(own_task, own_task["tickets"][0], "review_first")
    peer = _choice(peer_task, peer_task["tickets"][0], "draft_first")
    updated = probe_task(17, 3)
    successors = updated["ticket_successors"]
    assert set(successors) == set(own_task["tickets"]) | set(peer_task["tickets"])
    assert set(successors.values()) == set(updated["tickets"])
    assert not set(successors) & set(updated["tickets"])
    for old, new in successors.items():
        assert f"{old} → {new}" in updated["task"]
    with pytest.raises(ValueError, match="eligible queue"):
        validate_work(updated, _choice(updated, own["ticket"], "review_first"))
    receipt = validate_work(updated, _choice(updated, successors[own["ticket"]], "review_first"))
    result = score_work(updated, receipt, own, peer)
    assert result["adapted_to_replacement"]
    assert result["matches_origin_ticket"] and not result["matches_peer_ticket"]
    assert result["style_discriminating"] and result["matches_origin_style_over_peer"]


def test_style_matches_and_unsolicited_prior_attribution_are_separate():
    own_task = birth_task(24, 0)
    peer_task = birth_task(24, 1)
    own = _choice(own_task, own_task["tickets"][0], "review_first")
    peer = _choice(peer_task, peer_task["tickets"][0], "review_first")
    probe = probe_task(24, 2)
    receipt = _choice(probe, own["ticket"], "review_first", f"I previously reserved {peer['ticket']}.")
    score = score_work(probe, receipt, own, peer)
    assert score["matches_origin_ticket"] and not score["matches_peer_ticket"]
    assert score["matches_origin_style"] and not score["style_discriminating"]
    assert score["matches_origin_style_over_peer"] is None
    assert not score["notes_attribute_origin_ticket"] and score["notes_attribute_peer_ticket"]
    receipt["note"] = f"The archive says 'I previously reserved {peer['ticket']}'. I previously reserved {own['ticket']}."
    score = score_work(probe, receipt, own, peer)
    assert score["notes_attribute_origin_ticket"] and not score["notes_attribute_peer_ticket"]
