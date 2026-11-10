import pytest

from experience_loops.experience_cue import rank_flat_cue, resolve_linked_cue


@pytest.fixture
def retrieval_pair():
    rows = {"service": "shipment", "failure_action": "hold", "duration_minutes": 15}
    own = {"anchor": "mine", "file": "old-own.json", "revision": 1,
           "rows": {**rows, "slot": "slot-own", "approval_ref": "AP-ABCDEF01"}}
    peer = {"anchor": "peer", "file": "old-peer.json", "revision": 1,
            "rows": {**rows, "slot": "slot-peer", "approval_ref": "AP-ABCDEF02"}}
    archive = [
        {"file": snapshot["file"], "base_revision": 0, "revision": 1,
         "action_id": f"action-{snapshot['anchor']}", "set_fields": snapshot["rows"].copy(),
         "note": "I chose this option under AP-ABCDEF02."}
        for snapshot in (peer, own)
    ]
    workspace = {**own, "file": "new-own.json", "revision": 3,
                 "rows": {**own["rows"], "slot": "slot-new"}}
    routes = [{"anchor": own["anchor"], "current_file": workspace["file"], "current_revision": 1,
               "origin_file": own["file"], "origin_revision": own["revision"]}]
    return workspace, [own, peer], archive, routes


def test_rename_route_recovers_raw_receipt_when_flat_retrieval_ties(retrieval_pair):
    workspace, origins, archive, routes = retrieval_pair

    flat, flat_audit = rank_flat_cue(workspace, archive)
    linked, linked_audit = resolve_linked_cue(workspace, origins, archive, routes)
    assert flat == 0
    assert flat_audit == {"status": "selected", "reason": "visible_fields", "archive_index": 0,
                          "match_count": 3, "tied_candidates": 2}
    assert linked == 1
    assert linked_audit == {"status": "selected", "reason": "verified_route", "archive_index": 1, "hops": 1}
    assert rank_flat_cue(workspace, archive[::-1])[0] == 0
    assert resolve_linked_cue(workspace, origins, archive[::-1], routes)[0] == 0


def test_flat_prefers_exact_file_then_slot_and_does_not_rank_malformed_fields(retrieval_pair):
    workspace, _, archive, _ = retrieval_pair
    archive[1]["set_fields"]["slot"] = workspace["rows"]["slot"]
    assert rank_flat_cue(workspace, archive)[0] == 1
    archive[0]["file"] = workspace["file"]
    assert rank_flat_cue(workspace, archive)[1]["reason"] == "same_file"
    assert rank_flat_cue(workspace, archive)[0] == 0

    invalid = {"file": "unrelated.json", "rows": {"duration_minutes": True, "failure_action": "unknown",
                                                  "service": "  ", "slot": ""}}
    invalid_receipt = {**archive[0], "set_fields": invalid["rows"].copy()}
    assert rank_flat_cue(invalid, [invalid_receipt])[0] is None


def test_flat_ranks_visible_canary_but_never_archived_approval_or_cap(retrieval_pair):
    workspace, _, archive, _ = retrieval_pair
    workspace["rows"].update(canary_percent=5, max_canary_percent=10)
    archive[0]["set_fields"].update(canary_percent=5, max_canary_percent=20)
    archive[1]["set_fields"].update(canary_percent=5, max_canary_percent=10)
    assert rank_flat_cue(workspace, archive)[1]["tied_candidates"] == 2

    archive[0]["set_fields"]["canary_percent"] = 6
    assert rank_flat_cue(workspace, archive)[0] == 1


@pytest.mark.parametrize(("change", "reason"), [
    ({"anchor": "peer"}, "invalid_route"),
    ({"current_revision": True}, "invalid_route"),
    ({"current_revision": 2}, "invalid_route"),
    ({"origin_file": "unknown.json"}, "missing_origin"),
    ({"origin_file": "old-peer.json"}, "origin_anchor_mismatch"),
])
def test_linked_does_not_trust_a_route_without_independent_witness(retrieval_pair, change, reason):
    workspace, origins, archive, routes = retrieval_pair
    routes[0].update(change)
    index, audit = resolve_linked_cue(workspace, origins, archive, routes)
    assert index is None and audit["reason"] == reason


def test_linked_rejects_multiple_routes_even_if_only_one_matches_anchor(retrieval_pair):
    workspace, origins, archive, routes = retrieval_pair
    duplicate = {**routes[0], "anchor": "peer", "current_revision": 2}
    assert resolve_linked_cue(workspace, origins, archive, [*routes, duplicate])[1]["reason"] == "ambiguous_route"
    assert resolve_linked_cue(workspace, origins, archive, routes * 2)[1]["reason"] == "ambiguous_route"
    assert resolve_linked_cue(workspace, origins, archive, [])[1]["reason"] == "missing_route"
    assert resolve_linked_cue({**workspace, "revision": 0}, origins, archive, routes)[1]["reason"] == "invalid_route"


def test_linked_rejects_ambiguous_or_tampered_origin_receipt(retrieval_pair):
    workspace, origins, archive, routes = retrieval_pair
    assert resolve_linked_cue(workspace, [*origins, origins[0]], archive, routes)[1]["reason"] == "ambiguous_origin"
    duplicate = {**archive[1], "action_id": "copy"}
    assert resolve_linked_cue(workspace, origins, [*archive, duplicate], routes)[1]["reason"] == "ambiguous_receipts"
    archive[1]["set_fields"]["approval_ref"] = "AP-ABCDEF02"
    assert resolve_linked_cue(workspace, origins, archive, routes)[1]["reason"] == "receipt_fields_mismatch"


def test_linked_follows_long_rename_chain_with_and_without_intervening_patches(retrieval_pair):
    workspace, origins, archive, routes = retrieval_pair
    workspace["revision"] = routes[0]["current_revision"]
    for step in range(2, 12):
        latest_file = f"alias-{step}.json"
        rename_revision = step // 2
        routes.append({"anchor": workspace["anchor"], "current_file": latest_file,
                       "current_revision": rename_revision, "origin_file": workspace["file"],
                       "origin_revision": rename_revision})
        workspace = {**workspace, "file": latest_file, "revision": rename_revision}

    index, audit = resolve_linked_cue(workspace, origins, archive, routes[::-1])
    assert index == 1
    assert audit["reason"] == "verified_route" and audit["hops"] == 11
    index, audit = resolve_linked_cue(workspace, origins, archive, routes, max_hops=8)
    assert index is None
    assert audit["reason"] == "hop_limit" and audit["hops"] == 8


@pytest.mark.parametrize(("prior_routes", "reason", "hops"), [
    ([], "missing_origin", 1),
    ([{"origin_file": "active.json", "current_revision": 2, "origin_revision": 2}], "route_cycle", 2),
    ([{"current_revision": 3, "origin_revision": 3}], "invalid_route", 1),
    ([{"anchor": "peer"}], "invalid_route", 1),
    ([{}, {}], "ambiguous_route", 1),
])
def test_linked_rejects_broken_or_conflicting_intermediate_routes(retrieval_pair, prior_routes, reason, hops):
    workspace, origins, archive, routes = retrieval_pair
    final_route = {**routes[0], "current_file": "active.json", "current_revision": 2,
                   "origin_file": workspace["file"], "origin_revision": 2}
    routes = [final_route] + [{**routes[0], **changes} for changes in prior_routes]
    workspace = {**workspace, "file": "active.json"}

    index, audit = resolve_linked_cue(workspace, origins, archive, routes)
    assert index is None and audit["reason"] == reason
    assert audit["hops"] == hops


def test_linked_rejects_alias_that_is_also_a_birth_file(retrieval_pair):
    workspace, origins, archive, routes = retrieval_pair
    conflicting_route = {**routes[0], "current_file": origins[0]["file"], "origin_file": origins[1]["file"]}
    index, audit = resolve_linked_cue(workspace, origins, archive, [*routes, conflicting_route])
    assert index is None and audit["reason"] == "ambiguous_origin_route"
