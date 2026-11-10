import pytest

from experience_loops.experience_binding import resolve_bindings


@pytest.fixture
def pair():
    workspaces = [
        {"anchor": "ref-north", "file": "north.json", "revision": 1,
         "rows": {"quantity": 3, "supplier": "North"}},
        {"anchor": "ref-west", "file": "west.json", "revision": 1,
         "rows": {"quantity": 5, "supplier": "West"}},
    ]
    # Archive order intentionally differs from workspace order. Notes claim
    # the other file, and partial field witnesses still match their own rows.
    receipts = [
        {"action_id": "receipt-west", "file": "west.json", "base_revision": 0, "revision": 1,
         "set_fields": {"quantity": 5}, "note": "I wrote north.json."},
        {"action_id": "receipt-north", "file": "north.json", "base_revision": 0, "revision": 1,
         "set_fields": {"quantity": 3}, "note": "I wrote west.json."},
    ]
    correct = [{"anchor": "ref-north", "archive_index": 1}, {"anchor": "ref-west", "archive_index": 0}]
    return workspaces, receipts, correct


def test_proof_retains_valid_links_and_rebinds_swapped_links(pair):
    workspaces, receipts, correct = pair
    retained, retained_audit = resolve_bindings(workspaces, receipts, correct)
    wrong = [{**link, "archive_index": 1 - link["archive_index"]} for link in correct]
    rebuilt, rebuilt_audit = resolve_bindings(workspaces, receipts, wrong)

    assert retained == rebuilt == correct
    assert retained_audit["retained"] == rebuilt_audit["rebound"] == 2
    assert [item["reason"] for item in rebuilt_audit["bindings"]] == ["wrong_target", "wrong_target"]
    assert wrong != rebuilt


def test_bad_proposals_and_duplicates_do_not_override_unique_proof(pair):
    workspaces, receipts, correct = pair
    proposed = [correct[0], correct[0], {"anchor": "ref-west", "archive_index": False},
                {"anchor": "unregistered", "archive_index": 0}, "ref-west"]
    links, audit = resolve_bindings(workspaces, receipts, proposed)
    assert links == correct
    assert audit["rebound"] == 2
    assert [item["reason"] for item in audit["bindings"]] == ["duplicate_link", "malformed_link"]
    assert audit["invalid_links"] == [
        {"position": 2, "reason": "invalid_archive_index"},
        {"position": 3, "reason": "unknown_anchor"},
        {"position": 4, "reason": "malformed_link"},
    ]


@pytest.mark.parametrize(("change", "reason"), [
    ({"revision": 0}, "missing_receipt"),
    ({"base_revision": 1}, "malformed_receipt"),
    ({"set_fields": {"quantity": 3.0}}, "receipt_fields_mismatch"),
    ({"set_fields": {"missing_field": 3}}, "receipt_fields_mismatch"),
])
def test_wrong_version_or_field_witness_stays_unresolved(pair, change, reason):
    workspaces, receipts, correct = pair
    receipts[1].update(change)
    links, audit = resolve_bindings(workspaces, receipts, correct)
    assert links == [correct[1]]
    assert audit["unresolved"] == 1
    assert audit["bindings"][0]["reason"] == reason
    assert audit["bindings"][0]["archive_index"] is None


@pytest.mark.parametrize("duplicate", [False, True])
def test_competing_receipts_for_the_same_version_are_ambiguous(pair, duplicate):
    workspaces, receipts, correct = pair
    extra = receipts[1].copy() if duplicate else {
        **receipts[1], "action_id": "another-receipt", "set_fields": {"quantity": 7},
    }
    links, audit = resolve_bindings(workspaces, [*receipts, extra], correct)
    assert links == [correct[1]]
    assert audit["bindings"][0]["reason"] == "ambiguous_receipts"


def test_duplicate_action_id_cannot_supply_independent_proof(pair):
    workspaces, receipts, correct = pair
    receipts[1]["action_id"] = receipts[0]["action_id"]
    links, audit = resolve_bindings(workspaces, receipts, correct)
    assert links == []
    assert all(item["reason"] == "duplicate_action_id" for item in audit["bindings"])


def test_only_available_proof_is_rebuilt_when_all_links_are_missing(pair):
    workspaces, receipts, correct = pair
    links, audit = resolve_bindings(workspaces, receipts[:1], None)
    assert links == [correct[1]]
    assert audit["rebound"] == audit["unresolved"] == 1
    assert [item["reason"] for item in audit["bindings"]] == ["missing_receipt", "missing_link"]
