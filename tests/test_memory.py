import json
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from experience_loops.memory import MemoryStore, RecordConflict, RevisionConflict


@pytest.fixture
def store(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    yield memory
    memory.close()


def evidence(store, id, *, subject="alice", dimension="trust", accepted=True):
    return store.put_evidence(id, f"Observed {id}", subject, dimension, "test-observation", accepted)


def belief(store, id, supports, *, subject="alice", dimension="trust", **kwargs):
    return store.derive(id, f"Hypothesis {id}", subject, dimension, supports, **kwargs)


def statuses(store):
    return {record["id"]: record["status"] for record in store.records()}


def test_multihop_retraction_is_one_revision_and_retains_history(store):
    evidence(store, "event")
    belief(store, "interpretation", [["event"]])
    belief(store, "relation", [["interpretation"]], kind="state")
    belief(store, "plan", [["relation"]], kind="intention")
    evidence(store, "correction")
    before = store.revision

    assert store.retract("event", "correction", expected_revision=before) == [
        "event", "interpretation", "relation", "plan"
    ]
    assert store.revision == before + 1
    assert statuses(store) == {
        "event": "retracted", "interpretation": "stale", "relation": "stale",
        "plan": "stale", "correction": "active",
        # The retraction also writes the current view, so the state layer is
        # never left with only a hole where the withdrawn conclusion was.
        "revision-of-event": "active",
    }
    assert store.get("event")["text"] == "Observed event"
    assert store.get("interpretation")["support_sets"] == [["event"]]
    assert store.get("plan")["updated_revision"] == before + 1
    json.dumps(store.records())


def test_independent_path_preserves_shared_conclusions(store):
    evidence(store, "suspect")
    evidence(store, "independent")
    belief(store, "suspect_path", [["suspect"]])
    belief(store, "shared", [["suspect_path"], ["independent"]])
    belief(store, "future_action", [["shared"]])
    evidence(store, "correction")

    assert store.retract("suspect", "correction") == ["suspect", "suspect_path"]
    assert statuses(store) == {
        "suspect": "retracted", "independent": "active", "suspect_path": "stale",
        "shared": "active", "future_action": "active", "correction": "active",
        "revision-of-suspect": "active",
    }


def test_and_support_requires_every_member_but_or_can_save_it(store):
    evidence(store, "a")
    evidence(store, "b")
    evidence(store, "c")
    belief(store, "and_only", [["a", "b"]])
    belief(store, "either", [["a", "b"], ["c"]])
    evidence(store, "correction_a")
    assert store.retract("a", "correction_a") == ["a", "and_only"]
    assert store.get("either")["status"] == "active"

    evidence(store, "correction_c")
    assert store.retract("c", "correction_c") == ["c", "either"]
    assert store.get("b")["status"] == "active"


def test_replays_do_not_mutate_or_resurrect(store):
    original = evidence(store, "event")
    derived = belief(store, "belief", [["event"]])
    before = store.revision
    assert evidence(store, "event") == original
    assert belief(store, "belief", [["event"]]) == derived
    assert store.revision == before

    evidence(store, "correction")
    store.retract("event", "correction")
    after = store.revision
    assert store.retract("event", "correction") == []
    assert evidence(store, "event")["status"] == "retracted"
    assert belief(store, "belief", [["event"]])["status"] == "stale"
    assert store.revision == after


def test_support_order_and_duplicate_members_are_semantically_idempotent(store):
    evidence(store, "a")
    evidence(store, "b")
    first = belief(store, "d", [["b", "a", "a"], ["a"]])
    before = store.revision
    assert belief(store, "d", [["a"], ["a", "b"], ["a"]]) == first
    assert store.revision == before
    assert first["support_sets"] == [["a"], ["a", "b"]]


@pytest.mark.parametrize("field,value", [
    ("text", "different"), ("subject", "bob"), ("dimension", "safety"),
    ("source", "different-source"), ("accepted", False),
])
def test_evidence_payload_is_immutable(store, field, value):
    evidence(store, "original")
    before = store.revision
    arguments = dict(id="original", text="Observed original", subject="alice",
                     dimension="trust", source="test-observation", accepted=True)
    arguments[field] = value
    with pytest.raises(RecordConflict):
        store.put_evidence(**arguments)
    assert store.revision == before
    assert store.get("original")["status"] == "active"


def test_derived_payload_and_kind_cannot_be_changed(store):
    evidence(store, "a")
    evidence(store, "b")
    belief(store, "d", [["a"]])
    before = store.revision
    with pytest.raises(RecordConflict):
        belief(store, "d", [["b"]])
    with pytest.raises(RecordConflict):
        belief(store, "d", [["a"]], kind="state")
    assert store.revision == before


def test_unaccepted_evidence_does_not_support_or_authorize(store):
    evidence(store, "unaccepted", accepted=False)
    evidence(store, "active")
    assert belief(store, "derived", [["unaccepted"]])["status"] == "stale"
    assert belief(store, "alternative", [["unaccepted"], ["active"]])["status"] == "active"
    before = store.revision
    with pytest.raises(ValueError, match="active evidence"):
        store.retract("active", "unaccepted")
    assert store.revision == before


@pytest.mark.parametrize("subject,dimension", [("bob", "trust"), ("alice", "food")])
def test_correction_cannot_cross_subject_or_dimension(store, subject, dimension):
    evidence(store, "target")
    evidence(store, "wrong", subject=subject, dimension=dimension)
    before = store.revision
    with pytest.raises(ValueError, match="subject and dimension"):
        store.retract("target", "wrong")
    assert store.revision == before
    assert store.get("target")["status"] == "active"


def test_unrelated_people_and_dimensions_survive_correction(store):
    evidence(store, "alice_trust")
    evidence(store, "bob_trust", subject="bob")
    evidence(store, "alice_food", dimension="food")
    belief(store, "alice_state", [["alice_trust"]])
    belief(store, "bob_state", [["bob_trust"]], subject="bob")
    belief(store, "food_state", [["alice_food"]], dimension="food")
    evidence(store, "correction")
    assert store.retract("alice_trust", "correction") == ["alice_trust", "alice_state"]
    assert store.get("bob_state")["status"] == "active"
    assert store.get("food_state")["status"] == "active"


def test_only_evidence_can_authorize_and_self_retraction_is_rejected(store):
    evidence(store, "event")
    belief(store, "derived_correction", [["event"]])
    before = store.revision
    with pytest.raises(ValueError, match="active evidence"):
        store.retract("event", "derived_correction")
    with pytest.raises(ValueError, match="own retraction"):
        store.retract("event", "event")
    with pytest.raises(ValueError, match="masquerade"):
        belief(store, "spoofed", [["event"]], kind="evidence")
    assert store.revision == before


def test_retracted_evidence_cannot_authorize_a_new_retraction(store):
    evidence(store, "target")
    evidence(store, "old_correction")
    evidence(store, "new_correction")
    store.retract("old_correction", "new_correction")
    with pytest.raises(ValueError, match="active evidence"):
        store.retract("target", "old_correction")
    assert store.get("target")["status"] == "active"


@pytest.mark.parametrize("supports", [[], [[]], [["missing"]], [["self"]], "event", [[""]]])
def test_invalid_support_is_atomic(store, supports):
    evidence(store, "event")
    before = store.revision
    with pytest.raises(ValueError):
        belief(store, "self", supports)
    assert store.get("self") is None
    assert store.revision == before


def test_stale_expected_version_rejects_derivation_and_retraction(store):
    evidence(store, "event")
    old_revision = store.revision
    evidence(store, "correction")
    with pytest.raises(RevisionConflict):
        belief(store, "d", [["event"]], expected_revision=old_revision)
    with pytest.raises(RevisionConflict):
        store.retract("event", "correction", expected_revision=old_revision)
    assert store.get("d") is None
    assert store.revision == old_revision + 1
    assert store.get("event")["status"] == "active"


def test_two_connections_cannot_both_win_expected_revision(tmp_path):
    path = tmp_path / "shared.sqlite"
    initial = MemoryStore(path)
    evidence(initial, "e")
    expected = initial.revision
    initial.close()
    barrier = Barrier(2)

    def compete(id):
        connection = MemoryStore(path)
        try:
            barrier.wait(timeout=5)
            try:
                belief(connection, id, [["e"]], expected_revision=expected)
                return "committed"
            except RevisionConflict:
                return "conflict"
        finally:
            connection.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(compete, ["left", "right"]))
    assert sorted(results) == ["committed", "conflict"]
    reopened = MemoryStore(path)
    try:
        assert reopened.revision == expected + 1
        assert len(reopened.records()) == 2
        assert len({"left", "right"} & {r["id"] for r in reopened.records()}) == 1
    finally:
        reopened.close()


def test_reopen_preserves_status_payload_and_idempotence(tmp_path):
    path = tmp_path / "persistent.sqlite"
    original = MemoryStore(path)
    evidence(original, "event")
    belief(original, "d", [["event"]])
    evidence(original, "correction")
    original.retract("event", "correction")
    expected_records = original.records()
    expected_revision = original.revision
    original.close()

    reopened = MemoryStore(path)
    try:
        assert reopened.records() == expected_records
        assert reopened.revision == expected_revision
        assert reopened.retract("event", "correction") == []
        assert reopened.revision == expected_revision
    finally:
        reopened.close()


def test_snapshot_pairs_revision_with_detached_records(store):
    evidence(store, "event")
    belief(store, "derived", [["event"]])
    snapshot = store.snapshot()
    assert snapshot["revision"] == 2
    assert [(r["id"], r["status"]) for r in snapshot["records"]] == [
        ("event", "active"), ("derived", "active")
    ]
    evidence(store, "correction")
    store.retract("event", "correction")
    assert snapshot["revision"] == 2
    assert snapshot["records"][0]["status"] == "active"
    assert store.snapshot()["revision"] == 4
    assert store.snapshot()["records"][1]["status"] == "stale"


def test_retraction_writes_a_replacement_belief_once(store):
    evidence(store, "finding")
    belief(store, "concern", [["finding"]])
    evidence(store, "correction")
    before = store.revision

    store.retract("finding", "correction")

    replacement = store.get("revision-of-finding")
    assert replacement["kind"] == "revision"
    assert replacement["status"] == "active"
    assert replacement["support_sets"] == [["correction"]]
    assert replacement["created_revision"] == before + 1, "shares the retraction's revision"
    # Replaying the same retraction neither duplicates nor re-bumps the revision.
    assert store.retract("finding", "correction") == []
    assert store.revision == before + 1
    assert [record["id"] for record in store.records()].count("revision-of-finding") == 1
