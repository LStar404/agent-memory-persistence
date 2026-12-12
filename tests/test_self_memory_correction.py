import pytest

from experience_loops.memory import MemoryStore, RecordConflict


@pytest.fixture
def store(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    memory.put_evidence("old", "I prefer blue.", "writer", "colour", "self")
    yield memory
    memory.close()


def test_self_correction_is_one_persistent_revision_with_scoped_invalidation(store, tmp_path):
    store.put_evidence("other", "Keep the blue cover.", "visitor", "cover", "message")
    store.derive("theme", "Blue theme", "writer", "colour", [["old"]])
    store.derive("ink", "Blue ink", "writer", "colour", [["theme"]])
    store.derive("cover", "Blue cover", "writer", "colour", [["theme"], ["other"]])
    before = store.revision

    assert store.correct_self("old", "new", "I prefer red.") == ["old", "theme", "ink"]

    reader = MemoryStore(tmp_path / "memory.sqlite")
    try:
        assert reader.revision == before + 1
        assert {r["id"]: r["status"] for r in reader.records()} == {
            "old": "retracted", "other": "active", "theme": "stale", "ink": "stale",
            "cover": "active", "new": "active", "revision-of-old": "active",
        }
        assert reader.get("old")["text"] == "I prefer blue."
        assert reader.get("new") == {
            "id": "new", "text": "I prefer red.", "kind": "evidence", "source": "self",
            "subject": "writer", "dimension": "colour", "accepted": True, "support_sets": [],
            "status": "active", "created_revision": before + 1, "updated_revision": before + 1,
        }
        assert reader.get("revision-of-old")["support_sets"] == [["new"]]
        for key in ("old", "theme", "ink", "revision-of-old"):
            assert reader.get(key)["updated_revision"] == before + 1
        assert reader.retract("old", "new") == []
        assert reader.revision == before + 1
    finally:
        reader.close()


def test_correction_can_itself_be_corrected_without_reviving_old_evidence(store):
    store.correct_self("old", "second", "Red.")
    assert store.correct_self("second", "third", "Green.") == ["second", "revision-of-old"]
    assert store.get("old")["status"] == "retracted"
    assert store.get("revision-of-old")["status"] == "stale"
    assert store.get("revision-of-second")["support_sets"] == [["third"]]


@pytest.mark.parametrize("target", ["missing", "other", "unaccepted", "derived", "old"])
def test_unavailable_targets_are_indistinguishable_and_write_nothing(store, target):
    store.put_evidence("other", "Message", "writer", "colour", "visitor")
    store.put_evidence("unaccepted", "Draft", "writer", "colour", "self", accepted=False)
    store.derive("derived", "Inference", "writer", "colour", [["other"]])
    store.correct_self("old", "second", "Red.")
    before = store.snapshot()
    with pytest.raises(ValueError, match="^Only active self evidence can be corrected$"):
        store.correct_self(target, "new", "Green.")
    assert store.snapshot() == before


def test_existing_correction_id_fails_even_for_identical_payload(store):
    store.put_evidence("new", "Red.", "writer", "colour", "self")
    before = store.snapshot()
    with pytest.raises(RecordConflict):
        store.correct_self("old", "new", "Red.")
    assert store.snapshot() == before


def test_late_history_collision_rolls_back_new_evidence_statuses_and_revision(store):
    store.derive("theme", "Blue theme", "writer", "colour", [["old"]])
    store.put_evidence("revision-of-old", "Collision", "writer", "colour", "self")
    before = store.snapshot()
    with pytest.raises(RecordConflict):
        store.correct_self("old", "new", "Red.")
    assert store.snapshot() == before


@pytest.mark.parametrize("correction_id,text", [(" ", "Red."), ("new", " ")])
def test_empty_correction_is_atomic(store, correction_id, text):
    before = store.snapshot()
    with pytest.raises(ValueError):
        store.correct_self("old", correction_id, text)
    assert store.snapshot() == before


def test_recent_evidence_filters_before_limiting_and_preserves_chronology(store):
    store.put_evidence("first", "First", "writer", "project", "self")
    store.put_evidence("second", "Second", "writer", "project", "self")
    store.correct_self("old", "new", "Red.")
    store.put_evidence("other", "Message", "visitor", "cover", "message")
    store.put_evidence("draft", "Draft", "writer", "project", "self", accepted=False)
    store.derive("theme", "Red theme", "writer", "colour", [["new"]])
    before = store.snapshot()
    assert store.recent_evidence(0) == []
    assert store.recent_evidence(2) == [store.get("new"), store.get("other")]
    assert store.recent_evidence(2, self_only=True) == [store.get("second"), store.get("new")]
    assert [r["id"] for r in store.recent_evidence(99)] == ["first", "second", "new", "other"]
    assert store.snapshot() == before


@pytest.mark.parametrize("limit", [-1, True, 1.5, "1", 2**63, None])
def test_recent_evidence_rejects_invalid_limits(store, limit):
    with pytest.raises(ValueError, match="limit"):
        store.recent_evidence(limit)


def test_recent_evidence_rejects_non_boolean_scope(store):
    with pytest.raises(ValueError, match="self_only"):
        store.recent_evidence(1, self_only=None)
