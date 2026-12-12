import sqlite3

import pytest

from experience_loops.memory import MemoryStore


@pytest.fixture
def store(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    try:
        yield memory
    finally:
        memory.close()


def test_scope_is_applied_before_limit_and_only_matching_rows_count(store):
    for key in ("first", "second", "third"):
        store.put_evidence(key, key, "O'Neil", "theme", "self")
    store.put_evidence("foreign", "External", "O'Neil", "theme", "visitor")
    store.put_evidence("draft", "Draft", "O'Neil", "theme", "self", accepted=False)
    store.put_evidence("other", "Other", "Alice", "theme", "self")
    store.put_evidence("unrelated", "Other", "O'Neil", "date", "self")
    filters = dict(kind="evidence", subject="O'Neil", dimension="theme", self_only=True)
    assert store.read_window(**filters, limit=2) == {
        "revision": store.revision, "records": [store.get("second"), store.get("third")],
        "omitted_records": 1,
    }
    assert store.read_window(**filters, limit=0) == {
        "revision": store.revision, "records": [], "omitted_records": 3,
    }
    assert store.read_window(**filters, record_id="other")["records"] == []
    assert store.read_window(**filters, record_id="first", limit=0)["omitted_records"] == 1
    assert store.read_window(subject="O'Neil' OR 1=1 --")["records"] == []


def test_history_and_derived_kinds_remain_distinct_after_correction(store):
    store.put_evidence("old", "Blue.", "writer", "ink", "self")
    store.derive("theme", "Blue theme", "writer", "ink", [["old"]])
    store.correct_self("old", "new", "Red.")
    store.derive("plan", "Write in red", "writer", "ink", [["new"]], kind="intention")
    assert store.read_window(active_only=False) == {**store.snapshot(), "omitted_records": 0}
    assert store.read_window(kind="evidence")["records"] == [store.get("new")]
    assert store.read_window(kind="derived")["records"] == [
        store.get("revision-of-old"), store.get("plan"),
    ]
    assert store.read_window(kind="intention")["records"] == [store.get("plan")]
    assert store.read_window(kind="derived", active_only=False, limit=1)["omitted_records"] == 2
    assert store.read_window(record_id="old")["records"] == []
    assert store.read_window(record_id="old", active_only=False)["records"] == [store.get("old")]


def test_metadata_window_never_reads_bodies_or_decodes_full_records(store, monkeypatch):
    for key in ("a", "b", "c"):
        store.put_evidence(key, "Long note " * 100, "writer", "ink", "self")

    def reject_body_reads(action, table, column, database, trigger):
        if action == sqlite3.SQLITE_READ and table == "memory_records":
            if column in {"text", "payload_json", "support_sets"}:
                return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    store._connection.set_authorizer(reject_body_reads)
    monkeypatch.setattr(store, "_record", lambda row: pytest.fail("decoded full record"))
    assert store.read_window(kind="evidence", self_only=True, metadata_only=True, limit=2) == {
        "revision": 3, "omitted_records": 1,
        "records": [{"id": "b", "dimension": "ink"}, {"id": "c", "dimension": "ink"}],
    }


def test_count_is_skipped_when_size_is_known_and_recent_is_one_query(store):
    store.put_evidence("a", "A", "writer", "ink", "self")
    store.put_evidence("b", "B", "writer", "ink", "self")
    statements = []
    store._connection.set_trace_callback(statements.append)
    store.recent_evidence(1, self_only=True)
    assert len(statements) == 1
    for options in ({}, {"limit": 3}, {"record_id": "a", "limit": 1}):
        assert store.read_window(**options)["omitted_records"] == 0
    assert not any("COUNT(" in query.upper() for query in statements)


def test_concurrent_insert_does_not_change_window_or_count_at_observed_revision(
    store, tmp_path, monkeypatch,
):
    store._connection.execute("PRAGMA journal_mode=WAL")
    store.put_evidence("first", "One", "writer", "ink", "self")
    second = store.put_evidence("second", "Two", "writer", "ink", "self")
    writer = MemoryStore(tmp_path / "memory.sqlite")
    read_revision = store._revision

    def insert_after_revision():
        revision = read_revision()
        writer.put_evidence("third", "Three", "writer", "ink", "self")
        return revision

    try:
        monkeypatch.setattr(store, "_revision", insert_after_revision)
        assert store.read_window(limit=1) == {
            "revision": 2, "records": [second], "omitted_records": 1,
        }
        assert writer.revision == 3
    finally:
        writer.close()


@pytest.mark.parametrize("key,value", [
    ("limit", -1), ("limit", True), ("limit", 2**63), ("active_only", 1),
    ("self_only", None), ("metadata_only", "yes"), ("kind", []),
    ("subject", ""), ("dimension", 3), ("record_id", " "),
])
def test_invalid_window_filters_fail_closed(store, key, value):
    with pytest.raises(ValueError, match=key):
        store.read_window(**{key: value})
