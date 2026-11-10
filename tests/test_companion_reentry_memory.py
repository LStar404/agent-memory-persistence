"""Durable local records: source identity, atomic outcomes and hard byte bounds."""

from copy import deepcopy

import pytest

from experience_loops.companion_reentry_memory import ReentryStore
from experience_loops.lifespan import _encoded


def record(event_id="self-a", sequence=0, text="当下自己的评价。"):
    return {"id": event_id, "day": 44, "sequence": sequence, "text": text, "refs": []}


def test_seed_and_local_ids_are_branch_bound_immutable_and_independent(tmp_path):
    store = ReentryStore(tmp_path / "events.sqlite")
    notes = {"revision": 2, "notes": []}
    first = [{"kind": "activity", "event": {"id": "same", "day": 1, "user_request": None, "kind": "end", "body": None}}]
    second = deepcopy(first)
    second[0]["event"].update(kind="text", body="另一个分支实际写过。")
    store.seed("first", first, notes, {"branch": "first"})
    store.seed("second", second, notes, {"branch": "second"})
    store.seed("first", first, notes, {"branch": "first"})
    assert store.archive("first") == first and store.archive("second") == second
    for archive, state, provenance in ((second, notes, {"branch": "first"}),
            (first, {"revision": 3, "notes": []}, {"branch": "first"}), (first, notes, {"branch": "changed"})):
        with pytest.raises(ValueError, match="cannot change"):
            store.seed("first", archive, state, provenance)
    returned = store.archive("second")
    returned[0]["event"]["body"] = "caller mutation"
    returned_notes = store.notes("first")
    returned_notes["revision"] = 50
    assert store.archive("second") == second and store.notes("first") == notes
    with pytest.raises(ValueError, match="Unknown branch"):
        store.archive("absent")


def test_request_free_terminal_outcomes_are_immutable_without_invented_user_turns(tmp_path):
    store = ReentryStore(tmp_path / "events.sqlite")
    for scope in ("one", "two"):
        store.seed(scope, [], {"revision": 0, "notes": []}, {})
    current = store.receive("one", 0, 50, "same-action")
    assert store.receive("one", 0, 50, "same-action") == current
    assert current["user_request"] is None
    assert store.receive("two", 0, 50, "same-action") == current
    for sequence, day, action in ((1, 50, "same-action"), (0, 51, "same-action"), (0, 50, "other")):
        with pytest.raises(ValueError):
            store.receive("one", sequence, day, action)
    first = store.finish("one", "same-action", "end", None)
    second = store.finish("two", "same-action", "text", "实际本地文字。")
    assert first["id"] == second["id"] and first != second
    assert store.finish("one", "same-action", "end", None) == first
    with pytest.raises(ValueError, match="immutable"):
        store.finish("one", "same-action", "text", "不能改写结束。")
    with pytest.raises(ValueError, match="rerun"):
        store.receive("one", 0, 50, "same-action")
    store.receive("one", 1, 52, "missing")
    with pytest.raises(ValueError):
        store.finish("one", "missing", "missing", "不是缺答")
    missing = store.finish("one", "missing", "missing", None)
    assert missing["user_request"] is None and missing["body"] is None
    assert [item["event"]["kind"] for item in store.archive("one")] == ["end", "missing"]
    assert all(set(item["event"]) == {"id", "day", "user_request", "kind", "body"} for item in store.archive("one"))


def test_self_writes_preserve_versions_enforce_sequence_and_rollback_conflicts(tmp_path):
    store = ReentryStore(tmp_path / "events.sqlite")
    store.seed("branch", [], {"revision": 2, "notes": []}, {})
    first = record()
    assert store.append_self("branch", "write0", first) == first
    assert store.append_self("branch", "write0", first) == first
    snapshot = store.archive("branch")
    for action, event in (("write0", record(text="同动作改写")),
            ("write1", record("self-b", 2)), ("write1", record("self-b", 0)), ("write1", record("self-a", 1))):
        with pytest.raises(ValueError):
            store.append_self("branch", action, event)
        assert store.archive("branch") == snapshot
    second = record("self-b", 1, "我此刻改变了看法。")
    store.append_self("branch", "write1", second)
    assert [item["event"] for item in store.archive("branch")] == [first, second]
    assert store.notes("branch") == {"revision": 2, "notes": []}
    reopened = ReentryStore(tmp_path / "events.sqlite")
    assert reopened.archive("branch") == store.archive("branch")


def test_import_and_append_preserve_exact_384_text_and_512_event_bytes(tmp_path):
    store = ReentryStore(tmp_path / "events.sqlite")
    event = record("x", text="界" * 128)
    assert len(event["text"].encode("utf-8")) == 384
    event["id"] += "x" * (512 - len(_encoded(event).encode("utf-8")))
    assert len(_encoded(event).encode("utf-8")) == 512
    archive = [{"kind": "self_record", "event": event}]
    store.seed("imported", archive, {"revision": 0, "notes": []}, {})
    store.seed("appended", [], {"revision": 0, "notes": []}, {})
    store.append_self("appended", "write", event)
    assert store.archive("imported") == store.archive("appended") == archive
    for bad in ({**event, "id": event["id"] + "x"}, {**event, "text": event["text"] + "a"}):
        with pytest.raises(ValueError, match="byte bound"):
            store.seed("rejected", [{"kind": "self_record", "event": bad}], {"revision": 0, "notes": []}, {})
        with pytest.raises(ValueError, match="byte bound"):
            store.append_self("appended", "bad", {**bad, "sequence": 1})
        assert store.archive("appended") == archive
