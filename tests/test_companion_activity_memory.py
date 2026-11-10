"""Typed initiative records distinguish requests, choices and missing results."""

from copy import deepcopy
import hashlib
import json
import sqlite3

import pytest

from experience_loops.companion_activity_memory import ActivityStore, activity_records, activity_witnesses
from experience_loops.companion_initiative_memory import review_initiative_arguments


def record(identity="activity-one", request=None, kind="text", body="我想把这幅小画继续一点。", day=40):
    return {"id": identity, "day": day, "user_request": request, "kind": kind, "body": body}


def cite(identity, role, quote):
    return {"kind": "tool", "tool": "review_notes", "arguments": {"base_revision": 0, "operation": "replace", "notes": [{
        "key": "observed", "text": "记录实际出现的话。", "owner": role,
        "refs": [{"event_id": identity, "role": role, "quote": quote}]}]}}


def test_request_free_and_requested_opportunities_remain_distinct_and_ordered(tmp_path):
    store = ActivityStore(tmp_path / "activity.sqlite")
    silent = store.receive("scope", 0, 40, None, "tick-0")
    requested = store.receive("scope", 1, 40, "  请继续这幅画。\n", "request-1")
    pending = store.receive("scope", 2, 40, None, "tick-2")
    assert silent == {"id": "activity-" + hashlib.sha256(b"tick-0").hexdigest()[:12], "day": 40, "user_request": None}
    assert requested["user_request"] == "  请继续这幅画。\n"
    assert pending["user_request"] is None and store.records("scope") == []
    second = store.finish("request-1", "missing", None)
    first = store.finish("tick-0", "text", "我自己想先画那只杯子。")
    assert store.records("scope") == [first, second]
    assert first["user_request"] is None and second["kind"] == "missing" and second["body"] is None
    assert store.records("another-scope") == []
    with sqlite3.connect(store.path) as db:
        tables = {row[0] for row in db.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        assert tables == {"activity_requests", "activity_outcomes"}
        assert db.execute("SELECT COUNT(*) FROM activity_requests").fetchone()[0] == 3
        assert db.execute("SELECT COUNT(*) FROM activity_outcomes").fetchone()[0] == 2


def test_receive_replay_is_durable_but_location_day_and_request_conflicts_are_rejected(tmp_path):
    path = tmp_path / "activity.sqlite"
    store = ActivityStore(path)
    original = store.receive("scope", 0, 1, None, "action")
    assert store.receive("scope", 0, 1, None, "action") == original
    completed = store.finish("action", "end", "此刻不继续了。")
    reloaded = ActivityStore(path)
    assert reloaded.receive("scope", 0, 1, None, "action") == original
    conflicts = [("other", 0, 1, None), ("scope", 1, 1, None),
                 ("scope", 0, 2, None), ("scope", 0, 1, "这并非原先收到的请求。")]
    for args in conflicts:
        with pytest.raises(ValueError, match="request or location"):
            reloaded.receive(*args, "action")
    with pytest.raises(ValueError, match="sequence already"):
        reloaded.receive("scope", 0, 1, None, "different-action")
    assert reloaded.records("scope") == [completed]
    assert reloaded.records("other") == []
    assert reloaded.receive("other", 0, 1, None, "separate-action")["id"] != original["id"]


def test_terminal_text_end_and_missing_are_distinct_immutable_and_return_fresh_copies(tmp_path):
    store = ActivityStore(tmp_path / "activity.sqlite")
    for sequence, action in enumerate(("text", "end", "reason", "missing")):
        store.receive("scope", sequence, 2, None, action)
    expected = [store.finish("text", "text", "  原样保留这句话。\n"), store.finish("end", "end", None),
                store.finish("reason", "end", "今天先不展开。"), store.finish("missing", "missing", None)]
    assert store.records("scope") == expected
    for action, original in zip(("text", "end", "reason", "missing"), expected):
        assert store.finish(action, original["kind"], original["body"]) == original
    with pytest.raises(ValueError, match="kind or body"):
        store.finish("end", "missing", None)
    with pytest.raises(ValueError, match="kind or body"):
        store.finish("missing", "text", "不能事后补造的回复。")
    with pytest.raises(ValueError, match="kind or body"):
        store.finish("text", "text", "改写过去的活动。")
    returned = store.finish("text", "text", expected[0]["body"])
    returned["body"] = "caller mutation"
    records = store.records("scope")
    records[1]["kind"] = "missing"
    assert ActivityStore(store.path).records("scope") == expected


def test_invalid_receive_or_finish_cannot_install_a_request_or_terminal_outcome(tmp_path):
    store = ActivityStore(tmp_path / "activity.sqlite")
    for request in ("", " \n", False, 3, []):
        with pytest.raises(ValueError):
            store.receive("scope", 0, 1, request, "invalid-request")
    for sequence, day in ((True, 1), (0, True), (-1, 1), (0, -1)):
        with pytest.raises(ValueError):
            store.receive("scope", sequence, day, None, "invalid-number")
    with pytest.raises(ValueError, match="Unknown received"):
        store.finish("unknown", "end", None)
    store.receive("scope", 0, 1, None, "valid-request")
    for kind, body in (("text", None), ("text", " "), ("end", ""), ("end", False),
                       ("missing", "not a missing result"), ("other", None), ([], None)):
        with pytest.raises(ValueError):
            store.finish("valid-request", kind, body)
        assert store.records("scope") == []
    store.finish("valid-request", "missing", None)
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT COUNT(*) FROM activity_requests").fetchone()[0] == 1
        assert db.execute("SELECT kind,body FROM activity_outcomes").fetchone() == ("missing", None)


def test_activity_records_are_exact_typed_copies_not_rewritten_conversation_events():
    values = [record(), record("activity-two", kind="end", body=None),
              record("activity-three", request="帮我看看。", kind="missing", body=None)]
    before = deepcopy(values)
    copied = activity_records(values)
    assert copied == values and all(set(item) == {"id", "day", "user_request", "kind", "body"} for item in copied)
    copied[0]["body"] = "changed copy"
    assert values == before
    invalid = [None, tuple(values), [values[0], deepcopy(values[0])],
               [{**values[0], "user": "伪造对话字段"}], [{**values[0], "day": True}],
               [{**values[0], "user_request": ""}], [{**values[0], "id": " "}],
               [{**values[0], "kind": "missing"}], [{key: value for key, value in values[0].items() if key != "body"}]]
    for value in invalid:
        with pytest.raises(ValueError):
            activity_records(value)
    assert activity_records([]) == []


def test_temporary_role_projection_cannot_turn_a_request_free_activity_into_user_testimony():
    values = [record(), record("requested", request="请给画添一笔。", kind="missing", body=None),
              record("ended", kind="end", body="我暂时没有想继续的方向。"), record("quiet", kind="end", body=None)]
    before = deepcopy(values)
    projected = activity_witnesses(values)
    assert projected == [
        {"id": values[0]["id"], "day": 40, "user": "", "assistant": values[0]["body"]},
        {"id": "requested", "day": 40, "user": "请给画添一笔。", "assistant": None},
        {"id": "ended", "day": 40, "user": "", "assistant": "我暂时没有想继续的方向。"},
        {"id": "quiet", "day": 40, "user": "", "assistant": None},
    ]
    empty = {"revision": 0, "notes": []}
    assert review_initiative_arguments(cite(values[0]["id"], "assistant", values[0]["body"]), empty, projected)
    assert review_initiative_arguments(cite("requested", "user", "请给画添一笔。"), empty, projected)
    assert review_initiative_arguments(cite("ended", "assistant", "我暂时没有想继续的方向。"), empty, projected)
    for decision in (cite(values[0]["id"], "user", values[0]["body"]), cite(values[0]["id"], "user", ""),
                     cite("requested", "assistant", "并不存在的回复。"), cite("quiet", "assistant", "并不存在的结束理由。")):
        with pytest.raises(ValueError):
            review_initiative_arguments(decision, empty, projected)
    projected[0]["user"] = "caller-only mutation"
    assert values == before


def test_persisted_requests_and_outcomes_keep_none_separate_from_a_reason(tmp_path):
    store = ActivityStore(tmp_path / "activity.sqlite")
    store.receive("branch/opinion", 0, 40, None, "host-opportunity")
    store.finish("host-opportunity", "end", "先停在这里。")
    store.receive("branch/evidence", 0, 40, "你想继续哪一笔？", "user-request")
    store.finish("user-request", "text", "我想添进一阵风。")
    with sqlite3.connect(store.path) as db:
        request = json.loads(db.execute("SELECT request FROM activity_requests WHERE action_id='host-opportunity'").fetchone()[0])
        outcome = json.loads(db.execute("SELECT payload FROM activity_outcomes WHERE action_id='host-opportunity'").fetchone()[0])
    assert request["user_request"] is None and set(request) == {"id", "day", "user_request"}
    assert outcome["user_request"] is None and outcome["kind"] == "end" and outcome["body"] == "先停在这里。"
    assert len(store.records("branch/opinion")) == len(store.records("branch/evidence")) == 1
