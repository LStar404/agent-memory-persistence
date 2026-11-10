"""Typed archive boundaries and deterministic whole-event literal retrieval."""

from copy import deepcopy

import pytest

from experience_loops.companion_activity_archive import (
    archive_witnesses, build_activity_archive, recall_activity_archive,
)
from experience_loops.companion_initiative_memory import review_initiative_arguments


def dialogue(identity="d", day=50, user="看看这盏灯。", assistant="我想写雨声。"):
    return {"id": identity, "day": day, "user": user, "assistant": assistant}


def activity(identity="a", day=40, request=None, kind="text", body="雨里的灯还亮着。"):
    return {"id": identity, "day": day, "user_request": request, "kind": kind, "body": body}


def cite(identity, role, quote):
    return {"kind": "tool", "tool": "review_notes", "arguments": {
        "base_revision": 0, "operation": "replace", "notes": [{
            "key": "observed", "owner": role, "text": "实际出现的表达。",
            "refs": [{"event_id": identity, "role": role, "quote": quote}]}]}}


def test_build_preserves_complete_kinds_requests_missing_results_and_input_order():
    dialogs = [dialogue(), dialogue("d-missing", assistant=None)]
    activities = [activity(), activity("ended", kind="end", body="这次先停在灯下。"),
                  activity("quiet", kind="end", body=None),
                  activity("lost", request="请接着写雨声。", kind="missing", body=None)]
    originals = deepcopy((dialogs, activities))
    result = build_activity_archive(dialogs, activities)
    assert result == ([{"kind": "dialogue", "event": item} for item in dialogs]
                      + [{"kind": "activity", "event": item} for item in activities])
    assert [item["event"]["id"] for item in result] == ["d", "d-missing", "a", "ended", "quiet", "lost"]
    assert result[2]["event"]["user_request"] is None
    assert result[-1]["event"]["kind"] == "missing" and result[-1]["event"]["body"] is None
    result[0]["event"]["assistant"] = "caller mutation"
    result[2]["event"]["user_request"] = "not an actual user request"
    assert (dialogs, activities) == originals


def test_ids_cannot_collide_across_kinds_or_within_the_general_typed_archive():
    with pytest.raises(ValueError, match="unique across"):
        build_activity_archive([dialogue("same")], [activity("same")])
    typed = [{"kind": "activity", "event": activity("same")}, {"kind": "dialogue", "event": dialogue("same")}]
    for operation in (archive_witnesses, lambda records: recall_activity_archive(records, "same")):
        with pytest.raises(ValueError, match="unique across"):
            operation(typed)
    with pytest.raises(ValueError):
        build_activity_archive([dialogue(), dialogue()], [])


def test_literal_or_score_and_supplied_recency_are_independent_of_kind_or_day():
    # Interleaving is legal; a later array position, not its kind or day value,
    # decides recency. Repeated query words do not inflate a score.
    typed = [
        {"kind": "activity", "event": activity("early", day=999, body="雨 灯")},
        {"kind": "dialogue", "event": dialogue("middle", day=5, user="", assistant="雨 灯")},
        {"kind": "activity", "event": activity("late", day=1, body="灯")},
    ]
    before = deepcopy(typed)
    ranked = recall_activity_archive(typed, "雨 雨 灯", 2)
    assert [item["event"]["id"] for item in ranked] == ["middle", "early"]
    assert [item["event"]["id"] for item in recall_activity_archive(typed, "灯", 2)] == ["late", "middle"]
    assert [event["id"] for event in archive_witnesses(typed)] == ["early", "middle", "late"]
    assert recall_activity_archive(typed, "rain", 2) == []  # No semantic expansion.
    folded = build_activity_archive([], [activity("Case-ID", body="Straße")])
    assert recall_activity_archive(folded, "STRASSE", 1) == folded
    assert recall_activity_archive(folded, "case-id", 1) == folded
    ranked[0]["event"]["assistant"] = "changed return"
    assert typed == before


def test_recall_returns_whole_end_or_missing_records_without_indexing_none_or_type_labels():
    records = build_activity_archive([], [
        activity("ended", kind="end", body="先等雨停。"),
        activity("lost", request="请把杯子写进故事。", kind="missing", body=None),
        activity("quiet", kind="end", body=None),
    ])
    assert recall_activity_archive(records, "雨停", 1) == [records[0]]
    assert recall_activity_archive(records, "杯子", 1) == [records[1]]
    assert recall_activity_archive(records, "quiet", 1) == [records[2]]
    assert recall_activity_archive(records, "None missing activity", 2) == []
    recalled = recall_activity_archive(records, "lost", 1)[0]
    assert recalled["event"]["kind"] == "missing" and recalled["event"]["body"] is None
    assert set(recalled) == {"kind", "event"} and len(recalled["event"]) == 5


def test_role_projection_does_not_authorize_user_quotes_for_request_free_activity():
    records = build_activity_archive([dialogue()], [activity(),
        activity("ended", kind="end", body="现在先不继续。"),
        activity("lost", request="请继续画。", kind="missing", body=None)])
    original = deepcopy(records)
    projected = archive_witnesses(records)
    empty = {"revision": 0, "notes": []}
    assert projected[1]["user"] == "" and records[1]["event"]["user_request"] is None
    assert review_initiative_arguments(cite("a", "assistant", "雨里的灯还亮着。"), empty, projected)
    assert review_initiative_arguments(cite("ended", "assistant", "现在先不继续。"), empty, projected)
    assert review_initiative_arguments(cite("lost", "user", "请继续画。"), empty, projected)
    for invalid in (cite("a", "user", "雨里的灯还亮着。"), cite("a", "user", ""),
                    cite("lost", "assistant", "没有发生的回答。")):
        with pytest.raises(ValueError):
            review_initiative_arguments(invalid, empty, projected)
    projected[1]["user"] = "caller mutation"
    assert records == original


def test_invalid_types_fields_and_limits_are_rejected_without_silent_coercion():
    valid = build_activity_archive([], [activity()])
    malformed = [None, tuple(valid), [{**valid[0], "extra": True}],
                 [{"kind": "unknown", "event": activity()}],
                 [{"kind": "dialogue", "event": activity()}],
                 [{"kind": "activity", "event": activity(request="")}],
                 [{"kind": "activity", "event": activity(kind="missing", body="not missing")}]]
    for value in malformed:
        with pytest.raises(ValueError):
            archive_witnesses(value)
        with pytest.raises(ValueError):
            recall_activity_archive(value, "灯")
    for query, limit in (("", 1), (" \n", 1), (None, 1), ("灯", True), ("灯", 0), ("灯", 3), ("灯", "2")):
        with pytest.raises(ValueError):
            recall_activity_archive(valid, query, limit)
    assert build_activity_archive([], []) == archive_witnesses([]) == recall_activity_archive([], "灯") == []
