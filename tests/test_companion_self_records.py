"""Boundaries for newly authored self-reports, immutable copies and typed recall."""

from copy import deepcopy

import pytest

from experience_loops.companion_activity_archive import build_activity_archive
from experience_loops.companion_initiative_memory import review_initiative_arguments
from experience_loops.companion_self_records import (
    SELF_RECORD_EVENT_BYTES, SELF_RECORD_TEXT_BYTES, append_self_record,
    archive_witnesses, build_self_archive, current_self_record,
    recall_self_archive, remember_self_arguments, self_records, validate_self_archive,
)
from experience_loops.lifespan import _encoded


def dialogue(identity="d", day=50, user="看看这盏灯。", assistant="我想写雨声。"):
    return {"id": identity, "day": day, "user": user, "assistant": assistant}


def activity(identity="a", day=40, request=None, kind="text", body="雨里的灯还亮着。"):
    return {"id": identity, "day": day, "user_request": request, "kind": kind, "body": body}


def record(identity="s", sequence=0, day=30, text="我现在想再写一会儿雨。", refs=None):
    return {"id": identity, "day": day, "sequence": sequence,
            "text": text, "refs": [] if refs is None else refs}


def decision(text="我想给月亮画一座房子。", refs=None, top=None):
    arguments = {"text": text}
    if refs is not None:
        arguments["refs"] = refs
    return {"kind": "tool", "tool": "remember_self", "arguments": arguments,
            "evidence_ids": [] if top is None else top}


def append(archive, event_id="s", day=30, sequence=0, arguments=None, visible=None):
    return append_self_record(archive, event_id=event_id, day=day, sequence=sequence,
                              arguments={"text": "我想再写一会儿。"} if arguments is None else arguments,
                              visible_archive=archive if visible is None else visible)


def test_a_new_report_needs_no_prior_self_quote_emotion_label_or_semantic_certification():
    # The validator stores expression, including creative or mistaken content;
    # it neither infers feeling labels nor certifies external factual accuracy.
    for text in ("我想给月亮画一座房子。", "先不继续。", "我现在相信月亮是纸做的。", "此刻没有什么想记录的。"):
        args = remember_self_arguments(decision(text), [])
        assert args == {"text": text, "refs": []}
        archived = append([], arguments=args, visible=[])
        assert archived == [{"kind": "self_record", "event": record(text=text)}]
    assert current_self_record([]) is None
    assert build_self_archive([], []) == []  # Not writing creates no fake event.


def test_authoritative_refs_are_optional_visible_event_ids_not_duplicated_requirements():
    archive = build_self_archive([dialogue()], [activity()])
    for top in ([], ["a", "d"], ["d", "a"]):
        result = remember_self_arguments(decision(refs=["a", "d"], top=top), archive)
        assert result == {"text": "我想给月亮画一座房子。", "refs": ["a", "d"]}
    assert remember_self_arguments(decision(), archive)["refs"] == []
    for refs, top in ((["a"], ["d"]), ([], ["a"]), (["hidden"], []),
                      (["witness-a"], []), (["a", "a"], []), (["a"], ["a", "a"])):
        with pytest.raises(ValueError):
            remember_self_arguments(decision(refs=refs, top=top), archive)
    for extra in ("evidence_ids", "emotion", "base_revision", "source_ids"):
        malformed = decision()
        malformed["arguments"][extra] = []
        with pytest.raises(ValueError, match="exactly text"):
            remember_self_arguments(malformed, archive)


def test_append_cannot_reference_an_archived_but_currently_invisible_event():
    archive = build_self_archive([dialogue()], [activity()])
    with pytest.raises(ValueError, match="currently visible"):
        append(archive, arguments={"text": "继续。", "refs": ["d"]}, visible=archive[1:])
    with pytest.raises(ValueError, match="currently visible"):
        remember_self_arguments(decision(refs=["d"]), archive[1:])
    assert append(archive, arguments={"text": "继续。", "refs": ["a"]}, visible=archive[1:])[-1]["event"]["refs"] == ["a"]


def test_visible_ids_cannot_authorize_changed_text_cross_kind_aliases_or_unknown_events():
    archive = build_self_archive([dialogue()], [activity()])
    changed = deepcopy(archive[:1])
    changed[0]["event"]["assistant"] = "这不是原来的话。"
    wrong_kind = [{"kind": "activity", "event": activity("d")}]
    unknown = [{"kind": "dialogue", "event": dialogue("missing")}]
    for visible in (changed, wrong_kind, unknown):
        with pytest.raises(ValueError, match="exactly match"):
            append(archive, visible=visible)
    assert archive == build_self_archive([dialogue()], [activity()])


def test_revisions_append_new_identity_and_keep_all_previous_text_and_latest_pointer():
    original = build_self_archive([dialogue()], [activity()])
    first = append(original, arguments={"text": "我想继续写。", "refs": ["a"]})
    second = append(first, event_id="s2", sequence=1, arguments={"text": "我改主意了，先停一会儿。", "refs": ["s"]})
    assert original == build_self_archive([dialogue()], [activity()])
    assert second[:-1] == first
    assert current_self_record(first)["text"] == "我想继续写。"
    assert current_self_record(second) == second[-1]["event"]
    assert second[-1]["event"]["refs"] == ["s"]
    for event_id in ("s", "a", "d"):
        with pytest.raises(ValueError, match="unique across"):
            append(first, event_id=event_id, sequence=1)
    changed = deepcopy(first[-1])
    changed["event"]["text"] = "改写原记录。"
    with pytest.raises(ValueError, match="unique"):
        validate_self_archive(first + [changed])


def test_append_requires_complete_consecutive_prefix_but_read_helpers_accept_slices():
    archive = build_self_archive([], [], [record(), record("s2", sequence=1)])
    for sequence in (0, 1, 3, True, -1, "2"):
        with pytest.raises(ValueError):
            append(archive, event_id="s3", sequence=sequence)
    assert append(archive, event_id="s3", sequence=2)[-1]["event"]["sequence"] == 2
    for incomplete in (archive[1:], list(reversed(archive))):
        assert validate_self_archive(incomplete) == incomplete
        assert current_self_record(incomplete) == incomplete[-1]["event"]
        with pytest.raises(ValueError, match="complete ordered"):
            append(incomplete, event_id="s3", sequence=2)
    with pytest.raises(ValueError, match="immediately follow"):
        append([], sequence=1)


def test_utf8_text_and_complete_json_bounds_are_separate_without_silent_truncation():
    exact_text = "雨" * (SELF_RECORD_TEXT_BYTES // 3)
    assert len(exact_text.encode("utf-8")) == SELF_RECORD_TEXT_BYTES
    assert self_records([record(text=exact_text)])[0]["text"] == exact_text
    with pytest.raises(ValueError, match="text exceeds"):
        self_records([record(text=exact_text + "a")])
    minimal = record(text="x")
    remaining = SELF_RECORD_EVENT_BYTES - len(_encoded(minimal).encode("utf-8"))
    boundary = record(identity="s" + "i" * remaining, text="x")
    assert len(_encoded(boundary).encode("utf-8")) == SELF_RECORD_EVENT_BYTES
    assert self_records([boundary]) == [boundary]
    oversized = {**boundary, "id": boundary["id"] + "i"}
    with pytest.raises(ValueError, match="complete self-report"):
        self_records([oversized])
    # JSON escaping counts toward the complete-event bound even though the
    # unescaped UTF-8 text itself still satisfies its 384-byte limit.
    with pytest.raises(ValueError, match="complete self-report"):
        self_records([record(text="\n" * 300 + "x")])


def test_read_helpers_preserve_interleaving_and_literal_or_ranking_not_day_or_sequence():
    archive = [
        {"kind": "self_record", "event": record("s9", sequence=9, day=999, text="雨 灯")},
        {"kind": "dialogue", "event": dialogue("d", day=5, user="", assistant="雨 灯")},
        {"kind": "activity", "event": activity("a", day=2, body="灯")},
        {"kind": "self_record", "event": record("s3", sequence=3, day=1, text="灯", refs=["unseen-reference"])},
    ]
    assert validate_self_archive(archive) == archive
    assert [item["event"]["id"] for item in recall_self_archive(archive, "雨 雨 灯")] == ["d", "s9"]
    assert [item["event"]["id"] for item in recall_self_archive(archive, "灯")] == ["s3", "a"]
    assert [event["id"] for event in archive_witnesses(archive)] == ["s9", "d", "a", "s3"]
    assert current_self_record(archive)["id"] == "s3"
    assert recall_self_archive(archive, "unseen-reference self_record None 999", 2) == []
    case = build_self_archive([], [], [record("Case-ID", text="Straße")])
    assert recall_self_archive(case, "STRASSE", 1) == case
    assert recall_self_archive(case, "case-id", 1) == case
    assert recall_self_archive(archive, "rain", 2) == []


def test_build_retains_old_event_types_complete_missing_results_and_none_semantics():
    dialogs = [dialogue(), dialogue("d-lost", assistant=None)]
    activities = [activity(), activity("ended", kind="end", body=None),
                  activity("lost", request="请写杯子。", kind="missing", body=None)]
    old = build_activity_archive(dialogs, activities)
    assert build_self_archive(dialogs, activities) == old
    archive = build_self_archive(dialogs, activities, [record()])
    assert archive[:-1] == old
    assert archive[2]["event"]["user_request"] is None
    assert recall_self_archive(archive, "lost", 2) == [archive[4], archive[1]]
    assert recall_self_archive(archive, "None missing activity", 2) == []


def test_self_report_projects_assistant_only_and_cannot_support_a_user_quotation():
    archive = build_self_archive([], [activity("lost", kind="missing", body=None)], [record()])
    projected = archive_witnesses(archive)
    assert projected[0] == {"id": "lost", "day": 40, "user": "", "assistant": None}
    assert projected[1] == {"id": "s", "day": 30, "user": "", "assistant": "我现在想再写一会儿雨。"}
    for role, quote, succeeds in (("assistant", "我现在想再写一会儿雨。", True),
                                  ("user", "我现在想再写一会儿雨。", False), ("user", "", False)):
        cite = {"kind": "tool", "tool": "review_notes", "arguments": {
            "base_revision": 0, "operation": "replace", "notes": [{
                "key": "expression", "owner": role, "text": "实际出现的文字。",
                "refs": [{"event_id": "s", "role": role, "quote": quote}]}]}}
        if succeeds:
            assert review_initiative_arguments(cite, {"revision": 0, "notes": []}, projected)
        else:
            with pytest.raises(ValueError):
                review_initiative_arguments(cite, {"revision": 0, "notes": []}, projected)
    assert set(archive[-1]["event"]) == {"id", "day", "sequence", "text", "refs"}


@pytest.mark.parametrize("field,value", [
    ("id", ""), ("id", False), ("day", True), ("day", -1), ("day", 1.0),
    ("sequence", False), ("sequence", -1), ("sequence", "0"),
    ("text", None), ("text", " \n"), ("text", False),
    ("refs", None), ("refs", ()), ("refs", [""]), ("refs", [True]),
    ("refs", ["a", "a"]), ("refs", ["a", "b", "c"]),
])
def test_invalid_record_fields_are_rejected_without_coercion(field, value):
    malformed = {**record(), field: value}
    with pytest.raises(ValueError):
        self_records([malformed])
    with pytest.raises(ValueError):
        validate_self_archive([{"kind": "self_record", "event": malformed}])


def test_complete_record_shapes_kinds_and_cross_kind_identity_must_match():
    valid = build_self_archive([dialogue()], [activity()], [record()])
    malformed = [None, tuple(valid), [{**valid[0], "extra": True}],
                 [{"kind": "unknown", "event": record()}],
                 [{"kind": "dialogue", "event": record()}],
                 [{"kind": "activity", "event": record()}],
                 [{"kind": "self_record", "event": activity()}],
                 [{"kind": "self_record", "event": {**record(), "extra": True}}]]
    for archive in malformed:
        for operation in (validate_self_archive, current_self_record, archive_witnesses,
                          lambda value: recall_self_archive(value, "雨")):
            with pytest.raises(ValueError):
                operation(archive)
    for kind, event in (("dialogue", dialogue("s")), ("activity", activity("s")),
                        ("self_record", record("s", sequence=1))):
        with pytest.raises(ValueError, match="unique across"):
            validate_self_archive(valid + [{"kind": kind, "event": event}])
    with pytest.raises(ValueError, match="sequences must be unique"):
        validate_self_archive(valid + [{"kind": "self_record", "event": record("s2")}])
    with pytest.raises(ValueError):
        self_records([record(), record()])
    for missing in record():
        with pytest.raises(ValueError, match="exactly"):
            self_records([{key: value for key, value in record().items() if key != missing}])


def test_query_limits_and_decision_tool_are_strict():
    archive = build_self_archive([], [], [record()])
    for query, limit in (("", 1), (" \n", 1), (None, 1), ("雨", True),
                         ("雨", 0), ("雨", 3), ("雨", "2")):
        with pytest.raises(ValueError):
            recall_self_archive(archive, query, limit)
    for malformed in (None, [], {}, {**decision(), "kind": "final"},
                      {**decision(), "tool": "review_notes"}, {**decision(), "arguments": None}):
        with pytest.raises(ValueError):
            remember_self_arguments(malformed, archive)
    assert recall_self_archive([], "雨") == archive_witnesses([]) == self_records([]) == []


def test_every_return_is_deeply_detached_from_caller_inputs():
    dialogs, activities, reports = [dialogue()], [activity()], [record(refs=["a"])]
    original_parts = deepcopy((dialogs, activities, reports))
    archive = build_self_archive(dialogs, activities, reports)
    original = deepcopy(archive)
    operation = decision(refs=["a"])
    args = remember_self_arguments(operation, archive)
    extended = append(archive, event_id="s2", sequence=1, arguments=args)
    copied = validate_self_archive(archive)
    current = current_self_record(archive)
    recalled = recall_self_archive(archive, "s", 1)
    projected = archive_witnesses(archive)
    direct = self_records(reports)
    args["refs"].append("modified")
    extended[-1]["event"]["refs"].append("modified")
    copied[-1]["event"]["refs"].append("modified")
    current["refs"].append("modified")
    recalled[0]["event"]["refs"].append("modified")
    projected[-1]["user"] = "fake user"
    direct[0]["refs"].append("modified")
    assert archive == original
    assert operation == decision(refs=["a"])
    assert (dialogs, activities, reports) == original_parts
