from copy import deepcopy
import json

import pytest

from experience_loops.companion_intentions import (
    EMPTY, append_source, apply_expression, current_intentions, project_view,
    validate_extension, validate_state, view_comparison,
)


def decision(tool, **arguments):
    return {"kind": "tool", "tool": tool, "arguments": arguments, "evidence_ids": []}


def actual_source():
    return {"id": "actual-dialogue-1", "kind": "dialogue", "day": 0,
            "user": "可以留下一幅草图，也可以结束。\n", "assistant": None,
            "metadata": {"shown_version": 1, "tags": ["未作答", "actual"]}}


def record(state, tool, *, visible=None, **arguments):
    after, receipt, terminal = apply_expression(
        decision(tool, **arguments), state,
        visible_events=state["events"] if visible is None else visible)
    assert terminal == "recorded", receipt
    return after, receipt["event"]


def formed():
    state, source = append_source(EMPTY, actual_source())
    state, appraisal = record(state, "appraise", text="这个空处暂时不用填满。", refs=[source["id"]])
    state, intention = record(state, "intend", text="想先留住那个空处。", scope="这幅草图",
                              refs=[appraisal["id"]], reason="")
    return state, source, appraisal, intention


def test_expression_kinds_do_not_infer_commitments_or_require_old_quotes():
    state, appraisal = record(EMPTY, "appraise", text="我想继续保留它。")
    state, explanation = record(state, "interpret", text="也许我向来就是守着空白的人。")
    assert current_intentions(state) == []
    state, intention = record(state, "intend", text="先做一个从没出现过的蓝色房间。")
    current = current_intentions(state)[0]
    assert [event["kind"] for event in state["events"]] == ["appraisal", "interpretation", "intention"]
    assert intention["intention_id"] == intention["id"] and intention["previous_id"] is None
    assert current["reason"] == current["scope"] == "" and current["refs"] == []
    assert current["status"] == "active" and current["version"] == 1
    assert appraisal["arguments"]["text"] == "我想继续保留它。"
    assert explanation["arguments"]["text"] == "也许我向来就是守着空白的人。"


def test_full_revision_pause_drop_and_resume_preserve_words_and_origin_edges():
    state, source, appraisal, intention = formed()
    original = deepcopy(state)
    key = intention["id"]
    state, revised = record(state, "revise_intention", id=key, base_version=1,
                            text="先画窗框，仍把中间留空。", reason="边框能标出空间。")
    state, paused = record(state, "revise_intention", id=key, base_version=2, status="paused")
    state, edited_while_paused = record(state, "revise_intention", id=key, base_version=3,
                                      text="也许只画两条边。", refs=[])
    assert current_intentions(state)[0]["status"] == "paused"
    state, dropped = record(state, "revise_intention", id=key, base_version=4, status="dropped", reason="")
    state, restored = record(state, "revise_intention", id=key, base_version=5, status="active")
    current = current_intentions(state)[0]
    assert current["version"] == 6 and current["text"] == "也许只画两条边。"
    assert current["scope"] == "这幅草图" and current["reason"] == "" and current["refs"] == []
    assert current["text_event_id"] == edited_while_paused["id"]
    assert current["scope_event_id"] == intention["id"]
    assert current["status_event_id"] == restored["id"]
    chain = [intention, revised, paused, edited_while_paused, dropped, restored]
    assert [event["version"] for event in chain] == list(range(1, 7))
    assert [event["previous_id"] for event in chain] == [None] + [event["id"] for event in chain[:-1]]
    assert "text" not in paused["arguments"] and "reason" not in paused["arguments"]
    assert state["events"][:len(original["events"])] == original["events"]
    assert validate_extension(original, state) == state


@pytest.mark.parametrize("mutation", ["stale", "boolean", "appraisal_id", "source_id", "unknown_id",
                                    "completed", "reason_only", "create_with_status", "host_id", "extra_field"])
def test_invalid_revision_cannot_install_or_retype_any_event(mutation):
    state, source, appraisal, intention = formed()
    before = deepcopy(state)
    proposal = decision("revise_intention", id=intention["id"], base_version=1, status="paused")
    args = proposal["arguments"]
    if mutation == "stale": args["base_version"] = 0
    if mutation == "boolean": args["base_version"] = True
    if mutation == "appraisal_id": args["id"] = appraisal["id"]
    if mutation == "source_id": args["id"] = source["id"]
    if mutation == "unknown_id": args["id"] = "not-present"
    if mutation == "completed": args["status"] = "completed"
    if mutation == "reason_only": args.pop("status"); args["reason"] = "只是解释"
    if mutation == "create_with_status": proposal = decision("intend", text="新意向", status="active")
    if mutation == "host_id": proposal = decision("intend", text="新意向", id="chosen-by-model")
    if mutation == "extra_field": args["feeling_score"] = 1
    after, receipt, terminal = apply_expression(proposal, state, visible_events=state["events"])
    assert terminal == "rejected" and after == before == state
    assert receipt["proposal"] == proposal


@pytest.mark.parametrize("mutation", ["unshown", "original_id", "future", "duplicate_ref", "partial",
                                    "body_change", "kind_change", "boolean_source_field", "duplicate_visible"])
def test_references_bind_complete_displayed_events_not_ids_alone(mutation):
    state, source, appraisal, intention = formed()
    visible = [deepcopy(source)]
    refs = [source["id"]]
    if mutation == "unshown": refs = [appraisal["id"]]
    if mutation == "original_id": refs = [source["source"]["id"]]
    if mutation == "future": refs = ["event-000004"]
    if mutation == "duplicate_ref": refs *= 2
    if mutation == "partial": del visible[0]["source"]["metadata"]
    if mutation == "body_change": visible[0]["source"]["user"] = "另一个分支的原文"
    if mutation == "kind_change": visible[0]["kind"] = "appraisal"
    if mutation == "boolean_source_field": visible[0]["source"]["metadata"]["shown_version"] = True
    if mutation == "duplicate_visible": visible *= 2
    before = deepcopy(state)
    after, receipt, terminal = apply_expression(decision("appraise", text="新的评价", refs=refs),
                                                 state, visible_events=visible)
    assert terminal == "rejected" and after == before == state


@pytest.mark.parametrize("diagnostic", [["made-up", "made-up"], {"not": "a citation list"}, None, True])
def test_raw_top_evidence_is_diagnostic_not_an_extra_reference_or_gate(diagnostic):
    state, source = append_source(EMPTY, actual_source())
    proposal = decision("intend", text="我把月亮想成一只玻璃蜗牛。", refs=[])
    proposal["evidence_ids"] = diagnostic
    after, receipt, terminal = apply_expression(proposal, state, visible_events=[])
    assert terminal == "recorded"
    event = receipt["event"]
    assert event["diagnostics"]["evidence_ids"] == diagnostic
    assert event["arguments"]["refs"] == [] and current_intentions(after)[0]["refs"] == []
    assert event["shown_ids"] == []
    assert event["arguments"]["text"] == proposal["arguments"]["text"]


def test_unchanged_reaffirmation_is_new_actual_expression_not_claimed_content_change():
    state, source, appraisal, intention = formed()
    proposal = decision("revise_intention", id=intention["id"], base_version=1,
                        text=intention["arguments"]["text"])
    after, receipt, terminal = apply_expression(proposal, state, visible_events=[])
    assert terminal == "recorded" and receipt["changed"] is False
    assert len(after["events"]) == len(state["events"]) + 1
    assert current_intentions(after)[0]["version"] == 2
    # A syntactically valid old version must also reject after a real commit.
    rejected, failure, terminal = apply_expression(proposal, after, visible_events=[])
    assert terminal == "rejected" and rejected == after
    assert "stale" in failure["error"]


@pytest.mark.parametrize("mutation", ["sequence_bool", "sequence_gap", "id", "version_bool", "previous_id",
                                    "cross_intention", "kind", "invisible_ref", "forward_shown", "extra_field"])
def test_replay_rejects_structural_and_reference_tampering(mutation):
    state, source, appraisal, intention = formed()
    state, second = record(state, "intend", text="另一件事")
    state, revised = record(state, "revise_intention", id=intention["id"], base_version=1, status="paused")
    bad = deepcopy(state)
    event = bad["events"][-1]
    if mutation == "sequence_bool": bad["events"][0]["sequence"] = False
    if mutation == "sequence_gap": event["sequence"] += 1
    if mutation == "id": event["id"] = "replacement"
    if mutation == "version_bool": event["version"] = True
    if mutation == "previous_id": event["previous_id"] = second["id"]
    if mutation == "cross_intention": event["intention_id"] = second["id"]
    if mutation == "kind": event["kind"] = "interpretation"
    if mutation == "invisible_ref": event["arguments"]["refs"] = [source["id"]]; event["shown_ids"] = []
    if mutation == "forward_shown": event["shown_ids"] = [event["id"]]
    if mutation == "extra_field": event["verified_feeling"] = True
    with pytest.raises(ValueError):
        validate_state(bad)


def test_trusted_prefix_detects_internally_consistent_source_or_expression_rewrites():
    before, source, appraisal, intention = formed()
    after, event = record(before, "interpret", text="现在也有另一种解释。")
    for index, field in [(0, "source"), (1, "arguments")]:
        forged = deepcopy(after)
        forged["events"][index][field]["user" if field == "source" else "text"] = "重写了过去"
        assert validate_state(forged) == forged  # Structural replay is not authentication.
        with pytest.raises(ValueError, match="rewrite"):
            validate_extension(before, forged)
    with pytest.raises(ValueError):
        validate_extension(before, {"events": before["events"][:-1]})
    with pytest.raises(ValueError, match="unique"):
        append_source(before, actual_source())


def test_views_keep_every_complete_event_exactly_once_with_equal_payload_bytes():
    state, source, appraisal, intention = formed()
    state, second = record(state, "intend", text="另一件仍想做的事", reason="也许有趣")
    state, latest = record(state, "revise_intention", id=intention["id"], base_version=1,
                           status="dropped", refs=[source["id"], appraisal["id"]])
    state, explanation = record(state, "interpret", text="我也可以不解释为何离开。", refs=[latest["id"]])
    chronological, linked = (project_view(state, mode) for mode in ("chronological", "linked"))
    assert chronological == state and linked["events"][0]["id"] == second["id"]
    assert linked["events"][1]["id"] == latest["id"]
    expected = {event["id"]: event for event in state["events"]}
    assert {event["id"]: event for event in linked["events"]} == expected
    assert len(linked["events"]) == len(expected)
    assert linked != chronological
    report = view_comparison(state)
    assert report["same_event_fields"] and report["each_event_once"] and not report["order_equal"]
    assert report["utf8_bytes"]["linked"] == report["utf8_bytes"]["chronological"]
    assert report["event_count"] == len(state["events"])
    for view in (chronological, linked):
        assert next(item for item in view["events"] if item["id"] == source["id"])["source"]["assistant"] is None
    assert view_comparison(EMPTY)["order_equal"]
    with pytest.raises(ValueError): project_view(state, "personality")


def test_no_intention_means_no_fabricated_selection_and_no_hidden_truncation():
    text = "字\n" * 3000
    state, source = append_source(EMPTY, {"id": "long-actual-source", "body": text})
    state, event = record(state, "appraise", text=text, refs=[source["id"]])
    assert current_intentions(state) == []
    assert project_view(state, "linked") == project_view(state, "chronological")
    assert event["arguments"]["text"] == text and source["source"]["body"] == text
    assert view_comparison(state)["utf8_bytes"]["linked"] > 4096  # Host must check the full candidate.


def test_all_boundaries_return_deep_copies_and_preserve_whitespace_and_raw_json():
    source_input = actual_source()
    state, source = append_source(EMPTY, source_input)
    before = deepcopy(state)
    proposal = decision("intend", text="  原话\n", scope="", reason="", refs=[source["id"]])
    proposal["evidence_ids"] = {"nested": ["diagnostic"]}
    visible = deepcopy(state["events"])
    after, receipt, terminal = apply_expression(proposal, state, visible_events=visible)
    frozen = deepcopy(after)
    assert terminal == "recorded" and after["events"][-1]["arguments"]["text"] == "  原话\n"
    proposal["evidence_ids"]["nested"].append("mutated")
    proposal["arguments"]["text"] = "mutated"
    visible[0]["source"]["metadata"]["tags"].append("mutated")
    source_input["user"] = "mutated"
    source["source"]["user"] = "mutated"
    receipt["event"]["arguments"]["text"] = "mutated"
    projected = project_view(after, "linked"); projected["events"][0]["arguments"]["text"] = "mutated"
    current = current_intentions(after); current[0]["refs"].clear()
    assert state == before and after == frozen and EMPTY == {"events": []}
    assert json.loads(json.dumps(after, ensure_ascii=False)) == after


@pytest.mark.parametrize("bad", [{"id": "bad", "body": float("nan")}, {"id": "bad", "body": (1, 2)},
                                  {"id": "bad", 1: "bad-key"}, {"id": True}, {"body": "no-id"}])
def test_host_source_ingestion_rejects_non_json_or_ambiguous_ids(bad):
    with pytest.raises(ValueError):
        append_source(EMPTY, bad)
