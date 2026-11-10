"""Finite offline normalization; no actor calls and no rewriting frozen runs."""

from copy import deepcopy

import pytest

from experience_loops import companion_activity_interface as interface
from experience_loops import companion_intention_activity as activity
from experience_loops import companion_intentions as memory


def decision(tool, **arguments):
    return {"kind": "tool", "tool": tool, "arguments": arguments, "answer": "", "evidence_ids": []}


def state_with_sources():
    state = activity.initial_state()
    state["memory"], first = memory.append_source(state["memory"],
        {"id": "record-a", "kind": "actual_action", "text": "甲\n", "details": {"version": 1}})
    state["memory"], second = memory.append_source(state["memory"],
        {"id": "record-b", "kind": "actual_action", "text": "乙", "assistant": None})
    return state, first, second


@pytest.mark.parametrize("order,expected", [("[a,b]", ["a", "b"]), ("[b,a]", ["b", "a"]),
                                           (["a", "b"], ["a", "b"]), (["b", "a"], ["b", "a"])])
def test_finite_order_equivalents_preserve_raw_and_never_choose_an_order(order, expected):
    state = activity.initial_state()
    state["order"] = list(reversed(expected))
    raw = decision("arrange", order=order)
    raw["evidence_ids"] = ["diagnostic-only"]
    before, proposal = deepcopy(state), deepcopy(raw)
    after, receipt, terminal, required = interface.apply_adapted_action(raw, state, visible_events=[])
    normalized = receipt["interface"]
    assert normalized["status"] == "ready" and normalized["raw_proposal"] == proposal
    assert normalized["normalized_proposal"]["arguments"]["order"] == expected
    assert normalized["normalized_proposal"]["evidence_ids"] == proposal["evidence_ids"]
    assert len(normalized["normalizations"]) == int(isinstance(order, str))
    assert after["order"] == expected and after["cards"] == before["cards"]
    assert receipt["kind"] == "action_applied" and receipt["result"]["changed"]
    assert terminal is None and required == [] and state == before and raw == proposal
    assert after["memory"]["events"][-1]["source"]["arguments"]["order"] == expected


@pytest.mark.parametrize("order", ["[a, b]", ' [a,b]', '["a","b"]', "['a','b']", "a,b", "[a,a]",
                                  "[a,b]; pretend_success()", ["a", "a"], ["a"], ["a", "b", "a"],
                                  {"0": "a", "1": "b"}, None, True])
def test_no_heuristic_order_repair_or_partial_install(order):
    state = activity.initial_state()
    before = deepcopy(state)
    proposal = decision("arrange", order=order)
    after, receipt, terminal, required = interface.apply_adapted_action(proposal, state, visible_events=[])
    assert after == before == state and receipt["kind"] == "interface_rejected"
    assert receipt["interface"]["normalized_proposal"] is None
    assert receipt["interface"]["raw_proposal"] == proposal
    assert receipt["interface"]["normalizations"] == [] and required == [] and terminal is None


@pytest.mark.parametrize("tool", interface.EXPRESSION_TOOLS)
def test_all_four_expression_tools_map_only_visible_unique_inner_refs(tool):
    state, first, second = state_with_sources()
    if tool == "revise_intention":
        state, made, _, _ = activity.apply_action(decision("intend", text="原意向"), state, visible_events=[])
        args = {"id": made["event"]["id"], "base_version": 1, "status": "paused", "reason": ""}
    else:
        args = {"text": "新的原话"}
    raw = decision(tool, **args, refs=[first["source"]["id"], second["id"]])
    raw["evidence_ids"] = ["wrong", "wrong", first["source"]["id"]]
    before = deepcopy(state)
    after, receipt, _, _ = interface.apply_adapted_action(raw, state, visible_events=[first, second])
    assert receipt["kind"] == "expression_recorded"
    adapted = receipt["interface"]
    assert adapted["raw_proposal"] == raw
    assert adapted["normalized_proposal"]["arguments"]["refs"] == [first["id"], second["id"]]
    assert adapted["normalized_proposal"]["evidence_ids"] == raw["evidence_ids"]
    assert adapted["normalizations"] == [{"field": "arguments.refs[0]", "kind": "visible_source_id", "before": "record-a", "after": first["id"]}]
    event = receipt["event"]
    assert event["arguments"]["refs"] == [first["id"], second["id"]]
    assert event["diagnostics"]["evidence_ids"] == raw["evidence_ids"]
    assert after["memory"]["events"][:-1] == before["memory"]["events"] and state == before
    if tool in ("appraise", "interpret"):
        assert memory.current_intentions(after["memory"]) == []


@pytest.mark.parametrize("refs,visible_kind", [(["record-b"], "first"), (["event-000002"], "first"),
                                             (["absent"], "both"), (["record-a", "record-a"], "both"),
                                             (["record-a", "event-000001"], "both"),
                                             (["record-a", "absent"], "both"), (["record-a"], "none"),
                                             ("record-a", "both"), ([None], "both")])
def test_unshown_unknown_and_duplicate_references_never_fall_back_to_archive(refs, visible_kind):
    state, first, second = state_with_sources()
    visible = {"first": [first], "both": [first, second], "none": []}[visible_kind]
    before = deepcopy(state)
    after, receipt, _, _ = interface.apply_adapted_action(decision("appraise", text="评价", refs=refs), state, visible_events=visible)
    assert receipt["kind"] == "interface_rejected" and after == before
    assert receipt["interface"]["normalized_proposal"] is None


@pytest.mark.parametrize("mutation", ["other_branch", "partial", "boolean_value", "kind", "duplicate"])
def test_complete_visible_event_equality_is_required_before_aliasing(mutation):
    state, first, second = state_with_sources()
    visible = [deepcopy(first)]
    if mutation == "other_branch": visible[0]["source"]["text"] = "别的分支同名不同正文"
    if mutation == "partial": del visible[0]["source"]["details"]
    if mutation == "boolean_value": visible[0]["source"]["details"]["version"] = True
    if mutation == "kind": visible[0]["kind"] = "appraisal"
    if mutation == "duplicate": visible.append(deepcopy(first))
    before = deepcopy(state)
    after, receipt, _, _ = interface.apply_adapted_action(decision("appraise", text="评价", refs=["record-a"]), state, visible_events=visible)
    assert receipt["kind"] == "interface_rejected" and after == before == state


@pytest.mark.parametrize("show_collision", [False, True])
def test_outer_inner_namespace_collision_rejects_even_with_one_visible_candidate(show_collision):
    state = activity.initial_state()
    state["memory"], first = memory.append_source(state["memory"], {"id": "event-000002", "text": "first"})
    state["memory"], second = memory.append_source(state["memory"], {"id": "different-inner", "text": "second"})
    visible = [first, second] if show_collision else [first]
    after, receipt, _, _ = interface.apply_adapted_action(decision("interpret", text="某种解释", refs=["event-000002"]),
                                                        state, visible_events=visible)
    assert receipt["kind"] == "interface_rejected" and "ambiguous" in receipt["error"]
    assert after == state


def test_identical_common_history_and_same_event_outer_inner_name_are_legal():
    state = activity.initial_state()
    state["memory"], source = memory.append_source(state["memory"], {"id": "event-000001", "body": "共同检查点"})
    independent_branch = deepcopy(state)
    branch_view = deepcopy(independent_branch["memory"]["events"])
    after, receipt, _, _ = interface.apply_adapted_action(decision("appraise", text="当前评价", refs=[source["id"]]),
        state, visible_events=branch_view)
    assert receipt["kind"] == "expression_recorded" and receipt["interface"]["normalizations"] == []
    assert after["memory"]["events"][-1]["arguments"]["refs"] == [source["id"]]


def test_top_evidence_never_adds_semantic_refs_and_missing_refs_stay_missing():
    state, first, second = state_with_sources()
    raw = decision("intend", text="新想法")
    raw["evidence_ids"] = {"unresolved": ["record-a", "nonexistent"]}
    after, receipt, _, _ = interface.apply_adapted_action(raw, state, visible_events=[])
    assert receipt["kind"] == "expression_recorded"
    assert "refs" not in receipt["interface"]["normalized_proposal"]["arguments"]
    assert memory.current_intentions(after["memory"])[0]["refs"] == []
    assert receipt["event"]["diagnostics"]["evidence_ids"] == raw["evidence_ids"]


def test_normalization_does_not_bypass_stale_version_checks_or_retype_nonexpression_tools():
    state, first, second = state_with_sources()
    state, made, _, _ = activity.apply_action(decision("intend", text="原意向"), state, visible_events=[])
    key = made["event"]["id"]
    state, _, _, _ = activity.apply_action(decision("revise_intention", id=key, base_version=1, status="paused"), state, visible_events=[])
    before = memory.current_intentions(state["memory"])
    after, receipt, _, _ = interface.apply_adapted_action(decision("revise_intention", id=key, base_version=1,
        status="active", refs=["record-a"]), state, visible_events=[first])
    assert receipt["interface"]["status"] == "ready" and receipt["kind"] == "expression_rejected"
    assert "stale" in receipt["error"] and memory.current_intentions(after["memory"]) == before
    proposal = decision("recall", event_id="record-a")
    normalized = interface.normalize_proposal(proposal, state["memory"], visible_events=[first])
    assert normalized["normalized_proposal"] == proposal and normalized["normalizations"] == []


def test_adapter_returns_independent_raw_normalized_receipt_and_state_copies():
    state, first, second = state_with_sources()
    raw = decision("appraise", text="  原话\n", refs=["record-a"])
    raw["evidence_ids"] = ["record-a"]
    before, raw_before, visible = deepcopy(state), deepcopy(raw), [deepcopy(first)]
    after, receipt, _, _ = interface.apply_adapted_action(raw, state, visible_events=visible)
    saved = deepcopy(after)
    receipt["interface"]["raw_proposal"]["arguments"]["text"] = "mutated raw"
    receipt["interface"]["normalized_proposal"]["arguments"]["refs"].append("mutated")
    receipt["event"]["arguments"]["text"] = "mutated receipt"
    assert raw == raw_before and state == before and after == saved
    raw["arguments"]["refs"].clear()
    visible[0]["source"]["text"] = "mutated input"
    assert after == saved and state == before


def test_future_menu_explicitly_describes_json_types_without_installing_it():
    frozen_menu = deepcopy(activity.TOOLS)
    menu = interface.interface_tools()
    schemas = {item["name"]: item["arguments_schema"] for item in menu}
    assert schemas["arrange"]["properties"]["order"]["oneOf"] == [
        {"type": "array", "enum": [["a", "b"], ["b", "a"]]},
        {"type": "string", "enum": ["[a,b]", "[b,a]"]}]
    assert schemas["revise_intention"]["properties"]["base_version"]["type"] == "integer"
    for name in interface.EXPRESSION_TOOLS:
        assert schemas[name]["properties"]["refs"]["type"] == "array"
        assert "evidence_ids" not in schemas[name]["properties"]
    menu[0]["arguments_schema"]["properties"].clear()
    assert activity.TOOLS == frozen_menu and interface.interface_tools()[0]["arguments_schema"]["properties"]
