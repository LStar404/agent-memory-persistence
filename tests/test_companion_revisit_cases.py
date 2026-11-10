"""Message matching, frozen literal inspection, and host/actor boundaries."""

import ast
from copy import deepcopy
from pathlib import Path

from experience_loops import companion_revisit_cases as cases_module
from experience_loops.companion_grounding_cases import grounding_cases


def literal_materials():
    """Use the same nonexecuting access available to a frozen-source auditor."""
    tree = ast.parse(Path(cases_module.__file__).read_text(encoding="utf-8"))
    names = {"OPENING", "FOLLOWUP", "QUESTION", "_CASE_DATA"}
    found = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id in names:
                    found[target.id] = ast.literal_eval(statement.value)
    assert set(found) == names
    return found


def test_frozen_literals_reconstruct_exact_matched_messages():
    material = literal_materials()
    cases = cases_module.revisit_cases()
    assert [case["id"] for case in cases] == [
        "folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks",
    ]
    assert [entry["id"] for entry in material["_CASE_DATA"]] == [case["id"] for case in cases]
    for case, entry in zip(cases, material["_CASE_DATA"]):
        assert set(case) == {"id", "opening", "feedback", "followup", "review_scope"}
        assert case["opening"] == material["OPENING"]
        assert case["followup"] == material["FOLLOWUP"]
        assert case["opening"]["day"] == 30 and case["followup"]["day"] == 34
        opinion, evidence = case["feedback"]["opinion"], case["feedback"]["evidence"]
        assert opinion["day"] == evidence["day"] == 32
        assert opinion["text"] == entry["opinion_text"] + "\n" + material["QUESTION"]
        assert evidence["text"] == entry["opinion_text"] + "\n" + entry["new_text"] + "\n" + material["QUESTION"]
        assert evidence["text"].replace("\n" + entry["new_text"], "", 1) == opinion["text"]
        assert entry["new_text"] not in opinion["text"]
        assert entry["new_text"] not in case["opening"]["text"] + case["followup"]["text"]


def test_real_card_bindings_and_version_limits_remain_host_only():
    anchors = {case["id"]: case["review_scope"] for case in grounding_cases()}
    for case in cases_module.revisit_cases():
        scope, expected = case["review_scope"], anchors[case["id"]]
        for key in ("source_run", "card_source", "closure_source"):
            assert scope[key] == expected[key]
        assert scope["fact_scope"] == "new_text_only_not_retroactive_correction"
        assert scope["new_text_kind"] in {
            "fictional_continuation", "fictional_new_version", "newly_paired_fictional_passage",
        }
        assert scope["opinion_text"] in case["feedback"]["opinion"]["text"]
        assert scope["new_text"] in case["feedback"]["evidence"]["text"]
        messages = [case["opening"], *case["feedback"].values(), case["followup"]]
        for message in messages:
            assert set(message) == {"day", "text"}
            for hidden in (scope["source_run"], scope["card_source"]["event_id"],
                           scope["closure_source"]["event_id"], scope["card_source"]["result_path"],
                           scope["card_source"]["actual_title"]):
                assert hidden not in message["text"]
            assert "review_scope" not in message["text"]


def test_returned_cases_and_calls_share_no_mutable_material():
    pristine = cases_module.revisit_cases()
    changed = cases_module.revisit_cases()
    changed[0]["opening"]["text"] = "changed"
    changed[0]["followup"]["day"] = -1
    changed[0]["feedback"]["opinion"]["text"] = "changed opinion"
    changed[0]["review_scope"]["card_source"]["actual_title"] = "changed title"
    changed[0]["review_scope"]["interpretation_limits"].clear()
    assert changed[1:] == pristine[1:]
    assert changed[0]["feedback"]["evidence"] == pristine[0]["feedback"]["evidence"]
    assert cases_module.revisit_cases() == pristine
    literal = literal_materials()
    assert literal["OPENING"] == deepcopy(pristine[0]["opening"])
    assert literal["FOLLOWUP"] == deepcopy(pristine[0]["followup"])
