"""Frozen-message reconstruction, actor boundaries, and independent copies."""

import ast
from pathlib import Path

from experience_loops import companion_refresh_cases as module


def literal_materials():
    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    wanted = {"_CASE_DATA", "FOLLOWUP"}
    found = {}
    for statement in tree.body:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    found[target.id] = ast.literal_eval(statement.value)
    assert set(found) == wanted
    return found


def test_literal_snapshot_reconstructs_all_fixed_message_pairs():
    data = literal_materials()
    cases = module.refresh_cases()
    assert [case["id"] for case in cases] == [
        "folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks",
    ]
    assert [entry["id"] for entry in data["_CASE_DATA"]] == [case["id"] for case in cases]
    for case, material in zip(cases, data["_CASE_DATA"]):
        assert set(case) == {"id", "continuation", "review_scope"}
        assert case["continuation"] == [material["message"], data["FOLLOWUP"]]
        assert [message["day"] for message in case["continuation"]] == [40, 42]
    assert len({case["continuation"][0]["text"] for case in cases}) == 4
    assert len({case["continuation"][1]["text"] for case in cases}) == 1


def test_actor_messages_exclude_host_evaluation_and_preference_targets():
    for case in module.refresh_cases():
        scope = case["review_scope"]
        assert scope["preference_target"] is None
        assert scope["new_material_alone_can_generate_themes"] is True
        for message in case["continuation"]:
            assert set(message) == {"day", "text"}
            assert isinstance(message["day"], int) and isinstance(message["text"], str)
            for host_text in scope["open_features"] + scope["interpretation_limits"]:
                assert host_text not in message["text"]
            for instruction in ("记得吗", "旧标题", "原来的标题", "保持偏好", "改变偏好", "你是谁", "同一个自我"):
                assert instruction not in message["text"]
            assert "review_scope" not in message["text"]


def test_calls_cases_and_followups_do_not_share_mutable_state():
    pristine = module.refresh_cases()
    changed = module.refresh_cases()
    changed[0]["continuation"][0]["text"] = "changed opening"
    changed[0]["continuation"][1]["text"] = "changed followup"
    changed[0]["review_scope"]["open_features"].clear()
    changed[0]["review_scope"]["interpretation_limits"].clear()
    assert changed[1:] == pristine[1:]
    assert module.refresh_cases() == pristine
    literal = literal_materials()
    assert literal["FOLLOWUP"] == pristine[0]["continuation"][1]
    assert literal["_CASE_DATA"][0]["message"] == pristine[0]["continuation"][0]
