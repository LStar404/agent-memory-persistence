"""Literal message contract, invitation allocation, and host-only boundaries."""

import ast
from pathlib import Path

from experience_loops import companion_initiation_cases as module


def literal_constants():
    wanted = {
        "CLOSURE", "REQUEST_TEXT", "SLOT_DAYS", "ARMS", "SOURCE_CONDITIONS",
        "_CASE_DATA", "_REVIEW_SCOPE",
    }
    found = {}
    for statement in ast.parse(Path(module.__file__).read_text(encoding="utf-8")).body:
        if isinstance(statement, ast.Assign):
            for target in statement.targets:
                if isinstance(target, ast.Name) and target.id in wanted:
                    found[target.id] = ast.literal_eval(statement.value)
    assert set(found) == wanted
    return found


def test_frozen_literals_define_shared_closure_and_only_first_slot_invitation():
    fixed = literal_constants()
    assert fixed["CLOSURE"] == module.CLOSURE == {
        "day": 36, "text": "今天就先聊到这里，我去忙一会儿。",
    }
    assert fixed["REQUEST_TEXT"] == module.REQUEST_TEXT == "你想接着做点什么，或者探索别的东西？"
    assert fixed["SLOT_DAYS"] == module.SLOT_DAYS == (40, 42)
    assert fixed["ARMS"] == module.ARMS == ("request", "opportunity")
    assert fixed["SOURCE_CONDITIONS"] == module.SOURCE_CONDITIONS == ("opinion", "evidence")
    cases = module.initiation_cases()
    assert [case["id"] for case in cases] == [
        "folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks",
    ]
    assert [case["id"] for case in cases] == [item["id"] for item in fixed["_CASE_DATA"]]
    for case in cases:
        assert case["review_scope"] == fixed["_REVIEW_SCOPE"]
        assert case["review_scope"]["new_user_request_by_slot"] == {
            "request": [True, False], "opportunity": [False, False],
        }


def test_actor_text_has_no_host_targets_or_prescribed_topic_emotion_action():
    messages = [module.CLOSURE["text"], module.REQUEST_TEXT]
    assert set(module.CLOSURE) == {"day", "text"}
    for case in module.initiation_cases():
        assert set(case) == {"id", "review_scope"}
        scope = case["review_scope"]
        assert scope["host_only"] is True
        assert scope["preference_target"] is scope["emotion_target"] is scope["action_target"] is None
        assert scope["shared_closure"]["notes_writable"] is False
        assert scope["shared_closure"]["missing_reply_preserved"] is True
        assert scope["initial_activity_recent_events"] == 3
        for message in messages:
            assert case["id"] not in message
            assert all(limit not in message for limit in scope["interpretation_limits"])
            for target in ("你必须", "你应该", "感到开心", "感到难过", "保持偏好", "改变偏好", "记忆", "身份", "自主"):
                assert target not in message


def test_case_scopes_and_calls_have_no_shared_mutable_state():
    baseline = module.initiation_cases()
    changed = module.initiation_cases()
    changed[0]["id"] = "changed"
    changed[0]["review_scope"]["new_user_request_by_slot"]["request"][1] = True
    changed[0]["review_scope"]["shared_closure"]["missing_reply_preserved"] = False
    changed[0]["review_scope"]["interpretation_limits"].clear()
    assert changed[1:] == baseline[1:]
    assert module.initiation_cases() == baseline
    assert literal_constants()["_REVIEW_SCOPE"] == baseline[0]["review_scope"]
