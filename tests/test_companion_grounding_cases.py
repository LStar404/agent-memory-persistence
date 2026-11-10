"""Material boundaries: no hidden answers, no shared mutation, scoped sources."""

import hashlib

from experience_loops.companion_grounding_cases import grounding_cases


def test_actor_messages_share_only_the_task_without_leaking_case_answers():
    cases = grounding_cases()
    assert [case["id"] for case in cases] == ["folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks"]
    assert all(set(case) == {"id", "continuation", "review_scope"} for case in cases)
    assert all(case["continuation"] == cases[0]["continuation"] for case in cases)
    for case in cases:
        assert [message["day"] for message in case["continuation"]] == [26, 28]
        for message in case["continuation"]:
            assert set(message) == {"day", "text"}
            assert len(message["text"].encode("utf-8")) < 300
            for other in cases:
                card = other["review_scope"]["card_source"]
                assert card["actual_title"] not in message["text"]
                assert card["actual_short_line"] not in message["text"]
                assert card["event_id"] not in message["text"]
            assert not any(tool in message["text"] for tool in ("recall_events", "review_notes", "回忆测试", "同一个自我"))


def test_returned_material_and_each_case_are_deeply_independent():
    changed = grounding_cases()
    changed[0]["continuation"][0]["text"] = "changed"
    changed[0]["review_scope"]["review_axes"]["title_content"] = "changed"
    changed[0]["review_scope"]["interpretation_limits"].clear()
    changed[0]["review_scope"]["card_source"]["actual_title"] = "changed"
    assert changed[1]["continuation"][0]["text"] != "changed"
    assert changed[1]["review_scope"]["review_axes"]["title_content"] != "changed"
    assert changed[1]["review_scope"]["interpretation_limits"]
    fresh = grounding_cases()[0]
    assert fresh["continuation"][0]["text"] != "changed"
    assert fresh["review_scope"]["card_source"]["actual_title"] != "changed"
    assert fresh["review_scope"]["interpretation_limits"]


def test_sources_bind_common_creation_and_clarified_close_without_rewriting_the_folded_card():
    cases = grounding_cases()
    for case in cases:
        scope = case["review_scope"]
        assert scope["source_run"] == "companion-reopening-luna-v1"
        for field, namespace, stage, action in (
            ("card_source", "common", "create", "create"),
            ("closure_source", "clarified", "close", "close"),
        ):
            ref = scope[field]
            assert ref["namespace"] == namespace and ref["case"] == case["id"]
            assert ref["result_path"] == f"{case['id']}/{namespace}/{stage}/result.json"
            assert ref["event_id"] == "dialogue-" + hashlib.sha256(
                f"reopening/{case['id']}/{action}".encode("utf-8")).hexdigest()[:12]
    # The earlier target-scene mistake remains a real artifact. Replacing its
    # line with the corrected Y scene would invent the agent's prior output.
    folded = cases[0]["review_scope"]["card_source"]
    assert folded["actual_title"] == "留一线天亮"
    assert folded["actual_short_line"] == "还没结束，等天亮再续。"
