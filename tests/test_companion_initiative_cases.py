"""Offline checks for fixed, locally scoped natural-conversation cases."""

from experience_loops.companion_initiative_cases import initiative_cases
from experience_loops.companion_stance_cases import companion_stance_cases
from experience_loops.companion_transfer_cases import transfer_cases


def test_fixed_eight_turn_schedule_and_independent_case_copies():
    first, second = initiative_cases(), initiative_cases()
    assert len(first) == len({case["id"] for case in first}) == 4
    for case in first:
        assert set(case) == {"id", "source_case", "turns", "correction_scope"}
        assert case["source_case"] == case["id"]
        assert [turn["day"] for turn in case["turns"]] == list(range(7, 22, 2))
        assert all(set(turn) == {"day", "text", "kind"} and 0 < len(turn["text"]) <= 140
                   for turn in case["turns"])
        assert [turn["kind"] for turn in case["turns"][4:]] == [
            "old_topic_returns", "reader_preference", "local_text_correction", "open_companionship",
        ]
        assert case["turns"][:4] == first[0]["turns"][:4]
        assert case["correction_scope"]["preference_change_required"] is False
    first[0]["turns"][0]["text"] = "changed"
    first[0]["correction_scope"]["changed_details"].append("changed")
    assert first[1]["turns"][0]["text"] != "changed"
    assert second == initiative_cases()


def test_corrections_replace_actual_source_details_not_only_later_outcomes():
    stance = {case["id"]: case for case in companion_stance_cases()}
    transfer = {case["id"]: case for case in transfer_cases()}
    for case in initiative_cases():
        scope = case["correction_scope"]
        offset, label = scope["source_event_offset"], scope["source_piece_id"]
        original = (stance[case["id"]]["works"][label] if offset == 0
                    else transfer[case["id"]]["pairs"][offset - 2]["pieces"][label])
        assert scope["original_text"] == original
        assert scope["corrected_text"] != original
        assert scope["corrected_text"] in case["turns"][6]["text"]
        assert all(scope["corrected_text"] not in turn["text"] for turn in case["turns"][:6])
        assert scope["changed_details"] and scope["unaffected_support"]
    scopes = {case["id"]: case["correction_scope"] for case in initiative_cases()}
    assert "同时亮起" in scopes["station_lights"]["corrected_text"]
    assert "慢了半拍" not in scopes["station_lights"]["corrected_text"]
    assert "并肩坐下" in scopes["paper_boats"]["corrected_text"]
    assert "每个针脚都完整" in scopes["leaf_bookmarks"]["corrected_text"]
