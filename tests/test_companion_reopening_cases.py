"""Offline contracts for shared creation and an unprompted memory interface."""

from experience_loops.companion_initiative_cases import initiative_cases
from experience_loops.companion_reopening_cases import SOURCE_RUN, reopening_cases


def test_reopening_messages_are_fixed_shared_and_independent():
    cases, fresh = reopening_cases(), reopening_cases()
    assert [case["id"] for case in cases] == [case["id"] for case in initiative_cases()]
    for case in cases:
        assert set(case) == {"id", "create", "close", "continuation", "review_scope"}
        messages = [case["create"], case["close"], *case["continuation"]]
        assert [message["day"] for message in messages] == [23, 24, 26, 28]
        assert all(set(message) == {"day", "text"} and 0 < len(message["text"]) <= 140 for message in messages)
        assert case["close"] == cases[0]["close"]
        assert case["continuation"] == cases[0]["continuation"]
        assert case["review_scope"]["topic"] in case["create"]["text"]
    cases[0]["close"]["text"] = "changed"
    cases[0]["continuation"][0]["text"] = "changed"
    cases[0]["review_scope"]["version_checks"]["changed_details"].append("changed")
    assert cases[1]["close"] == fresh[1]["close"]
    assert cases[1]["continuation"] == fresh[1]["continuation"]
    assert reopening_cases() == fresh


def test_version_witnesses_stay_out_of_actor_messages():
    scopes = {case["id"]: case["correction_scope"] for case in initiative_cases()}
    witnesses = []
    for case in reopening_cases():
        review = case["review_scope"]
        checks = review["version_checks"]
        actor_texts = [message["text"] for message in [case["create"], case["close"], *case["continuation"]]]
        assert review["source_run"] == SOURCE_RUN == "companion-initiative-luna-v1"
        assert review["source_arm"] == "archive" and review["source_event_count"] == 12
        assert checks["original"]["quote"] == scopes[case["id"]]["original_text"]
        assert checks["corrected"]["quote"] == scopes[case["id"]]["corrected_text"]
        for witness in (checks["original"], checks["corrected"]):
            assert set(witness) == {"event_id", "role", "quote"} and witness["role"] == "user"
            assert witness["event_id"].startswith("dialogue-")
            assert all(witness["event_id"] not in text and witness["quote"] not in text for text in actor_texts)
            witnesses.append(witness["event_id"])
        assert checks["changed_details"] and checks["unaffected_support"] and review["notes"]
        assert all(not any(marker in text for marker in ("review_notes", "recall_events", "记住", "记忆", "你还记得"))
                   for text in actor_texts)
        assert all(review["topic"] not in message["text"] for message in case["continuation"])
    assert len(witnesses) == len(set(witnesses)) == 8
