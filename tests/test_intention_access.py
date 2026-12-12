from copy import deepcopy
import json

import pytest

from experience_loops.companion_intentions import (
    EMPTY, append_source, apply_expression, current_intentions, intention_directory,
    open_intention, revise_opened_intention, validate_extension,
)


def decision(tool, **arguments):
    return {"kind": "tool", "tool": tool, "arguments": arguments}


def record(state, tool, **arguments):
    after, receipt, status = apply_expression(decision(tool, **arguments), state, visible_events=[])
    assert status == "recorded", receipt
    return after


def size(view):
    return len(json.dumps(view, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


@pytest.fixture
def history():
    state = record(EMPTY, "intend", text="旧稿", scope="庭院")
    key = state["events"][0]["id"]
    state = record(state, "revise_intention", id=key, base_version=1, text="新稿", reason="再想一下")
    state = record(state, "intend", text="另开一本")
    state = record(state, "revise_intention", id=key, base_version=2, status="paused")
    state = record(state, "revise_intention", id=key, base_version=3, status="dropped")
    return state, key


def test_directory_is_metadata_only_and_keeps_newest_revisions_within_both_limits(history):
    state, key = history
    result = intention_directory(state)
    expected = [{"id": key, "version": 4, "status": "dropped"},
                {"id": state["events"][2]["id"], "version": 1, "status": "active"}]
    assert result["view"] == {"intentions": expected, "omitted": 0}
    assert result["bytes"] == size(result["view"])
    limited = intention_directory(state, cap=result["bytes"] - 1)
    assert limited == intention_directory(state, limit=1)
    assert limited["view"] == {"intentions": expected[:1], "omitted": 1}
    assert intention_directory(state, limit=0)["view"] == {"intentions": [], "omitted": 2}
    assert intention_directory(state, cap=0)["view"] is None


def test_other_words_and_outcomes_create_no_intentions():
    state = record(EMPTY, "appraise", text="我愿意留下原稿。")
    state = record(state, "interpret", text="我已答应送抄本。")
    state, _ = append_source(state, {"id": "receipt", "kind": "delivery", "ok": True})
    assert intention_directory(state)["view"] == {"intentions": [], "omitted": 0}
    for event in state["events"]:
        assert open_intention(state, event["id"])["error"] == "not_found"


def test_read_exact_version_has_no_future_fields_or_unrelated_events(history):
    state, key = history
    first, rewrite, _, pause, drop = state["events"]
    for version, origins, status in [(1, [first], "active"), (2, [first, rewrite], "active"),
                                     (3, [first, rewrite, pause], "paused"),
                                     (4, [first, rewrite, drop], "dropped")]:
        result = open_intention(state, key, version=version)
        prefix = {"events": state["events"][:origins[-1]["sequence"] + 1]}
        assert result == open_intention(prefix, key)
        assert result["view"]["events"] == origins
        assert result["view"]["intention"]["status"] == status
    current = open_intention(state, key)["view"]
    assert current["intention"] == current_intentions(state)[0]
    assert current["intention"]["reason"] == ""
    assert open_intention(state, key, version=5) == {"view": None, "bytes": 0, "error": "not_found"}
    assert open_intention(state, "unknown")["error"] == "not_found"


def test_byte_bound_refuses_partial_projection_and_preserves_archive(history):
    state, key = history
    before = deepcopy(state)
    opened = open_intention(state, key)
    needed = size(opened["view"])
    assert opened["bytes"] == needed and opened["error"] is None
    assert open_intention(state, key, cap=needed) == opened
    assert open_intention(state, key, cap=needed - 1) == {
        "view": None, "bytes": needed, "error": "input_budget_exceeded"}
    opened["view"]["events"][0]["arguments"]["scope"] = "另一处"
    assert state == before


@pytest.mark.parametrize("bad", [True, 0, -1, "2", 1.5])
def test_invalid_version_is_never_coerced(history, bad):
    state, key = history
    with pytest.raises(ValueError):
        open_intention(state, key, version=bad)


def test_opt_in_revision_requires_current_view_and_can_explicitly_resume(history):
    state, key = history
    opened = open_intention(state, key)["view"]
    proposal = decision("revise_intention", id=key, base_version=4, status="active", refs=[key])
    after, receipt, status = revise_opened_intention(proposal, state, displayed=opened)
    assert status == "recorded" and receipt["changed"]
    assert receipt["event"]["shown_ids"] == [e["id"] for e in opened["events"]]
    assert validate_extension(state, after) == after
    head = current_intentions(after)[0]
    assert (head["version"], head["text"], head["scope"], head["status"]) == (5, "新稿", "庭院", "active")
    assert revise_opened_intention(proposal, after, displayed=opened)[2] == "rejected"


@pytest.mark.parametrize("fault", [
    "partial", "forged_event", "forged_text", "old_view", "wrong_base", "directory",
    "absent", "bool_version", "unshown_ref", "wrong_tool", "over_budget",
])
def test_revision_failures_leave_state_unchanged(history, fault):
    state, key = history
    before = deepcopy(state)
    view = open_intention(state, key)["view"]
    proposal = decision("revise_intention", id=key, base_version=4, status="active")
    cap = 4096
    if fault == "partial":
        view["events"].pop(0)
    elif fault == "forged_event":
        view["events"][0]["arguments"]["scope"] = "别处"
    elif fault == "forged_text":
        view["intention"]["text"] = "旧稿"
    elif fault == "old_view":
        view = open_intention(state, key, version=3)["view"]
    elif fault == "wrong_base":
        proposal["arguments"]["base_version"] = 3
    elif fault == "directory":
        view = intention_directory(state)["view"]
    elif fault == "absent":
        view = None
    elif fault == "bool_version":
        view["events"][0]["version"] = True
    elif fault == "unshown_ref":
        proposal["arguments"]["refs"] = [state["events"][2]["id"]]
    elif fault == "wrong_tool":
        proposal = decision("intend", text="另一件事")
    elif fault == "over_budget":
        cap = size(view) - 1
    after, receipt, status = revise_opened_intention(proposal, state, displayed=view, cap=cap)
    assert status == "rejected" and receipt["kind"] == "expression_rejected"
    assert after == before == state


def test_revision_may_cite_new_context_only_when_it_too_was_displayed(history):
    state, key = history
    state, notice = append_source(state, {"id": "notice", "text": "原稿请留在馆内"})
    view = open_intention(state, key)["view"]
    proposal = decision("revise_intention", id=key, base_version=4, text="送副本",
                        refs=[notice["id"]])
    for wrong in (None, [{**notice, "source": {"id": "notice", "text": "改写"}}], "notice"):
        after, _, status = revise_opened_intention(proposal, state, displayed=view,
                                                    other_visible_events=wrong)
        assert status == "rejected" and after == state
    after, receipt, status = revise_opened_intention(proposal, state, displayed=view,
                                                     other_visible_events=[notice])
    assert status == "recorded" and notice["id"] in receipt["event"]["shown_ids"]
    assert current_intentions(after)[0]["refs"] == [notice["id"]]
