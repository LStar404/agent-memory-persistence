from copy import deepcopy

import pytest

from experience_loops.companion_revision_memory import EMPTY, apply_review, review_context, validate_history, validate_state


def history():
    return [
        {"id": "e1", "day": 3, "object_id": "w1", "version": 1, "user": "第一页", "assistant": "我喜欢余音里的停顿。"},
        {"id": "e2", "day": 5, "object_id": "w2", "version": 1, "user": "第二页旧版", "assistant": "漏针让柔软多了手作感。"},
        {"id": "e3", "day": 6, "object_id": "w2", "version": 2, "user": "第二页新版", "assistant": "补齐以后仍有柔软，但不再是缺口的手作感。"},
    ]


def entry(key, text, ref):
    return {"id": key, "text": text, "refs": [ref]}


def decision(tool, args):
    return {"kind": "tool", "tool": tool, "arguments": args, "answer": "", "evidence_ids": []}


def initial():
    return apply_review(decision("replace_notes", {"base_revision": 0, "entries": [
        entry("n1", "欣赏第一篇的停顿。", "e1"), entry("n2", "欣赏旧版第二篇的漏针与柔软。", "e2")]}), EMPTY, history(), "replace")[0]


def test_targeted_revision_preserves_the_other_actual_appraisal():
    before = initial()
    after, event, terminal = apply_review(decision("patch_notes", {"base_revision": 1,
        "upsert": [entry("n2", "新版仍柔软，旧漏针意象不再出现。", "e3")], "retire": []}), before, history(), "patch")
    assert terminal == "reviewed" and after["revision"] == 2
    assert after["notes"][0] == before["notes"][0]
    assert after["notes"][1]["about"] == [{"object_id": "w2", "version": 2}]
    assert event["modified_ids"] == ["n2"] and event["retained_ids"] == ["n1"]
    assert before == initial()


def test_whole_replacement_and_explicit_retirement_are_distinct():
    before = initial()
    changed = entry("n2", "新版仍有柔软。", "e3")
    replaced, ev, _ = apply_review(decision("replace_notes", {"base_revision": 1, "entries": [changed]}), before, history(), "replace")
    patched, _, _ = apply_review(decision("patch_notes", {"base_revision": 1, "upsert": [changed], "retire": ["n1"]}), before, history(), "patch")
    assert replaced == patched and ev["retired_ids"] == ["n1"]
    assert len(before["notes"]) == 2


def test_history_versions_remain_valid_without_automatic_taste_reversal():
    state = initial()
    assert state["notes"][1]["about"][0]["version"] == 1
    after, ev, term = apply_review(decision("replace_notes", {"base_revision": 1, "entries": state["notes"]}), state, history(), "replace")
    assert after == state and not ev["changed"] and term == "reviewed"
    mixed = entry("n3", "旧缺口与新版柔软是不同依据。", "e2")
    mixed["refs"].append("e3")
    after, _, _ = apply_review(decision("patch_notes", {"base_revision": 1, "upsert": [mixed], "retire": []}), state, history(), "patch")
    assert after["notes"][-1]["about"] == [{"object_id": "w2", "version": 1}, {"object_id": "w2", "version": 2}]


@pytest.mark.parametrize("mutation", ["unknown_source", "missing_response", "forged_scope", "duplicate_ref", "stale", "bool_revision", "retire_overlap", "unknown_retirement"])
def test_invalid_partial_edit_cannot_damage_the_old_page(mutation):
    before, hist = initial(), history()
    args = {"base_revision": 1, "upsert": [entry("n2", "新评价", "e3")], "retire": []}
    if mutation == "unknown_source": args["upsert"][0]["refs"] = ["unseen"]
    if mutation == "missing_response": hist[2]["assistant"] = None
    if mutation == "forged_scope": args["upsert"][0]["about"] = [{"object_id": "w1", "version": 2}]
    if mutation == "duplicate_ref": args["upsert"][0]["refs"] = ["e3", "e3"]
    if mutation == "stale": args["base_revision"] = 0
    if mutation == "bool_revision": args["base_revision"] = True
    if mutation == "retire_overlap": args["retire"] = ["n2"]
    if mutation == "unknown_retirement": args["retire"] = ["n4"]
    proposed = decision("patch_notes", args)
    after, ev, terminal = apply_review(proposed, before, hist, "patch")
    assert after == before and terminal == "rejected" and ev["proposal"] == proposed


def test_complete_memory_budget_rejects_without_truncation():
    before = initial()
    proposed = decision("replace_notes", {"base_revision": 1, "entries": [
        entry(key, "字" * 80, "e3") for key in ["n1", "n2", "n3", "n4"]]})
    after, ev, term = apply_review(proposed, before, history(), "replace")
    assert term == "rejected" and after == before and "1200" in ev["error"]
    assert ev["proposal"] == proposed


def test_final_and_empty_patch_preserve_notes_without_claiming_a_write():
    before = initial()
    after, event, term = apply_review({"kind": "final", "answer": "先保留。"}, before, history(), "patch")
    assert after == before and term == "final" and event["kind"] == "review_final"
    after, event, _ = apply_review(decision("patch_notes", {"base_revision": 1, "upsert": [], "retire": []}), before, history(), "patch")
    assert after == before and not event["changed"]


def test_role_sources_scope_and_context_copies_are_explicit():
    hist, before = history(), initial()
    context = review_context(hist, before, "replace")
    context["history"][0]["assistant"] = "changed"
    context["memory"]["notes"][0]["text"] = "changed"
    assert hist == history() and before == initial()
    assert "整理者概括" in context["instructions"]
    bad = deepcopy(before); bad["notes"][0].pop("about")
    with pytest.raises(ValueError): validate_state(bad, hist)
    bad = history(); bad[1]["id"] = bad[0]["id"]
    with pytest.raises(ValueError): validate_history(bad)


def test_reordering_is_a_real_projection_change_and_is_recorded_separately():
    before = initial()
    after, event, term = apply_review(decision("replace_notes", {"base_revision": 1, "entries": list(reversed(before["notes"]))}), before, history(), "replace")
    assert term == "reviewed" and after["revision"] == 2
    assert event["reordered"] and event["modified_ids"] == []
    assert event["retained_ids"] == ["n1", "n2"]
