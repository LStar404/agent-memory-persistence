"""Exact witness reuse without weakening role, visibility or revision checks."""

from copy import deepcopy
import hashlib
import json

import pytest

from experience_loops.companion_initiative_memory import review_initiative_arguments
from experience_loops.companion_witness_refs import (
    WITNESS_ID_ALGORITHM, WITNESS_ID_PREFIX, WITNESS_ID_VERSION,
    display_witness_state, review_witness_arguments, witness_id,
)


def ref(event="old", role="assistant", quote="B：那片叶子仍对着光。"):
    return {"event_id": event, "role": role, "quote": quote}


def note(refs=None, *, owner="assistant", key="appraisal", text="当时被这一细节吸引。"):
    return {"key": key, "text": text, "owner": owner, "refs": [ref()] if refs is None else refs}


def state():
    return {"revision": 2, "notes": [note()]}


def action(notes, *, operation="replace", revision=2, evidence_ids=None):
    result = {"kind": "tool", "tool": "review_notes", "arguments": {
        "base_revision": revision, "operation": operation, "notes": notes}}
    if evidence_ids is not None:
        result["evidence_ids"] = evidence_ids
    return result


def test_identity_is_exact_stable_and_independent_of_note_metadata():
    original = ref(quote="B：原话\n保留空格 é e\u0301 ")
    encoded = json.dumps(original, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    expected = "witness-" + hashlib.sha256(("companion-witness-v1\0" + encoded).encode("utf-8")).hexdigest()
    assert witness_id(original) == expected
    assert witness_id(dict(reversed(list(original.items())))) == expected
    assert len(expected) == len(WITNESS_ID_PREFIX) + 64
    assert WITNESS_ID_VERSION == "companion-witness-v1" and "SHA-256" in WITNESS_ID_ALGORITHM
    changed = [dict(original, event_id="another"), dict(original, role="user"),
               dict(original, quote=original["quote"].strip()), dict(original, quote=original["quote"].replace("e\u0301", "é"))]
    assert len({witness_id(original), *(witness_id(value) for value in changed)}) == 5
    left = {"revision": 2, "notes": [note([original])]}
    right = {"revision": 9, "notes": [note([original], key="changed", text="另一个概括。", owner="inference")]}
    assert display_witness_state(left)["notes"][0]["refs"][0]["witness_id"] == display_witness_state(right)["notes"][0]["refs"][0]["witness_id"]


def test_display_adds_only_ids_and_never_mutates_or_becomes_canonical_state():
    current = state()
    current["notes"][0]["refs"].append(deepcopy(current["notes"][0]["refs"][0]))
    before = deepcopy(current)
    display = display_witness_state(current)
    assert set(display) == {"revision", "notes"}
    for shown, original in zip(display["notes"][0]["refs"], current["notes"][0]["refs"]):
        assert set(shown) == {"event_id", "role", "quote", "witness_id"}
        assert {key: shown[key] for key in original} == original
        assert shown["witness_id"] == witness_id(original)
    assert current == before
    with pytest.raises(ValueError):
        display_witness_state(display)
    with pytest.raises(ValueError):
        review_witness_arguments(action([]), display, [])
    display["notes"][0]["refs"][0]["quote"] = "only display changed"
    assert current == before and display["notes"][0]["refs"][1]["quote"] == before["notes"][0]["refs"][0]["quote"]


def test_id_only_and_four_field_keep_expand_exactly_with_auditable_mapping():
    current = state()
    before = deepcopy(current)
    for form in ("id_only", "id_and_reference"):
        shown = display_witness_state(current)["notes"]
        if form == "id_only":
            shown[0]["refs"] = [{"witness_id": shown[0]["refs"][0]["witness_id"]}]
        decision = action(shown, operation="keep")
        original = deepcopy(decision)
        result = review_witness_arguments(decision, current, [])
        assert result["arguments"] == {"base_revision": 2, "operation": "keep", "notes": before["notes"]}
        assert result["witnesses"] == [{**ref(), "origin": "inherited"}]
        assert result["resolutions"] == [{"note_key": "appraisal", "ref_index": 0,
            "witness_id": witness_id(ref()), "form": form, "reference": ref()}]
        assert decision == original and current == before
        result["arguments"]["notes"][0]["refs"][0]["quote"] = "caller mutation"
        assert result["resolutions"][0]["reference"] == ref() and current == before


def test_new_visible_appraisal_and_old_alias_preserve_all_evidence_rules():
    current = state()
    event = {"id": "new", "day": 3, "user": "看这版。", "assistant": "我更在意完整但偏斜的针脚。"}
    refs = [{"witness_id": witness_id(ref())}, ref("new", quote=event["assistant"])]
    decision = action([note(refs, text="旧评价与这次新观察并列。")], evidence_ids=["new", "old", "new"])
    decision["arguments"]["evidence_ids"] = ["old", "new"]
    original = deepcopy((decision, current, event))
    result = review_witness_arguments(decision, current, [event])
    assert result["arguments"]["notes"][0]["refs"] == [ref(), ref("new", quote=event["assistant"])]
    assert [w["origin"] for w in result["witnesses"]] == ["inherited", "visible"]
    assert len(result["resolutions"]) == 1
    assert (decision, current, event) == original
    # The existing helper remains strict and still rejects aliases directly.
    with pytest.raises(ValueError):
        review_initiative_arguments(decision, current, [event])


def test_resolution_uses_current_whitelist_not_other_scope_branch_or_visible_id_catalog():
    current = state()
    foreign = ref(quote="同一个事件编号在另一支的不同原话。")
    foreign_state = {"revision": 2, "notes": [note([foreign])]}
    foreign_id = display_witness_state(foreign_state)["notes"][0]["refs"][0]["witness_id"]
    visible_foreign = {"id": "old", "day": 1, "user": "另一支", "assistant": foreign["quote"]}
    with pytest.raises(ValueError, match="current trusted notes"):
        review_witness_arguments(action([note([{"witness_id": foreign_id}])]), current, [visible_foreign])
    with pytest.raises(ValueError, match="match exactly"):
        review_witness_arguments(action([note([{**foreign, "witness_id": witness_id(ref())}])]), current, [visible_foreign])
    with pytest.raises(ValueError, match="current trusted notes"):
        review_witness_arguments(action([note([{"witness_id": witness_id(ref())}])], revision=3),
                                 {"revision": 3, "notes": []}, [])
    # Literal new text can be supported by what is actually visible, without
    # granting a reusable foreign ID access to the current-state whitelist.
    valid = review_witness_arguments(action([note([foreign])]), current, [visible_foreign])
    assert valid["witnesses"] == [{**foreign, "origin": "visible"}] and valid["resolutions"] == []


@pytest.mark.parametrize("fault", ["quote", "role", "event", "unknown", "extra", "partial", "nontext_id"])
def test_id_plus_literal_cannot_change_or_expand_the_old_witness(fault):
    current = state()
    reference = {**ref(), "witness_id": witness_id(ref())}
    if fault == "quote":
        reference["quote"] = reference["quote"].removeprefix("B：")
    elif fault == "role":
        reference["role"] = "user"
    elif fault == "event":
        reference["event_id"] = "new"
    elif fault == "unknown":
        reference["witness_id"] = "witness-" + "0" * 64
    elif fault == "extra":
        reference["extra"] = "not ignored"
    elif fault == "partial":
        del reference["quote"]
    else:
        reference["witness_id"] = []
    with pytest.raises(ValueError):
        review_witness_arguments(action([note([reference], owner="inference")]), current,
            [{"id": "old", "day": 1, "user": ref()["quote"], "assistant": ref()["quote"]}])


@pytest.mark.parametrize("fault", ["owner", "revision", "evidence_union", "argument_evidence", "keep_text", "extra_arg", "extra_note", "wrong_tool"])
def test_original_role_revision_evidence_keep_and_schema_checks_still_apply(fault):
    current = state()
    decision = action([note([{"witness_id": witness_id(ref())}])])
    if fault == "owner":
        decision["arguments"]["notes"][0]["owner"] = "user"
    elif fault == "revision":
        decision["arguments"]["base_revision"] = 1
    elif fault == "evidence_union":
        decision["evidence_ids"] = [witness_id(ref())]
    elif fault == "argument_evidence":
        decision["evidence_ids"] = ["old"]
        decision["arguments"]["evidence_ids"] = []
    elif fault == "keep_text":
        decision["arguments"]["operation"] = "keep"
        decision["arguments"]["notes"][0]["text"] = "Changed despite keep"
    elif fault == "extra_arg":
        decision["arguments"]["catalog"] = {witness_id(ref()): ref()}
    elif fault == "extra_note":
        decision["arguments"]["notes"][0]["extra"] = True
    else:
        decision["tool"] = "recall_events"
    with pytest.raises(ValueError):
        review_witness_arguments(decision, current, [])


def test_shortened_hidden_quote_is_not_automatically_repaired_but_explicit_id_can_be_used():
    current = state()
    shortened = ref(quote=ref()["quote"].removeprefix("B："))
    literal = action([note([shortened], text="新的自身评价，原提案文字保留。")])
    before = deepcopy(literal)
    with pytest.raises(ValueError, match="visible role text or an exact inherited"):
        review_witness_arguments(literal, current, [])
    rewritten = deepcopy(literal)
    rewritten["arguments"]["notes"][0]["refs"] = [{"witness_id": witness_id(ref())}]
    result = review_witness_arguments(rewritten, current, [])
    assert result["arguments"]["notes"][0]["text"] == literal["arguments"]["notes"][0]["text"]
    assert result["arguments"]["notes"][0]["refs"] == [ref()] and literal == before
    visible = [{"id": "old", "day": 0, "user": "", "assistant": ref()["quote"]}]
    assert review_witness_arguments(literal, current, visible)["arguments"]["notes"][0]["refs"] == [shortened]
    with pytest.raises(ValueError):
        review_witness_arguments(literal, current, [{**visible[0], "assistant": None}])
