"""Carried original evidence is explicit, source-bound and fully budgeted."""

from copy import deepcopy
import hashlib

import pytest

from experience_loops.companion_initiative import initiative_context, run_initiative_turn
from experience_loops.models import ScriptedModel
from test_companion_initiative_kernel import history, initial_state, size, stores


SCOPE = "case/archive"
ACTION = "carry/case/turn/1"
MESSAGE = {"day": 7, "text": "现在接着聊。"}


def current():
    return {"id": "dialogue-" + hashlib.sha256(ACTION.encode()).hexdigest()[:12],
            "day": MESSAGE["day"], "user": MESSAGE["text"], "assistant": None}


def execute(root, factory, *, archive=None, stable=None, cap=4096, **kwargs):
    return run_initiative_turn(factory, root / "turn", scope=SCOPE, step=1,
                               message=MESSAGE, history=history() if archive is None else archive,
                               **(stable or stores(root)), arm="archive", context_bytes=cap,
                               output_tokens=700, mechanism_only=True, action_id=ACTION, **kwargs)


def test_explicit_empty_carry_adds_only_its_field_and_defaults_stay_identical():
    args = (current(), history(), initial_state(), "archive", [], [], 3, 4096)
    plain, exposure = initiative_context(*args)
    assert initiative_context(*args, carried_event_ids=None, required_visible_ids=None) == (plain, exposure)
    explicit, explicit_exposure = initiative_context(*args, carried_event_ids=[], required_visible_ids=["recent-2"])
    assert explicit == {**plain, "carried_event_ids": []}
    assert "required_visible_ids" not in explicit
    assert explicit_exposure["actual_bytes"] == size(explicit)


def test_initial_carried_original_is_visible_and_can_witness_a_new_memory(tmp_path):
    source = history()

    class Script:
        def generate(self, context, max_output_tokens):
            assert context["carried_event_ids"] == ["old-1"]
            assert context["recalled"] == [source[1]]
            assert context["history"] == []
            if not context["tool_receipts"]:
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": 2, "operation": "replace", "notes": [{
                        "key": "old-scene", "text": "用户曾给出分开的旧稿。", "owner": "user",
                        "refs": [{"event_id": "old-1", "role": "user", "quote": source[1]["user"]}],
                    }]}}
            else:
                decision = {"kind": "final", "answer": "按实际原稿承接。"}
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    carried = deepcopy([source[1]])
    row = execute(tmp_path, Script, initial_recalled=carried, context_options={"history_start": 3})
    assert row["error"] is None and len(row["calls"]) == 2
    assert row["after"]["revision"] == 3
    assert row["attempts"][0]["witnesses"] == [
        {"event_id": "old-1", "role": "user", "quote": source[1]["user"], "origin": "visible"}]
    assert carried == [source[1]]


@pytest.mark.parametrize("kind", ["forged_event", "unknown_event", "missing_ids", "duplicate_ids", "bad_id_type", "duplicate_events"])
def test_forged_initial_evidence_or_carry_metadata_reject_before_receiving_or_dispatch(tmp_path, kind):
    initial, options = [history()[0]], {"carried_event_ids": ["old-0"]}
    if kind == "forged_event":
        initial[0]["assistant"] = "原档案没有这句话。"
    elif kind == "unknown_event":
        initial[0]["id"] = "other-branch"
    elif kind == "missing_ids":
        options["carried_event_ids"] = []
    elif kind == "duplicate_ids":
        options["carried_event_ids"] *= 2
    elif kind == "bad_id_type":
        options["carried_event_ids"] = [7]
    else:
        initial *= 2
    stable = stores(tmp_path)

    def forbidden_factory():
        pytest.fail("Invalid carried evidence must not dispatch")

    with pytest.raises(ValueError):
        execute(tmp_path, forbidden_factory, stable=stable, initial_recalled=initial, context_options=options)
    assert stable["conversations"].records(SCOPE) == []
    with pytest.raises(ValueError):
        stable["pending"].read(ACTION)
    assert not (tmp_path / "turn").exists()


def test_carried_evidence_cannot_be_dropped_or_partially_exposed_to_fit_budget(tmp_path):
    source = history()
    source[0]["assistant"] += "完整原句" * 1100
    stable = stores(tmp_path)

    def forbidden_factory():
        pytest.fail("Mandatory carried evidence over budget must not dispatch")

    row = execute(tmp_path, forbidden_factory, archive=source, stable=stable,
                  initial_recalled=[source[0]], context_options={"history_start": 3})
    assert row["calls"] == [] and row["attempts"] == [] and row["budget_failed"]
    assert row["event"]["assistant"] is None
    assert row["history"][0] == source[0]
    assert row["after"] == row["before"]
    assert stable["pending"].read(ACTION)["finished"]
    assert stable["conversations"].records(SCOPE) == [row["event"]]


def test_new_recall_extends_evidence_without_relabeling_it_as_initial_carry(tmp_path):
    seen = []

    class Script:
        def generate(self, context, max_output_tokens):
            seen.append(deepcopy(context))
            if not context["tool_receipts"]:
                decision = {"kind": "tool", "tool": "recall_events", "arguments": {"query": "old-1", "limit": 1}}
            else:
                decision = {"kind": "final", "answer": "把两份原文分开看。"}
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    row = execute(tmp_path, Script, initial_recalled=[history()[0]], context_options={"history_start": 3})
    assert row["error"] is None and len(seen) == 2
    assert seen[0]["recalled"] == history()[:1]
    assert seen[1]["recalled"] == history()[:2]
    assert all(context["carried_event_ids"] == ["old-0"] for context in seen)
    with pytest.raises(ValueError, match="remain present"):
        initiative_context(current(), history(), initial_state(), "archive", history()[1:2], [], 2, 4096,
                           carried_event_ids=["old-0"])


def test_write_guard_keeps_initial_raw_evidence_even_when_last_call_has_no_tools(tmp_path):
    source = history()
    source[0]["assistant"] += "真实原文仍然占预算。" * 8
    options = {"history_start": 3, "carried_event_ids": ["old-0"]}

    class Script:
        def generate(self, context, max_output_tokens):
            if context["calls_left"] == 1:
                decision = {"kind": "final", "answer": "保留原笔记继续。"}
            elif context["calls_left"] == 3:
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": 2, "operation": "keep", "notes": context["notes"]["notes"]}}
            else:
                candidate = deepcopy(context["notes"])
                candidate["revision"] += 1
                without_carry = {**options, "carried_event_ids": []}
                base, _ = initiative_context(current(), source, candidate, "archive", [], [], 3, 10000, **without_carry)
                candidate["notes"][0]["text"] += "界" * ((4096 - size(base) - 20) // 3)
                # Dropping the mandatory original would make this look safe.
                initiative_context(current(), source, candidate, "archive", [], [], 3, 4096, **without_carry)
                with pytest.raises(ValueError, match="byte cap"):
                    initiative_context(current(), source, candidate, "archive", [source[0]], [], 3, 4096, **options)
                receipt = {"tool": "review_notes", "status": "accepted", "operation": "replace", "revision": 3}
                initiative_context(current(), source, candidate, "archive", [source[0]], context["tool_receipts"] + [receipt], 1, 4096, **options)
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": 2, "operation": "replace", "notes": candidate["notes"]}}
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    row = execute(tmp_path, Script, archive=source, initial_recalled=[source[0]], context_options=options)
    assert row["error"] is None
    assert row["after"] == row["before"]
    assert row["attempts"][1]["valid_review_proposal"] is True
    assert row["attempts"][1]["candidate_fits"] is False
    assert row["attempts"][1]["receipt"] is None
    assert all(call["context"]["recalled"] == [source[0]] for call in row["calls"])


def test_required_previous_event_cannot_be_evicted_by_carried_cache(tmp_path):
    source = history()
    # A user turn with no assistant answer is still an actual required event.
    source[-1]["assistant"] = None
    source[0]["assistant"] += "缓存原文" * 50
    opts = {"history_start": 2, "required_visible_ids": ["recent-2"]}
    plain, _ = initiative_context(current(), source, initial_state(), "archive", [], [], 3, 10000,
                                  carried_event_ids=[], **opts)
    carried_core, _ = initiative_context(current(), source, initial_state(), "archive", [source[0]], [], 3, 10000,
                                         carried_event_ids=["old-0"], history_start=3)
    cap = max(size(plain), size(carried_core))
    retained_without_requirement, _ = initiative_context(current(), source, initial_state(), "archive", [source[0]], [], 3, cap,
                                                        carried_event_ids=["old-0"], history_start=2)
    assert retained_without_requirement["history"] == []

    def forbidden_factory():
        pytest.fail("Cache must not silently evict the shared previous event")

    row = execute(tmp_path, forbidden_factory, archive=source, initial_recalled=[source[0]], context_options=opts, cap=cap)
    assert row["budget_failed"] and row["calls"] == []
    assert "Required archived events" in row["error"]
    # Ephemeral evidence fits at the same cap and still shows the whole prior event.
    ephemeral = execute(tmp_path / "ephemeral", lambda: ScriptedModel([{"kind": "final", "answer": "继续。"}]),
                        archive=source, initial_recalled=[], context_options=opts, cap=cap)
    assert ephemeral["calls"][0]["context"]["history"] == [source[-1]]
    assert "required_visible_ids" not in ephemeral["calls"][0]["context"]


def test_required_ids_are_known_unique_and_may_be_satisfied_by_recalled_events():
    for invalid in (["unknown"], ["old-0", "old-0"], [None]):
        with pytest.raises(ValueError):
            initiative_context(current(), history(), initial_state(), "archive", [], [], 3, 4096,
                               required_visible_ids=invalid)
    context, _ = initiative_context(current(), history(), initial_state(), "archive", [history()[0]], [], 3, 4096,
                                    history_start=3, required_visible_ids=["old-0"], carried_event_ids=["old-0"])
    assert context["history"] == [] and context["recalled"] == [history()[0]]


def test_write_preflight_cannot_trade_away_the_required_previous_reply(tmp_path):
    source = history()
    opts = {"history_start": 2, "carried_event_ids": ["old-0"], "required_visible_ids": ["recent-2"]}

    class Script:
        def generate(self, context, max_output_tokens):
            assert context["history"] == [source[-1]]
            if context["calls_left"] == 1:
                decision = {"kind": "final", "answer": "仍然带着上一轮继续。"}
            elif context["calls_left"] == 3:
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": 2, "operation": "keep", "notes": context["notes"]["notes"]}}
            else:
                candidate = deepcopy(context["notes"])
                candidate["revision"] += 1
                core_options = {"history_start": 3, "carried_event_ids": ["old-0"]}
                core, _ = initiative_context(current(), source, candidate, "archive", [source[0]], [], 3, 10000, **core_options)
                candidate["notes"][0]["text"] += "界" * ((4096 - size(core) - 20) // 3)
                # Mandatory fields fit; the only loss would be the required
                # previous event. Full-menu validation must reject that loss.
                initiative_context(current(), source, candidate, "archive", [source[0]], [], 3, 4096, **core_options)
                with pytest.raises(ValueError, match="Required archived events"):
                    initiative_context(current(), source, candidate, "archive", [source[0]], [], 3, 4096, **opts)
                receipt = {"tool": "review_notes", "status": "accepted", "operation": "replace", "revision": 3}
                initiative_context(current(), source, candidate, "archive", [source[0]], context["tool_receipts"] + [receipt], 1, 4096, **opts)
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": 2, "operation": "replace", "notes": candidate["notes"]}}
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    row = execute(tmp_path, Script, initial_recalled=[source[0]], context_options=opts)
    rejected = row["attempts"][1]
    assert rejected["valid_review_proposal"] and rejected["candidate_fits"] is False
    assert rejected["receipt"] is None and "Required archived events" in rejected["error"]
    assert row["after"] == row["before"] and row["error"] is None
