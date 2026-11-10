"""Single-turn reuse and window-boundary checks; all decisions are scripted."""

import ast
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import pytest

from experience_loops.companion_attribution import AttributionStore
from experience_loops.companion_initiative import (
    RECALL_DESCRIPTION, REVIEW_DESCRIPTION, _import_state, initiative_context, run_initiative_turn,
)
from experience_loops.companion_initiative_memory import PendingTurnStore
from experience_loops.companion_memory import ConversationStore
from experience_loops.lifespan import _encoded
from experience_loops.models import ScriptedModel


INSTRUCTIONS = "请自然回应当前消息，尽量两三句、80字以内，写在answer中。可直接回答；工具可用时按需使用。笔记区分说话者及推断。"


def size(value):
    return len(_encoded(value).encode("utf-8"))


def history():
    return [
        {"id": "old-0", "day": 0, "user": "先只听我说。", "assistant": "我更喜欢保留空白。"},
        {"id": "old-1", "day": 1, "user": "旧稿中，两条路分开。", "assistant": "有一点离别感。"},
        {"id": "recent-2", "day": 5, "user": "其实原文写的是两条路汇合。", "assistant": "按汇合这版来读。"},
    ]


def initial_state():
    return {"revision": 2, "notes": [{"key": "old-view", "text": "助手曾谈到空白。", "owner": "assistant",
                                     "refs": [{"event_id": "old-0", "role": "assistant", "quote": "保留空白"}]}]}


def stores(root, scope="case/archive"):
    root.mkdir(parents=True, exist_ok=True)
    notes = AttributionStore(root / "notes.sqlite")
    _import_state(notes, scope, initial_state(), {"source_run": "scripted"})
    return {"notes": notes, "conversations": ConversationStore(root / "conversations.sqlite"),
            "pending": PendingTurnStore(root / "pending.sqlite")}


def execute(root, factory, *, scope="case/archive", message=None, archive=None, state_stores=None, **options):
    return run_initiative_turn(factory, root / "turn", scope=scope, step=0,
                               message=message or {"day": 7, "text": "现在接着聊。"},
                               history=history() if archive is None else archive,
                               **(state_stores or stores(root, scope)), arm="archive", context_bytes=4096,
                               output_tokens=700, mechanism_only=True, **options)


def test_default_context_is_byte_identical_to_v1_and_keeps_its_literal_audit_contract():
    current = {"id": "current", "day": 7, "user": "现在接着聊。", "assistant": None}
    source, state = history(), initial_state()
    expected = {"instructions": INSTRUCTIONS,
                "tools": [{"name": "review_notes", "description": REVIEW_DESCRIPTION},
                          {"name": "recall_events", "description": RECALL_DESCRIPTION}],
                "calls_left": 3, "history": source, "recalled": [], "tool_receipts": [], "notes": state,
                "current": {"event_id": "current", "day": 7, "text": "现在接着聊。"}, "omitted_events": 0}
    context, exposure = initiative_context(current, source, state, "archive", [], [], 3, 4096)
    assert _encoded(context) == _encoded(expected)
    assert exposure == {"uncropped_bytes": size(expected), "actual_bytes": size(expected),
                        "visible_history_ids": [event["id"] for event in source], "recalled_ids": [], "omitted_ids": [],
                        "omission_rule": "longest chronological suffix of whole non-recalled events fitting after mandatory fields"}
    assert initiative_context(current, source, state, "archive", [], [], 3, 4096,
                              history_start=0, instructions=None, review_description=None) == (context, exposure)
    path = Path(__file__).resolve().parents[1] / "src/experience_loops/companion_initiative.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "initiative_context")
    literal = next(value for node in ast.walk(function) if isinstance(node, ast.Dict)
                   for key, value in zip(node.keys, node.values) if isinstance(key, ast.Constant) and key.value == "instructions")
    assert ast.literal_eval(literal) == INSTRUCTIONS


def test_default_kernel_preserves_v1_event_identity_result_shape_and_durable_final(tmp_path):
    stable = stores(tmp_path)
    row = execute(tmp_path, lambda: ScriptedModel([{"kind": "final", "answer": "实际的唯一回复。"}]), state_stores=stable)
    assert set(row) == {"current", "history", "before", "after", "attempts", "calls", "response_text", "event", "error", "budget_failed"}
    action = "initiative/case/archive/turn/0"
    expected_id = "dialogue-" + hashlib.sha256(action.encode("utf-8")).hexdigest()[:12]
    assert row["current"] == {"id": expected_id, "day": 7, "user": "现在接着聊。", "assistant": None}
    assert row["event"] == {**row["current"], "assistant": "实际的唯一回复。"}
    expected_context, exposure = initiative_context(row["current"], history(), initial_state(), "archive", [], [], 3, 4096)
    assert row["calls"][0]["context"] == expected_context
    assert row["attempts"][0]["exposure"] == exposure
    assert row["before"] == row["after"] == initial_state()
    assert stable["conversations"].records("case/archive") == [row["event"]]
    assert stable["pending"].read(action)["event"] == row["event"]
    assert stable["pending"].read(action)["finished"] is True
    assert json.loads((tmp_path / "turn/result.json").read_text(encoding="utf-8")) == row
    assert json.loads((tmp_path / "turn/attempt-000/calls/call-0001.json").read_text(encoding="utf-8")) == row["calls"][0]


def test_window_floor_keeps_old_archive_hidden_even_on_final_call_but_allows_exact_recall():
    current = {"id": "current", "day": 7, "user": "现在接着聊。", "assistant": None}
    source = history()
    for remaining in (3, 1):
        context, exposure = initiative_context(current, source, initial_state(), "archive", [], [], remaining, 4096, history_start=2)
        assert context["history"] == source[2:]
        assert context["omitted_events"] == 2
        assert exposure["outside_window_ids"] == ["old-0", "old-1"]
        assert exposure["omitted_ids"] == ["old-0", "old-1"]
        bloated = deepcopy(source)
        bloated[0]["user"] *= 10000
        assert initiative_context(current, bloated, initial_state(), "archive", [], [], remaining, 4096, history_start=2) == (context, exposure)
    recalled, exposure = initiative_context(current, source, initial_state(), "archive", [source[0]], [], 2, 4096, history_start=2)
    assert recalled["history"] == source[2:] and recalled["recalled"] == [source[0]]
    assert recalled["omitted_events"] == 1 and exposure["omitted_ids"] == ["old-1"]
    assert exposure["outside_window_ids"] == ["old-0", "old-1"]
    for invalid in (-1, 4, True):
        with pytest.raises(ValueError, match="boundary"):
            initiative_context(current, source, initial_state(), "archive", [], [], 3, 4096, history_start=invalid)


def test_reset_recall_then_write_uses_old_actual_text_and_the_same_options_on_every_call(tmp_path):
    options = {"history_start": 2, "instructions": "继续这段对话。", "review_description": REVIEW_DESCRIPTION + " 笔记可供下次接续。"}
    seen = []

    class Script:
        def generate(self, context, max_output_tokens):
            seen.append(deepcopy(context))
            if not context["tool_receipts"]:
                decision = {"kind": "tool", "tool": "recall_events", "arguments": {"query": "old-0", "limit": 1}}
            elif context["calls_left"] == 2:
                event = context["recalled"][0]
                entry = {"key": "recalled", "text": "用户当时要求先听。", "owner": "user",
                         "refs": [{"event_id": event["id"], "role": "user", "quote": event["user"]}]}
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": context["notes"]["revision"], "operation": "replace", "notes": [entry]}}
            else:
                decision = {"kind": "final", "answer": "实际召回后回复。"}
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    row = execute(tmp_path, Script, context_options=options, action_id="new-study/shared-current")
    assert len(row["calls"]) == 3 and row["error"] is None
    assert [item["action"] for item in row["attempts"]] == ["recall_events", "review_notes", None]
    assert all(context["instructions"] == options["instructions"] for context in seen)
    assert all(context["history"] == history()[2:] for context in seen)
    assert seen[0]["recalled"] == [] and seen[1]["recalled"] == [history()[0]]
    assert row["attempts"][1]["witnesses"] == [{"event_id": "old-0", "role": "user", "quote": "先只听我说。", "origin": "visible"}]
    assert row["after"]["revision"] == 3
    assert row["current"]["id"] == "dialogue-" + hashlib.sha256(b"new-study/shared-current").hexdigest()[:12]
    assert seen[0]["tools"][0]["description"] == seen[1]["tools"][0]["description"] == options["review_description"]
    assert seen[2]["tools"] == []
    assert all(item["exposure"]["outside_window_ids"] == ["old-0", "old-1"] for item in row["attempts"])


def test_longer_review_description_is_used_by_full_menu_candidate_guard(tmp_path):
    description = REVIEW_DESCRIPTION + "扩展工具说明。" * 55
    options = {"history_start": 3, "review_description": description, "instructions": "自然接续。"}

    class Script:
        def generate(self, context, max_output_tokens):
            state = context["notes"]
            if context["calls_left"] == 1:
                decision = {"kind": "final", "answer": "笔记没改，正常回复。"}
            elif context["calls_left"] == 3:
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": state["revision"], "operation": "keep", "notes": state["notes"]}}
            else:
                candidate = deepcopy(state)
                candidate["revision"] += 1
                current = {"id": context["current"]["event_id"], "day": 7, "user": "现在接着聊。", "assistant": None}
                short_options = {**options, "review_description": REVIEW_DESCRIPTION}
                base, _ = initiative_context(current, history(), candidate, "archive", [], [], 3, 10000, **short_options)
                candidate["notes"][0]["text"] += "界" * ((4096 - size(base) - 40) // 3)
                # This would pass if the guard accidentally used v1 defaults.
                initiative_context(current, history(), candidate, "archive", [], [], 3, 4096, **short_options)
                with pytest.raises(ValueError, match="byte cap"):
                    initiative_context(current, history(), candidate, "archive", [], [], 3, 4096, **options)
                receipt = {"tool": "review_notes", "status": "accepted", "operation": "replace", "revision": candidate["revision"]}
                initiative_context(current, history(), candidate, "archive", [], context["tool_receipts"] + [receipt], 1, 4096, **options)
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": state["revision"], "operation": "replace", "notes": candidate["notes"]}}
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    row = execute(tmp_path, Script, context_options=options)
    assert row["error"] is None and row["response_text"] is not None
    assert row["after"] == row["before"]
    rejected = row["attempts"][1]
    assert rejected["valid_review_proposal"] is True and rejected["candidate_fits"] is False
    assert rejected["receipt"] is None
    assert row["attempts"][0]["witnesses"][0]["origin"] == "inherited"
    assert all(call["context"]["history"] == [] for call in row["calls"])


def test_max_calls_one_keeps_notes_read_only_and_does_not_offer_tools(tmp_path):
    class Script:
        def generate(self, context, max_output_tokens):
            assert context["tools"] == [] and context["calls_left"] == 1
            assert context["notes"] == initial_state()
            return ScriptedModel([{"kind": "tool", "tool": "review_notes", "arguments": {
                "base_revision": 2, "operation": "replace", "notes": []}}]).generate(context, max_output_tokens)

    row = execute(tmp_path, Script, max_calls=1)
    assert len(row["calls"]) == 1 and row["event"]["assistant"] is None
    assert row["after"] == row["before"] == initial_state()
    assert row["attempts"][0]["receipt"] is None
    assert row["error"] == "Call budget exhausted without a final reply"


def test_other_branch_current_id_is_not_a_witness_without_visible_source(tmp_path):
    first = execute(tmp_path / "a", lambda: ScriptedModel([{"kind": "final", "answer": "A分支实际回复。"}]),
                    scope="case/a", message={"day": 7, "text": "只属于A的当前消息。"}, action_id="study/case/a/0")

    class Script:
        def generate(self, context, max_output_tokens):
            if context["tool_receipts"]:
                decision = {"kind": "final", "answer": "B分支独立回复。"}
            else:
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": 2, "operation": "replace", "notes": [{
                        "key": "stolen", "text": "试图借别处分支的用户原句。", "owner": "user",
                        "refs": [{"event_id": first["current"]["id"], "role": "user", "quote": first["current"]["user"]}],
                    }]}}
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    second = execute(tmp_path / "b", Script, scope="case/b", action_id="study/case/b/0")
    assert second["after"] == second["before"]
    assert second["attempts"][0]["valid_review_proposal"] is False
    assert second["attempts"][0]["receipt"] is None
    assert second["current"]["id"] != first["current"]["id"]
    assert second["error"] is None
