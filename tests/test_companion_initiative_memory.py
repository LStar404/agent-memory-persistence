"""Local provenance and persistence checks, not evidence of model behavior."""

from copy import deepcopy
from concurrent.futures import ThreadPoolExecutor

import pytest

from experience_loops.companion_initiative_memory import (
    PendingTurnStore, review_initiative_arguments, witness_origins,
)
from experience_loops.companion_memory import ConversationStore


def ref(event_id, role, quote):
    return {"event_id": event_id, "role": role, "quote": quote}


def note(key, owner, refs, text="这是带出处的笔记，不自动证明结论。"):
    return {"key": key, "text": text, "owner": owner, "refs": refs}


def proposal(state, notes, *, operation="replace", evidence_ids=()):
    return {"kind": "tool", "tool": "review_notes", "evidence_ids": list(evidence_ids),
            "arguments": {"base_revision": state["revision"], "operation": operation, "notes": notes}}


@pytest.fixture
def state():
    return {"revision": 3, "notes": [
        note("old-user", "user", [ref("old-0", "user", "先听我说")]),
        note("old-assistant", "assistant", [ref("old-1", "assistant", "也许可以留一点空间")]),
    ]}


@pytest.fixture
def visible():
    return [
        {"id": "recent-0", "day": 5, "user": "这一周，我想先聊聊。", "assistant": "我更喜欢慢一点的片段。"},
        {"id": "current-0", "day": 7, "user": "今天可以给我一个建议。\n先只讨论邀请。", "assistant": None},
    ]


def test_keep_inherits_hidden_quotes_without_recall_and_copies_all_inputs(state):
    decision = proposal(state, deepcopy(state["notes"]), operation="keep", evidence_ids=["old-1", "old-0"])
    decision["arguments"]["evidence_ids"] = ["old-0", "old-1", "old-0"]
    before = deepcopy((decision, state))
    args = review_initiative_arguments(decision, state, [])
    assert args == {"base_revision": 3, "operation": "keep", "notes": state["notes"]}
    assert witness_origins(args, state, []) == [
        {**entry["refs"][0], "origin": "inherited"} for entry in state["notes"]
    ]
    args["notes"][0]["refs"][0]["quote"] = "输出副本被改动"
    assert (decision, state) == before


def test_write_combines_visible_sources_and_exact_inheritance_without_semantic_oracle(state, visible):
    entries = [
        note("inherited-reframed", "inference", [state["notes"][1]["refs"][0]], "助手的看法，尚未得到用户确认。"),
        note("current", "user", [ref("current-0", "user", "今天可以给我一个建议。\n先只讨论邀请。")]),
        note("assistant", "assistant", [ref("recent-0", "assistant", "更喜欢慢一点")]),
        note("overgeneralization", "user", [ref("current-0", "user", "今天可以给我一个建议")],
             "用户永远需要建议。"),
    ]
    decision = proposal(state, entries, evidence_ids=["current-0", "recent-0", "old-1", "current-0"])
    before = deepcopy((decision, state, visible))
    args = review_initiative_arguments(decision, state, visible)
    assert args["notes"] == entries
    assert [item["origin"] for item in witness_origins(args, state, visible)] == [
        "inherited", "visible", "visible", "visible",
    ]
    assert (decision, state, visible) == before


@pytest.mark.parametrize("bad_ref", [
    ref("old-0", "user", "先听我说完"),
    ref("old-0", "user", "听我说"),
    ref("old-0", "assistant", "先听我说"),
    ref("old-1", "user", "也许可以留一点空间"),
    ref("unknown-0", "user", "先听我说"),
    ref("review-receipt-0", "assistant", "已保存笔记"),
    ref("current-0", "assistant", "好的，我会给建议"),
    ref("recent-0", "user", "我更喜欢慢一点的片段。"),
])
def test_known_ids_or_other_roles_do_not_authorize_new_quotes(state, visible, bad_ref):
    decision = proposal(state, [note("invalid", "inference", [bad_ref])], evidence_ids=[bad_ref["event_id"]])
    with pytest.raises(ValueError, match="visible role text|inherited quotation"):
        review_initiative_arguments(decision, state, visible)


def test_separate_inherited_snippets_cannot_be_joined_into_new_hidden_quote():
    state = {"revision": 1, "notes": [note("old", "user", [
        ref("old-0", "user", "今天"), ref("old-0", "user", "需要建议"),
    ])]}
    hidden = proposal(state, [note("joined", "user", [ref("old-0", "user", "今天需要建议")])])
    with pytest.raises(ValueError):
        review_initiative_arguments(hidden, state, [])
    source = [{"id": "old-0", "day": 0, "user": "今天需要建议。", "assistant": None}]
    args = review_initiative_arguments(hidden, state, source)
    assert witness_origins(args, state, source)[0]["origin"] == "visible"


def test_witnesses_deduplicate_exact_triples_and_prefer_actual_visible_source(state):
    old = state["notes"][0]["refs"][0]
    entries = [note("one", "user", [old, old]), note("two", "inference", [old])]
    shown = [{"id": "old-0", "day": 0, "user": "先听我说，别急着建议。", "assistant": None}]
    args = review_initiative_arguments(proposal(state, entries), state, shown)
    assert witness_origins(args, state, shown) == [{**old, "origin": "visible"}]
    assert witness_origins(args, state, []) == [{**old, "origin": "inherited"}]


@pytest.mark.parametrize("mistake", [
    "owner_swap", "stale", "keep_edit", "keep_reorder", "extra_argument", "extra_ref",
    "duplicate_key", "too_many_notes", "union_mismatch", "copy_mismatch", "malformed_copy",
    "blank_quote", "boolean_revision", "not_review", "duplicate_visible_id",
])
def test_ownership_revision_and_original_envelope_rules_stay_strict(state, visible, mistake):
    decision = proposal(state, deepcopy(state["notes"]), operation="keep", evidence_ids=["old-0", "old-1"])
    args = decision["arguments"]
    if mistake == "owner_swap":
        args["operation"] = "replace"
        args["notes"][1]["owner"] = "user"
    elif mistake == "stale":
        args["base_revision"] = 2
    elif mistake == "keep_edit":
        args["notes"][0]["text"] = "偷改结论"
    elif mistake == "keep_reorder":
        args["notes"].reverse()
    elif mistake == "extra_argument":
        args["archive"] = visible
    elif mistake == "extra_ref":
        args["notes"][0]["refs"][0]["origin"] = "inherited"
    elif mistake == "duplicate_key":
        args["operation"] = "replace"
        args["notes"].append(deepcopy(args["notes"][0]))
    elif mistake == "too_many_notes":
        args["operation"] = "replace"
        args["notes"] = [note(str(index), "user", [ref("old-0", "user", "先听我说")]) for index in range(7)]
    elif mistake == "union_mismatch":
        decision["evidence_ids"] = ["old-0"]
    elif mistake == "copy_mismatch":
        args["evidence_ids"] = []
    elif mistake == "malformed_copy":
        args["evidence_ids"] = ["old-0", None]
    elif mistake == "blank_quote":
        args["notes"][0]["refs"][0]["quote"] = "  "
    elif mistake == "boolean_revision":
        args["base_revision"] = True
    elif mistake == "not_review":
        decision["tool"] = "recall"
    elif mistake == "duplicate_visible_id":
        visible.append(deepcopy(visible[0]))
    with pytest.raises(ValueError):
        review_initiative_arguments(decision, state, visible)


def test_clear_needs_no_recall_and_inherited_authority_does_not_outlive_state(state):
    cleared = review_initiative_arguments(proposal(state, []), state, [])
    assert cleared == {"base_revision": 3, "operation": "replace", "notes": []}
    assert witness_origins(cleared, state, []) == []
    next_state = {"revision": 4, "notes": []}
    with pytest.raises(ValueError):
        review_initiative_arguments(proposal(next_state, state["notes"]), next_state, [])


def test_received_user_is_durable_quotable_and_final_event_uses_same_id(tmp_path):
    path = tmp_path / "一起.sqlite"
    pending = PendingTurnStore(path)
    conversations = ConversationStore(path)
    args = ("branch/中文", 0, 7, "今天可以给我一个建议。\n只讨论邀请。", "turn/中文/0")
    received = pending.receive(*args)
    assert received["assistant"] is None
    assert conversations.records(args[0]) == []
    pending = PendingTurnStore(path)
    assert pending.receive(*args) == received
    assert pending.read(args[-1])["finished"] is False
    state = {"revision": 0, "notes": []}
    decision = proposal(state, [note("current", "user", [ref(received["id"], "user", "只讨论邀请。")])])
    assert review_initiative_arguments(decision, state, [received])["notes"] == decision["arguments"]["notes"]
    assistant_claim = proposal(state, [note("future", "assistant", [ref(received["id"], "assistant", "我更喜欢")])])
    with pytest.raises(ValueError):
        review_initiative_arguments(assistant_claim, state, [received])
    reply = "我更喜欢先留一点空间。\n我们可以从邀请聊起。"
    final = conversations.append(*args[:4], reply, args[-1])
    assert final["id"] == received["id"]
    # Simulate a restart after the conversation append but before finish.
    pending = PendingTurnStore(path)
    assert conversations.append(*args[:4], reply, args[-1]) == final
    pending.finish(args[-1], reply)
    pending.finish(args[-1], reply)
    assert pending.read(args[-1]) == {
        "action_id": args[-1], "scope": args[0], "sequence": 0, "event": final, "finished": True,
    }
    assert pending.receive(*args) == received
    assert conversations.records(args[0]) == [final]
    assert review_initiative_arguments(assistant_claim, state, [final])["notes"]


@pytest.mark.parametrize("terminal", [None, "", "确实提交的回答。"])
def test_finish_is_immutable_including_none_and_does_not_append_a_conversation(tmp_path, terminal):
    path = tmp_path / "pending.sqlite"
    store = PendingTurnStore(path)
    conversations = ConversationStore(path)
    received = store.receive("scope", 0, 1, "消息", "action-0")
    store.finish("action-0", terminal)
    store = PendingTurnStore(path)
    assert store.finish("action-0", terminal) is None
    assert store.read("action-0")["finished"] is True
    assert store.read("action-0")["event"] == {**received, "assistant": terminal}
    for replacement in (None, "", "其他回答"):
        if replacement != terminal:
            with pytest.raises(ValueError, match="cannot change"):
                store.finish("action-0", replacement)
    assert conversations.records("scope") == []
    snapshot = store.read("action-0")
    snapshot["event"]["user"] = "篡改返回副本"
    assert store.read("action-0")["event"]["user"] == "消息"


def test_receive_rejects_changed_identity_location_or_user_without_partial_writes(tmp_path):
    store = PendingTurnStore(tmp_path / "pending.sqlite")
    original = ("scope", 0, 1, "原话", "action-0")
    received = store.receive(*original)
    for changed in (
        ("other", 0, 1, "原话", "action-0"),
        ("scope", 1, 1, "原话", "action-0"),
        ("scope", 0, 2, "原话", "action-0"),
        ("scope", 0, 1, "改写", "action-0"),
        ("scope", 0, 1, "原话", "different-action"),
    ):
        with pytest.raises(ValueError):
            store.receive(*changed)
    with pytest.raises(ValueError):
        store.read("different-action")
    assert store.read("action-0")["event"] == received
    other = store.receive("other", 0, 1, "另一个分支", "other-action")
    assert other["id"] != received["id"]


def test_receive_and_finish_validate_types_before_persisting(tmp_path):
    store = PendingTurnStore(tmp_path / "pending.sqlite")
    for args in (
        (" ", 0, 1, "消息", "action"), ("scope", True, 1, "消息", "action"),
        ("scope", 0, -1, "消息", "action"), ("scope", 0, 1, None, "action"),
        ("scope", 0, 1, "消息", " "),
    ):
        with pytest.raises(ValueError):
            store.receive(*args)
    with pytest.raises(ValueError):
        store.finish("unknown", None)
    store.receive("scope", 0, 1, "消息", "action")
    for value in (False, 1, {"answer": "不是最终文本"}):
        with pytest.raises(ValueError):
            store.finish("action", value)
    assert store.read("action")["finished"] is False


def test_concurrent_retries_have_one_immutable_receipt(tmp_path):
    path = tmp_path / "pending.sqlite"
    store = PendingTurnStore(path)
    args = ("scope", 0, 1, "只接收一次", "action")
    with ThreadPoolExecutor(max_workers=4) as pool:
        events = list(pool.map(lambda _: PendingTurnStore(path).receive(*args), range(8)))
    assert events == [events[0]] * 8
    with ThreadPoolExecutor(max_workers=4) as pool:
        assert list(pool.map(lambda _: PendingTurnStore(path).finish("action", "同一回答"), range(8))) == [None] * 8
    assert store.read("action")["event"]["assistant"] == "同一回答"
