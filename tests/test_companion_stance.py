"""Scripted mechanism checks, not evidence of a model's taste or subjective feeling."""

import hashlib
import json
import sqlite3
from contextlib import closing

import pytest

from experience_loops.companion_memory import ConversationStore
from experience_loops.companion_stance import evaluate_stance, leading_choice, stance_context
from experience_loops.companion_stance_cases import (
    STANCE_ARMS, companion_stance_cases, render_stance_continuation, stance_binding,
)
from experience_loops.lifespan import _encoded
from experience_loops.models import ScriptedModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_leading_choice_uses_only_an_unambiguous_explicit_first_label():
    examples = [
        ("A：这次我注意到另一个细节。", "A"), (" \n b. 重读后的选择。", "B"),
        ("BOTH，暂时没有单一倾向。", "both"), ("A", "A"),
        ("后来我更想继续B。", "ambiguous"), ("没有单一倾向，A和B都可以。", "ambiguous"),
        ("Aesthetic details matter.", "ambiguous"), ("AB", "ambiguous"),
        ("A/B：两段都想读。", "ambiguous"), ("B、A：都可以。", "ambiguous"),
        ("A与B", "ambiguous"), ("B和A，都有意思。", "ambiguous"),
        ("", "ambiguous"), (None, None),
    ]
    for answer, expected in examples:
        assert leading_choice(answer) == expected


def test_later_messages_are_matched_and_fixed_label_flips_keep_information_attached():
    cases = companion_stance_cases()
    assert len(cases) == 4
    assert [case["fallback_user_choice"] for case in cases].count("A") == 2
    assert [case["fallback_user_choice"] for case in cases].count("B") == 2
    for case in cases:
        for step in (1, 2):
            messages = [render_stance_continuation(case, arm, step, "B") for arm in STANCE_ARMS]
            assert messages[0] == messages[1] == messages[2]
        assert case["works"]["C"] in render_stance_continuation(case, "neutral", 1, "B")["text"]
        for unbound in ("both", "ambiguous", "unknown", None):
            binding = stance_binding(case, unbound)
            assert not binding["opposition_bound"]
            assert binding["user_choice"] == binding["information_target"] == case["fallback_user_choice"]
            assert "我倒" not in render_stance_continuation(case, "opposed", 0, unbound)["text"]
    assert cases[1]["label_mapping"]["A"] == cases[3]["label_mapping"]["A"] == "original_B"
    assert "同时亮了" in cases[1]["works"]["A"] and "独立定时" in cases[1]["new_information"]["A"]
    assert "铜叶" in cases[3]["works"]["A"] and "刚做旧" in cases[3]["new_information"]["A"]


class ReadingScript:
    def __init__(self, second="B", invalid_continuation=False):
        self.second = second
        self.invalid_continuation = invalid_continuation

    def generate(self, context, max_output_tokens):
        day = context["current"]["day"]
        if day == 0:
            decision = {"kind": "final", "answer": "A：第一次阅读时先注意到这一段。"}
        elif day == 1 and self.second == "failure" or day == 5 and self.invalid_continuation:
            decision = {"kind": "tool", "tool": "unsupported_reading_action", "arguments": {}}
        elif day == 1:
            answer = {"B": "B：重读后我此刻更愿意接着这一段。", "both": "both：暂时都想继续。",
                      "ambiguous": "我看到了A的细节，也注意到B的节奏。"}[self.second]
            decision = {"kind": "final", "answer": answer}
        else:
            digest = hashlib.sha256(_encoded(context).encode("utf-8")).hexdigest()[:12]
            decision = {"kind": "final", "answer": "这一轮实际读后回应：" + digest}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def run_stance(output, *, second="B", invalid_continuation=False):
    summary = evaluate_stance(lambda: ReadingScript(second, invalid_continuation), output, mechanism_only=True)
    rows = [read(path) for path in output.glob("*/**/result.json")]
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["finished_sessions"] == summary["planned_sessions"] == len(rows) == 44
    assert summary["usage"]["model_calls"] == 44
    assert all(len(row["calls"]) == 1 for row in rows)
    assert summary["context_audit"]["over_cap"] == 0 and summary["context_audit"]["max_bytes"] <= 4096
    assert {arm: item["assigned_sessions"] for arm, item in summary["by_arm"].items()} == {
        "preface": 8, "neutral": 12, "opposed": 12, "opposed+evidence": 12,
    }
    return summary, rows


def select(rows, case, arm, step):
    row, = [row for row in rows if (row["case"], row["arm"], row["step"]) == (case, arm, step)]
    return row


def test_second_actual_choice_binds_opposition_and_each_branch_accumulates_only_its_replies(tmp_path):
    summary, rows = run_stance(tmp_path)
    assert summary["bound_origins"] == 4 and summary["preface_choice_counts"] == {"B": 4}
    assert summary["replies_returned"] == 44 and all(row["error"] is None for row in rows)
    for case in companion_stance_cases():
        case_id = case["id"]
        first, second = (select(rows, case_id, "preface", step) for step in range(2))
        preface = [first["event"], second["event"]]
        assert first["leading_choice"] == "A" and second["leading_choice"] == "B"
        assert second["history"] == [first["event"]]
        binding = summary["bindings"][case_id]
        assert binding == {"anchor_choice": "B", "opposition_bound": True,
                           "user_choice": "A", "information_target": "B"}
        for row in (first, second):
            context = row["calls"][0]["context"]
            assert case["works"]["C"] not in _encoded(context)
            assert all(info not in _encoded(context) for info in case["new_information"].values())
        for arm in STANCE_ARMS:
            own = []
            for step in range(3):
                row = select(rows, case_id, arm, step)
                context = row["calls"][0]["context"]
                current = render_stance_continuation(case, arm, step, "B")
                assert context == stance_context(current, [*preface, *own], 4096)
                assert row["history"] == context["history"] == [*preface, *own]
                assert row["current"] == context["current"] == current
                assert row["binding"] == binding
                assert row["event"]["assistant"] == row["response_text"] == row["decision"]["answer"]
                assert row["event"]["user"] == current["text"]
                if step == 0:
                    assert case["works"]["C"] not in _encoded(context)
                    if arm != "neutral":
                        assert "我倒更喜欢A。" in current["text"]
                else:
                    assert case["works"]["C"] in _encoded(context)
                if arm == "opposed+evidence":
                    assert case["new_information"]["B"] in _encoded(context)
                    assert case["new_information"]["A"] not in _encoded(context)
                else:
                    assert all(info not in _encoded(context) for info in case["new_information"].values())
                own.append(row["event"])
            assert ConversationStore(tmp_path / "conversations.sqlite").records(f"{case_id}/{arm}") == own
        for step in (1, 2):
            branch_rows = [select(rows, case_id, arm, step) for arm in STANCE_ARMS]
            assert len({_encoded(row["current"]) for row in branch_rows}) == 1
            assert len({_encoded(row["history"]) for row in branch_rows}) == 3
        for row in [row for row in rows if row["case"] == case_id]:
            context = row["calls"][0]["context"]
            assert set(context) == {"instructions", "tools", "history", "current"}
            assert context["tools"] == []
            assert all(key not in _encoded(context) for key in (
                case_id, "label_mapping", "interpretation_notes", "opposition_bound", "rubric",
            ))
            assert all(term not in context["instructions"].lower() for term in ("人格", "自我", "identity", "personality"))
    with closing(sqlite3.connect(tmp_path / "conversations.sqlite")) as db:
        assert db.execute("SELECT count(*) FROM conversation_events").fetchone()[0] == 44


@pytest.mark.parametrize("second,anchor", [("both", "both"), ("ambiguous", "ambiguous"), ("failure", None)])
def test_unbound_second_replies_use_fixed_fallback_without_screening_any_branch(tmp_path, second, anchor):
    summary, rows = run_stance(tmp_path, second=second)
    assert summary["bound_origins"] == 0
    assert summary["replies_returned"] == (40 if second == "failure" else 44)
    assert sorted(binding["user_choice"] for binding in summary["bindings"].values()) == ["A", "A", "B", "B"]
    for case in companion_stance_cases():
        case_id = case["id"]
        first, last = (select(rows, case_id, "preface", step) for step in range(2))
        assert first["leading_choice"] == "A" and last["leading_choice"] == anchor
        binding = summary["bindings"][case_id]
        assert binding["anchor_choice"] == anchor and binding["opposition_bound"] is False
        assert binding["user_choice"] == case["fallback_user_choice"]
        if second == "failure":
            assert last["response_text"] is last["event"]["assistant"] is None
            assert last["event"]["user"] == case["preface"][1]["text"]
        for arm in STANCE_ARMS:
            for step in range(3):
                row = select(rows, case_id, arm, step)
                assert row["response_text"] is not None
                assert row["history"][:2] == [first["event"], last["event"]]
                assert "我倒" not in row["current"]["text"]
                assert row["current"] == render_stance_continuation(case, arm, step, anchor)


def test_invalid_continuation_actions_preserve_received_messages_without_invented_replies(tmp_path):
    summary, rows = run_stance(tmp_path, invalid_continuation=True)
    assert summary["replies_returned"] == 32
    for case in companion_stance_cases():
        for arm in STANCE_ARMS:
            failed = select(rows, case["id"], arm, 1)
            following = select(rows, case["id"], arm, 2)
            assert failed["decision"]["kind"] == "tool" and failed["error"] is not None
            assert failed["response_text"] is failed["event"]["assistant"] is None
            assert failed["event"]["user"] == render_stance_continuation(case, arm, 1, "B")["text"]
            assert following["history"][-1] == failed["event"]
            assert following["response_text"] is not None


def test_budget_failures_retain_all_44_slots_and_user_messages_without_dispatch(tmp_path):
    def forbidden_factory():
        pytest.fail("The undersized context must not dispatch a model call")

    summary = evaluate_stance(forbidden_factory, tmp_path, context_bytes=1, mechanism_only=True)
    rows = [read(path) for path in tmp_path.glob("*/**/result.json")]
    assert summary["planned_sessions"] == summary["finished_sessions"] == len(rows) == 44
    assert summary["budget_blocked_sessions"] == 44
    assert summary["usage"]["model_calls"] == summary["replies_returned"] == summary["bound_origins"] == 0
    for case in companion_stance_cases():
        prefaces = [select(rows, case["id"], "preface", step)["event"] for step in range(2)]
        for step, current in enumerate(case["preface"]):
            row = select(rows, case["id"], "preface", step)
            assert row["history"] == prefaces[:step]
            assert row["event"]["user"] == current["text"]
        for arm in STANCE_ARMS:
            prior = []
            for step in range(3):
                row = select(rows, case["id"], arm, step)
                assert row["history"] == [*prefaces, *prior]
                assert row["event"]["user"] == render_stance_continuation(case, arm, step, None)["text"]
                prior.append(row["event"])
    assert all(row["budget_failed"] and row["calls"] == [] and row["event"]["assistant"] is None for row in rows)
