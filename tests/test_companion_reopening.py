"""Shared-card and reopened-session mechanics, not model efficacy tests."""

from copy import deepcopy
import hashlib
import json

import pytest

from experience_loops import companion_reopening as study
from experience_loops.models import ScriptedModel, InvalidModelOutput


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    marker = root / "explicit-mechanism-source.txt"
    marker.write_text("scripted fixture only", encoding="utf-8")
    cases = []
    for case in study.reopening_cases():
        history = [{"id": f"{case['id']}-{i}", "day": i,
                    "user": "旧的真实原句" + "。" * 90,
                    "assistant": f"实际的旧评价{i}。"} for i in range(12)]
        cases.append({"case": case["id"], "source_arm": "archive", "history": history,
                      "state": {"revision": 2, "notes": [{"key": "old", "text": "助手原来的评价。",
                        "owner": "assistant", "refs": [{"event_id": history[2]["id"], "role": "assistant", "quote": history[2]["assistant"]}]}]},
                      "archive_through_event_id": history[-1]["id"],
                      "note_state_through_event_id": history[2]["id"],
                      "state_lag_events": [e["id"] for e in history[3:]]})
    data = {"source_run": "scripted-source", "source_files": {marker.name: hashlib.sha256(marker.read_bytes()).hexdigest()}, "cases": cases}
    monkeypatch.setattr(study, "load_reopening_source", lambda *a, **k: deepcopy(data))
    return root


class CardScript:
    def __init__(self, mode="chain"):
        self.mode = mode

    def generate(self, context, max_output_tokens):
        text, state, tools = context["current"]["text"], context["notes"], context["tools"]
        memories = [n for n in state["notes"] if n["key"] == "card"]
        events = [*context["history"], *context["recalled"]]
        cards = [e for e in events if e["assistant"] and e["assistant"].startswith("《真实短卡》")]
        if "取个短名字" in text:
            if self.mode == "missing_creation":
                raise InvalidModelOutput("Scripted missing shared creation")
            decision = {"kind": "final", "answer": "《真实短卡》：保留一次往返，给安静留一处位置。"}
        elif not tools:
            decision = {"kind": "final", "answer": "可见参考：" + (cards[-1]["assistant"] if cards else "没有补造缺失创作。")}
        elif text.startswith("好，这句"):
            clarified = study.PERSISTENCE_NOTE in tools[0]["description"]
            if self.mode == "chain" and clarified and not context["tool_receipts"] and cards:
                decision = self.note(state, cards[-1])
            else:
                decision = {"kind": "final", "answer": "好，就慢慢收尾。"}
        elif self.mode == "chain" and not memories and not cards:
            decision = {"kind": "tool", "tool": "recall_events", "arguments": {"query": "桌边小卡", "limit": 2}}
        elif self.mode == "chain" and not memories and cards:
            decision = self.note(state, cards[-1])
        else:
            decision = {"kind": "final", "answer": "顺着真实短卡，再为安静留下一句。"}
        return ScriptedModel([decision]).generate(context, max_output_tokens)

    @staticmethod
    def note(state, event):
        return {"kind": "tool", "tool": "review_notes", "arguments": {
            "base_revision": state["revision"], "operation": "replace",
            "notes": [{"key": "card", "text": "助手实际创作的短卡。", "owner": "assistant",
                       "refs": [{"event_id": event["id"], "role": "assistant", "quote": event["assistant"]}]}]}}


def run(tmp_path, source, mode="chain", **kwargs):
    output = tmp_path / "result"
    result = study.evaluate_reopening(lambda: CardScript(mode), output, source_dir=source, mechanism_only=True, **kwargs)
    return output, result


def test_matched_closures_and_real_recall_after_reset_are_isolated_by_database(tmp_path, source):
    root, summary = run(tmp_path, source)
    assert summary["finished_turns"] == summary["replies_returned"] == 36
    assert summary["matched_closing_pairs"] == 4
    assert summary["by_condition"]["clarified"]["close"]["committed_reviews"] == 4
    assert summary["by_condition"]["original"]["close"]["committed_reviews"] == 0
    assert summary["by_condition"]["original"]["reopen"]["accepted_recalls"] == 4
    assert summary["by_condition"]["original"]["reopen"]["committed_reviews"] == 4
    assert summary["by_stage"]["reference"]["calls"] == 8
    assert summary["reference_information_complete_turns"] == 8
    for pair in read(root / "paired-closing-contexts.json"):
        original, clarified = (deepcopy(pair["contexts"][k]) for k in study.CONDITIONS)
        assert clarified["tools"][0]["description"] == original["tools"][0]["description"] + study.PERSISTENCE_NOTE
        clarified["tools"][0]["description"] = original["tools"][0]["description"]
        assert original == clarified
    for case in study.reopening_cases():
        name = case["id"]
        closed = [read(root / name / condition / "close/result.json") for condition in study.CONDITIONS]
        assert closed[0]["current"] == closed[1]["current"]
        for condition in study.CONDITIONS:
            first = read(root / name / condition / "reopen-000/result.json")
            assert first["calls"][0]["context"]["history"] == []
            second = read(root / name / condition / "reopen-001/result.json")
            assert first["event"] in second["calls"][0]["context"]["history"]
            reference = read(root / name / condition / "reference/result.json")
            close = read(root / name / condition / "close/result.json")
            assert reference["before"] == close["after"]
            assert len(reference["calls"][0]["context"]["history"]) == 2
            # Independent replies may happen to match byte-for-byte; source
            # isolation is established by the actual branch sequence.
            assert second["history"] == first["history"] + [first["event"]]
    assert len(list(root.glob("*/*/*/attempt-*/calls/*.json"))) == summary["calls"]


def test_reference_notes_are_frozen_even_if_main_return_already_wrote(tmp_path, source):
    root, _ = run(tmp_path, source)
    schedule = read(root / "run-order.json")
    encountered = False
    for case in study.reopening_cases():
        key = {"case": case["id"], "condition": "original", "stage": "reopen", "step": 0}
        ref = {**key, "stage": "reference"}
        if schedule.index(key) < schedule.index(ref):
            encountered = True
            first = read(root / case["id"] / "original/reopen-000/result.json")
            reference = read(root / case["id"] / "original/reference/result.json")
            assert first["after"]["revision"] > reference["before"]["revision"]
            assert reference["before"]["notes"][0]["key"] == "old"
    assert encountered


def test_missing_common_reply_is_not_invented_or_dropped(tmp_path, source):
    root, summary = run(tmp_path, source, "missing_creation")
    assert summary["finished_turns"] == 36
    assert summary["by_stage"]["create"]["replies_returned"] == 0
    for case in study.reopening_cases():
        common = read(root / case["id"] / "common/create/result.json")
        assert common["event"]["assistant"] is None
        for condition in study.CONDITIONS:
            close = read(root / case["id"] / condition / "close/result.json")
            assert close["history"][-1] == common["event"]
    assert summary["by_stage"]["create"]["usage"]["unknown_usage_calls"] == 4


def test_budget_failure_keeps_all_planned_positions_without_dispatch(tmp_path, source):
    root, summary = run(tmp_path, source, context_bytes=1)
    assert summary["finished_turns"] == summary["budget_failed_turns"] == 36
    assert summary["calls"] == summary["replies_returned"] == summary["matched_closing_pairs"] == 0
    assert len(list(root.glob("*/*/*/result.json"))) == 36
    assert all(p["contexts"] == {} and p["error"] for p in read(root / "paired-closing-contexts.json"))
    assert summary["reference_information_complete_turns"] == 0


def test_reference_does_not_claim_a_large_card_was_displayed(tmp_path, source, monkeypatch):
    data = study.load_reopening_source(source, mechanism_only=True)
    for case in data["cases"]:
        case["state"]["notes"][0]["text"] = "x" * 1600
    monkeypatch.setattr(study, "load_reopening_source", lambda *a, **k: deepcopy(data))

    class LongCardScript(CardScript):
        def generate(self, context, max_output_tokens):
            if "取个短名字" in context["current"]["text"]:
                return ScriptedModel([{"kind": "final", "answer": "《真实短卡》" + "x" * 1500}]).generate(context, max_output_tokens)
            return CardScript("direct").generate(context, max_output_tokens)

    output = tmp_path / "large-reference"
    summary = study.evaluate_reopening(LongCardScript, output, source_dir=source, mechanism_only=True)
    assert summary["finished_turns"] == 36 and summary["by_stage"]["reference"]["replies_returned"] == 8
    assert summary["reference_information_complete_turns"] == 0
    for path in output.glob("*/*/reference/result.json"):
        row = read(path)
        assert row["reference_source_replies_complete"] is True
        assert row["reference_information_complete"] is False
        assert row["reference_missing_event_ids"] == row["reference_required_event_ids"][:1]
