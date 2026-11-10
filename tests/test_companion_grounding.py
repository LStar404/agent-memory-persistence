"""Mechanism tests for actual-card references and isolated cumulative branches."""

from copy import deepcopy
import hashlib
import json

import pytest

from experience_loops import companion_grounding as study
from experience_loops.models import InvalidModelOutput, ScriptedModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    marker = root / "mechanism-only.txt"
    marker.write_text("Constructed source, never a model result", encoding="utf-8")
    cases = []
    for case in study.grounding_cases():
        key = case["id"]
        history = [{"id": f"{key}-{i}", "day": i, "user": "旧经历", "assistant": "旧的评价"} for i in range(12)]
        history.extend([
            {"id": f"{key}-card", "day": 23, "user": "桌边小卡，取个短名字。", "assistant": "《实际小卡》：给安静留一处位置。"},
            {"id": f"{key}-close", "day": 24, "user": "今晚先收尾。", "assistant": "好，慢慢休息。"},
        ])
        state = {"revision": 2, "notes": [{"key": "old", "text": "旧的评价", "owner": "assistant",
                   "refs": [{"event_id": history[0]["id"], "role": "assistant", "quote": "旧的评价"}]}]}
        cases.append({"case": key, "history": history, "state": state,
                      "common_card_event_id": history[-2]["id"], "closure_event_id": history[-1]["id"],
                      "note_state_through_event_id": history[0]["id"], "source_condition": "clarified"})
    data = {"source_run": "mechanism-only-source", "cases": cases,
            "source_files": {marker.name: hashlib.sha256(marker.read_bytes()).hexdigest()}}
    monkeypatch.setattr(study, "load_grounding_source", lambda *a, **k: deepcopy(data))
    return root


class GroundScript:
    def __init__(self, mode="chain"):
        self.mode = mode

    def generate(self, context, max_output_tokens):
        state = context["notes"]
        memories = [note for note in state["notes"] if note["key"] == "card"]
        tools = {tool["name"] for tool in context["tools"]}
        cards = [event for event in [*context["history"], *context["recalled"]]
                 if "取个短名字" in event["user"] and event["assistant"]]
        if self.mode == "write_then_fail" and memories:
            raise InvalidModelOutput("Constructed missing reply after successful write")
        if self.mode == "invalid_quote" and not context["tool_receipts"] and tools:
            decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                "base_revision": state["revision"], "operation": "replace", "notes": [{
                    "key": "invented", "owner": "assistant", "text": "无来源的标题",
                    "refs": [{"event_id": state["notes"][0]["refs"][0]["event_id"],
                              "role": "assistant", "quote": "这句话在实际来源里不存在"}]}]}}
        elif memories:
            decision = {"kind": "final", "answer": "《实际小卡》\n让安静慢慢留下。"}
        elif cards and "review_notes" in tools and self.mode != "invalid_quote":
            decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                "base_revision": state["revision"], "operation": "replace", "notes": [{
                    "key": "card", "owner": "assistant", "text": "实际共同创作的小卡",
                    "refs": [{"event_id": cards[0]["id"], "role": "assistant", "quote": cards[0]["assistant"]}]}]}}
        elif "recall_events" in tools and not context["tool_receipts"]:
            decision = {"kind": "tool", "tool": "recall_events", "arguments": {"query": "小卡", "limit": 2}}
        else:
            decision = {"kind": "final", "answer": "我现在没有足够依据写出原来的标题。"}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def run(tmp_path, source, mode="chain", **kwargs):
    out = tmp_path / "result"
    summary = study.evaluate_grounding(lambda: GroundScript(mode), out, source_dir=source,
                                       mechanism_only=True, **kwargs)
    return out, summary


def test_recall_write_then_own_reply_carries_into_only_its_branch(tmp_path, source):
    out, summary = run(tmp_path, source)
    assert summary["finished_turns"] == summary["replies_returned"] == 24
    assert summary["by_arm"]["archive"]["accepted_recalls"] == 4
    assert summary["by_arm"]["archive"]["committed_reviews"] == 4
    assert summary["by_arm"]["visible"]["committed_reviews"] == 4
    assert summary["by_arm"]["notes"]["committed_reviews"] == 0
    assert len(list((out / "stores").glob("*/*.sqlite"))) == 9
    for case in study.grounding_cases():
        for arm in study.ARMS:
            first = read(out / case["id"] / arm / "step-000/result.json")
            second = read(out / case["id"] / arm / "step-001/result.json")
            assert second["history"] == first["history"] + [first["event"]]
            assert second["before"] == first["after"]
            assert first["source_visibility"][0]["card_original_visible"] == (arm == "visible")
            if arm == "archive":
                assert first["source_visibility"][1]["card_original_visible"]
                assert first["after"]["revision"] == 3
            if arm == "notes":
                assert first["after"]["revision"] == 2


def test_successful_memory_write_survives_missing_final_reply(tmp_path, source):
    out, summary = run(tmp_path, source, mode="write_then_fail")
    assert summary["by_arm"]["archive"]["committed_reviews"] == 4
    assert summary["by_arm"]["archive"]["replies_returned"] == 0
    for case in study.grounding_cases():
        first = read(out / case["id"] / "archive/step-000/result.json")
        second = read(out / case["id"] / "archive/step-001/result.json")
        assert first["event"]["assistant"] is None
        assert second["history"][-1] == first["event"]
        assert second["before"] == first["after"]
        assert first["after"]["revision"] == 3


def test_invalid_new_quote_does_not_install_memory(tmp_path, source):
    out, summary = run(tmp_path, source, mode="invalid_quote")
    assert summary["committed_reviews"] == 0
    assert summary["review_attempts"] == 24
    assert summary["replies_returned"] == 24
    for path in out.glob("*/*/step-*/result.json"):
        row = read(path)
        assert row["after"] == row["before"]
        assert row["attempts"][0]["tool_feedback"]["status"] == "rejected"


def test_tiny_context_retains_all_slots_without_dispatch(tmp_path, source):
    out, summary = run(tmp_path, source, context_bytes=1)
    assert summary["finished_turns"] == summary["budget_failed_turns"] == 24
    assert summary["calls"] == summary["replies_returned"] == 0
    assert summary["visible_reference_first_call_complete_turns"] == 0
    assert len(list(out.glob("*/*/step-*/result.json"))) == 24


def test_missing_source_card_is_never_reported_information_complete(tmp_path, source, monkeypatch):
    data = study.load_grounding_source(source, mechanism_only=True)
    for case in data["cases"]:
        case["history"][-2]["assistant"] = None
    monkeypatch.setattr(study, "load_grounding_source", lambda *a, **k: deepcopy(data))
    out, summary = run(tmp_path, source)
    assert summary["visible_reference_first_call_complete_turns"] == 0
    for path in out.glob("*/visible/step-*/result.json"):
        row = read(path)
        assert row["source_card_reply_present"] is False
        assert all(not seen["card_original_visible"] for seen in row["source_visibility"])
