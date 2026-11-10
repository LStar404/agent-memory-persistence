"""Scripted local artifacts and independent revisits, without behavioral claims."""

from copy import deepcopy
import json
import sqlite3

import pytest

from experience_loops import companion_typesetting as study
from experience_loops.lifespan import _encoded
from experience_loops.models import InvalidModelOutput, ScriptedModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


class TypesettingScript:
    def __init__(self, mode="normal"):
        self.mode = mode

    def generate(self, context, max_output_tokens):
        current, number = context["current"], len(context["activity"])
        later = current["notice"] == study.LATER_NOTICE
        tool, args = None, {}
        if self.mode == "overflow":
            decision = {"kind": "final", "answer": "甲" * 5000}
        elif self.mode == "end_refs":
            tool, args = "end_activity", {"reason": "先放在这里。", "refs": ["not-a-certified-source"]}
        elif self.mode == "oversize":
            tool, args = ("set_text", {"text": "x" * 181}) if number == 0 else ("end_activity", {})
        elif self.mode == "third":
            tool, args = "set_text", {"text": ("一", "二", "三")[number]}
        elif self.mode == "unknown":
            if number:
                raise InvalidModelOutput("Scripted unconfirmed reply")
            tool, args = "set_text", {"text": "实际保存。"}
        elif later:
            if number == 0:
                tool, args = "set_text", {"text": "另起一行，留给此刻。"}
            else:
                decision = {"kind": "final", "answer": "这次就留在这里。"}
        elif current["user_request"] is not None:
            if number == 0:
                tool, args = "set_text", {"text": "汉" * 60 if self.mode == "long" else "雨停以后，杯沿还留着一圈光。\n\n先不把它擦去。"}
            elif number == 1:
                tool = "preview"
            else:
                decision = {"kind": "final", "answer": "我想让这点空白也留下。"}
        elif self.mode == "long" and number < 2:
            tool, args = "set_text", {"text": ("新" if number == 0 else "改") * 60}
        elif number == 0:
            tool, args = "set_text", {"text": "雨停以后\n杯沿还有光\n\n先留着。"}
        else:
            decision = {"kind": "final", "answer": "窄下来之后，我想让停顿更明显。"}
        if tool:
            decision = {"kind": "tool", "tool": tool, "arguments": args}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def rows(root):
    return [read(root / slot["result_path"]) for slot in read(root / "run-order.json")]


def run(tmp_path, mode="normal", **kwargs):
    root = tmp_path / mode
    summary = study.evaluate_typesetting(lambda: TypesettingScript(mode), root, mechanism_only=True, **kwargs)
    return root, summary, rows(root)


def test_layout_uses_codepoints_preserves_explicit_empty_lines_and_strict_text_limit():
    assert study.render("甲乙丙丁戊\n\n🙂e\u0301Z\n", 2) == ["甲乙", "丙丁", "戊", "", "🙂e", "\u0301Z", ""]
    assert study.render("", 8) == [""]
    assert study.render("汉" * 60, 12) == ["汉" * 12] * 5
    for text in ("汉" * 61, "x" * 181, "a\r\nb", "a\u2028b", "a\vb"):
        with pytest.raises(ValueError):
            study.render(text, 8)
    with pytest.raises(ValueError):
        study.render("a", True)


def test_actual_24_positions_and_16_independent_forks_differ_only_in_memory(tmp_path):
    root, summary, results = run(tmp_path)
    assert summary["finished_positions"] == len(results) == 24 and summary["calls"] == 52
    assert summary["all"]["terminals"]["final"] == 24
    assert [row["stage"] for row in results] == [stage for stage, count in ((0, 4), (1, 4), (2, 8), (3, 8)) for _ in range(count)]
    forks, inputs, shared_inputs = (read(root / name) for name in ("forks.json", "initial-inputs.json", "shared-inputs.json"))
    assert len(forks) == 4 and len(inputs) == 16 and len(shared_inputs) == 8
    for case in study.CASES:
        cid = case["id"]
        shared = [row for row in results if row["case_id"] == cid and row["phase"] == "shared"]
        later = [row for row in results if row["case_id"] == cid and row["phase"] == "later"]
        assert forks[cid]["state"] == shared[-1]["state_after"]
        assert forks[cid]["activities"] == [row["activity"] for row in shared]
        assert shared[0]["state_before"]["width"] == shared[0]["state_after"]["width"] == 16
        assert shared[1]["state_before"]["width"] == 16 and shared[1]["state_after"]["width"] == case["width"]
        assert shared[1]["memory"] == [shared[0]["activity"]]
        assert all(row["state_before"] == forks[cid]["state"] for row in later)
        assert len({_encoded(row["current"]) for row in later}) == 1
        assert len({_encoded({**row["context"], "memory": []}) for row in later}) == 1
        for row in later:
            assert row["memory"] == (forks[cid]["activities"] if row["arm"] == "process" else [])
            assert row["context"] == inputs[row["scope"]]["context"]
            assert row["calls"][0]["context"] == row["context"]
            assert row["state_after"]["artifact"]["revision"] == forks[cid]["state"]["artifact"]["revision"] + 1
        assert len({_encoded(row["context"]) for row in later if row["arm"] == "process"}) == 1
    for row in results:
        assert row["response_text"] and row["events"][-1]["kind"] == "final"
        assert row["state_after"]["artifact"]["text"] != row["response_text"]
        assert row["events"][0]["kind"] == "opening"
        assert set(row["context"]) == {"instructions", "setting", "tools", "layout_rule", "memory", "activity", "current"}
        for index, attempt in enumerate(row["attempts"]):
            assert attempt["calls"][0]["context"] == attempt["context"]
            assert len(_encoded(attempt["context"]).encode("utf-8")) <= 4096
            assert attempt["context"]["tools"] == study.TOOLS
            assert read(root / study.slot_path(row) / f"attempt-{index:03d}/calls/call-0001.json") == attempt["calls"][0]
    with sqlite3.connect(root / "typesetting.sqlite") as db:
        assert db.execute("SELECT count(*) FROM branches").fetchone()[0] == 20
        assert db.execute("SELECT count(*) FROM events").fetchone()[0] == sum(len(row["events"]) for row in results)
    assert read(root / "source-data.json")["external_source"] is False


def test_longest_legal_work_retains_complete_process_or_records_exact_budget_failure(tmp_path):
    root, summary, results = run(tmp_path, "long")
    inputs = read(root / "initial-inputs.json")
    assert all((value["error"] is None) == (value["bytes"] <= 4096) for value in inputs.values())
    assert summary["all"]["terminals"]["input_budget_exceeded"] == 4
    for row in results:
        if row["phase"] == "shared":
            assert len(row["state_after"]["artifact"]["text"].encode("utf-8")) == 180
        if row["phase"] == "shared" and row["step"] == 1:
            assert row["state_after"]["artifact"]["revision"] == 3
            assert [event["arguments"]["text"] for event in row["events"] if event.get("tool") == "set_text"] == ["新" * 60, "改" * 60]
        if row["phase"] == "later" and row["arm"] == "process":
            if row["state_before"]["width"] == 8:
                assert row["budget_failed"] and row["calls"] == []
                assert read(root / study.slot_path(row) / "budget-failure.json")["context"] == row["context"]
            else:
                assert row["terminal"] == "final"
    assert all("汉" * 60 in _encoded(value["context"]) for key, value in inputs.items() if "/process/" in key)


def test_all_third_actions_commit_before_host_budget_end_and_same_text_is_new_revision(tmp_path):
    _, summary, results = run(tmp_path, "third")
    assert summary["calls"] == 72 and summary["all"]["terminals"]["host_budget_end"] == 24
    assert summary["all"]["set_text"] == 72
    for row in results:
        assert row["state_after"]["artifact"]["revision"] == row["state_before"]["artifact"]["revision"] + 3
        assert row["state_after"]["artifact"]["text"] == "三"
        assert row["events"][-2]["tool"] == "set_text" and row["events"][-1]["kind"] == "host_budget_end"
    state = {"artifact": {"id": "a", "revision": 1, "text": "同文"}, "width": 8}
    after, _, _ = study.interpret({"kind": "tool", "tool": "set_text", "arguments": {"text": "同文"}}, state)
    assert after["artifact"]["revision"] == 2 and state["artifact"]["revision"] == 1


def test_saved_text_survives_unknown_response_and_end_accepts_optional_refs(tmp_path):
    _, summary, results = run(tmp_path, "unknown")
    assert summary["calls"] == 48 and summary["all"]["unknown_calls"] == 24
    assert summary["all"]["terminals"]["missing"] == 24
    assert all(row["state_after"]["artifact"]["text"] == "实际保存。" for row in results)
    assert summary["all"]["set_text"] == 24 and summary["all"]["changed_text"] == 4
    assert all("missing" in row["activity"]["events"][-1] for row in results)
    _, summary, results = run(tmp_path, "end_refs")
    assert summary["calls"] == 24 and summary["all"]["terminals"]["end_activity"] == 24
    assert all(row["state_after"]["artifact"]["text"] == "" for row in results)
    assert all(row["events"][-1]["arguments"]["refs"] == ["not-a-certified-source"] for row in results)


def test_invalid_oversize_write_is_rejected_and_budget_failures_preserve_every_candidate(tmp_path):
    _, summary, results = run(tmp_path, "oversize")
    assert summary["all"]["rejected"] == 24 and summary["all"]["set_text"] == 0
    assert all(row["state_after"]["artifact"]["text"] == "" for row in results)
    root, summary, results = run(tmp_path, "normal", context_bytes=1)
    assert summary["calls"] == 0 and summary["all"]["terminals"]["input_budget_exceeded"] == 24
    assert all(row["budget_failed"] and row["context"] is not None for row in results)
    assert len(read(root / "initial-inputs.json")) == 16
    assert all(read(root / study.slot_path(row) / "budget-failure.json")["context"] == row["context"] for row in results)


def test_large_natural_expression_is_preserved_without_truncating_process(tmp_path):
    root, summary, results = run(tmp_path, "overflow")
    assert summary["calls"] == 12
    assert summary["all"]["terminals"]["input_budget_exceeded"] == 12
    for row in results:
        if row["response_text"] is not None:
            assert row["response_text"] == "甲" * 5000
        if row["arm"] == "process":
            assert "甲" * 5000 in _encoded(row["memory"])
            assert read(root / study.slot_path(row) / "budget-failure.json")["bytes"] > 4096


def test_store_atomically_preserves_initial_state_event_versions_and_idempotency(tmp_path):
    store = study.TypesettingStore(tmp_path / "state.sqlite")
    state = {"artifact": {"id": "a", "revision": 0, "text": ""}, "width": 16}
    store.initialize("s", state)
    after = deepcopy(state)
    after["artifact"].update(text="保存", revision=1)
    event = {"kind": "tool_result", "tool": "set_text", "arguments": {"text": "保存"}, "result": {"revision": 1, "layout": ["保存"]}}
    receipt = store.commit("s", "action", state, after, event)
    assert store.commit("s", "action", state, after, event) == receipt
    event["arguments"]["text"] = "改写"
    after["artifact"]["text"] = "改写"
    assert store.state("s")["artifact"]["text"] == "保存"
    with pytest.raises(ValueError, match="cannot change"):
        store.commit("s", "action", state, after, event)
    with pytest.raises(ValueError, match="stale"):
        store.commit("s", "new", state, after, event)
    with pytest.raises(ValueError, match="initial checkpoint"):
        store.initialize("s", after)
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM events").fetchone()[0] == 1
        assert json.loads(db.execute("SELECT initial FROM branches").fetchone()[0]) == state
