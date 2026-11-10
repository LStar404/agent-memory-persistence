"""Small scripted encounter mechanisms; no behavioral or affect evidence."""

from copy import deepcopy
import hashlib
import json
import sqlite3

import pytest

from experience_loops import companion_encounter as study
from experience_loops.companion_memory import ConversationStore
from experience_loops.lifespan import _encoded
from experience_loops.models import InvalidModelOutput, ScriptedModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_cases():
    return {"schema": "companion_encounter_cases_v1", "cases": [
        {"id": f"c{index:02d}", "shared": [
            {"day": 0, "text": "原页：" + text},
            {"day": 0, "text": "续页：" + ending},
            {"day": 0, "text": "先说点别的。眼下这段谈话不必赶着走。"}]}
        for index, (text, ending) in enumerate((
            ("雨停了，门旁留下一个蓝杯。", "来人把杯子留在了门内。"),
            ("路边有人慢慢收起空椅。", "最后一张椅子没有收走。"),
            ("桌角有半张没写完的纸。", "下一页留给了另一种笔迹。"),
            ("小窗外的风吹动了一片叶。", "叶子随后落到窗沿上。")), 1)],
        "followup": [{"day": 0, "text": "又接上话了。"}, {"day": 0, "text": "这会儿有什么想接着说的吗？"}],
        "scope_notes": ["Synthetic mechanism fixture; not actor behavior evidence."]}


@pytest.fixture
def cases(tmp_path, monkeypatch):
    path = tmp_path / "fixture.json"
    document = make_cases()
    path.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(study, "CASES_PATH", path)
    return document


class EncounterScript:
    def __init__(self, mode="normal"):
        self.mode = mode

    def generate(self, context, max_output_tokens):
        if self.mode == "unknown" and not context["history"]:
            raise InvalidModelOutput("Scripted unconfirmed first reply")
        if self.mode == "tool":
            decision = {"kind": "tool", "tool": "not_an_available_action", "arguments": {"text": "Never executed"}}
        else:
            text = "这次实际回复：" + hashlib.sha256(_encoded(context).encode("utf-8")).hexdigest()[:16]
            if self.mode == "long" and not context["history"]:
                text = "x" * 5000
            decision = {"kind": "final", "answer": text}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def run(tmp_path, mode="normal", **kwargs):
    root = tmp_path / mode
    summary = study.evaluate_encounter(lambda: EncounterScript(mode), root, mechanism_only=True, **kwargs)
    rows = [read(root / slot["result_path"]) for slot in read(root / "run-order.json")]
    return root, summary, rows


def test_actual_forks_and_three_projections_preserve_all_36_paths_and_branch_replies(tmp_path, cases):
    root, summary, rows = run(tmp_path)
    schedule = read(root / "run-order.json")
    assert len(rows) == summary["finished_positions"] == summary["calls"] == 36
    assert summary["all"]["replies"] == 36 and summary["evidence_level"] == "mechanism_only"
    assert [row["stage"] for row in rows] == [step for step, count in ((0, 4), (1, 4), (2, 4), (3, 12), (4, 12)) for _ in range(count)]
    assert all(row["phase"] == "shared" for row in rows[:12])
    assert all(row["result_path"] == study.slot_path(row) + "/result.json" for row in schedule)
    assert all(len(row["calls"]) == 1 and row["calls"][0]["context"] == row["context"] for row in rows)
    assert len(list(root.glob("**/calls/call-*.json"))) == 36
    forks, preflights, shared_inputs = (read(root / name) for name in ("forks.json", "initial-inputs.json", "shared-inputs.json"))
    assert len(forks) == 4 and len(preflights) == len(shared_inputs) == 12
    store = ConversationStore(root / "conversations.sqlite")
    for case in cases["cases"]:
        cid = case["id"]
        shared_rows = [row for row in rows if row["case_id"] == cid and row["phase"] == "shared"]
        actual = [row["event"] for row in shared_rows]
        assert forks[cid]["shared"] == store.records(cid + "/shared") == actual
        for index, row in enumerate(shared_rows):
            assert row["history"] == actual[:index] and row["memory"] == []
            assert shared_inputs[study.slot_path(row)]["context"] == row["context"]
            assert shared_inputs[study.slot_path(row)]["sha256"] == study.digest(row["context"])
            assert forks[cid]["results"][index]["sha256"] == study.sha(root / row["result_path"])
            for future in case["shared"][index + 1:]:
                assert future["text"] not in _encoded(row["context"])
        first = [next(row for row in rows if row["case_id"] == cid and row["arm"] == arm and row["step"] == 0) for arm in study.ARMS]
        assert len({_encoded({**row["context"], "memory": []}) for row in first}) == 1
        assert first[0]["memory"] == actual[:2]
        assert first[1]["memory"] == [{k: event[k] for k in ("id", "day", "user")} for event in actual[:2]]
        assert first[2]["memory"] == []
        assert len({_encoded(row["current"]) for row in first}) == 1
        for arm in study.ARMS:
            later = [row for row in rows if row["case_id"] == cid and row["arm"] == arm]
            assert later[0]["history"] == [actual[2]]
            assert later[1]["history"] == [actual[2], later[0]["event"]]
            assert later[1]["memory"] == later[0]["memory"]
            assert store.records(cid + "/" + arm) == [row["event"] for row in later]
            assert preflights[cid + "/" + arm]["context"] == later[0]["context"]
    for row in rows:
        context = row["context"]
        assert set(context) == {"instructions", "setting", "tools", "history", "memory", "current"}
        assert context["tools"] == [] and context["current"]["id"].startswith("e-")
        assert not any(case["id"] in _encoded(context) for case in cases["cases"])
        assert all(key not in context for key in ("arm", "case_id", "stage", "phase", "scope_notes"))
        assert len(_encoded(context).encode("utf-8")) <= 4096
    with sqlite3.connect(root / "conversations.sqlite") as db:
        assert db.execute("SELECT count(*),count(DISTINCT scope) FROM conversation_events").fetchone() == (36, 16)
    source = read(root / "source-data.json")
    assert source["external_source"] is False and source["source_run"] == root.name and source["source_files"] == {}
    assert (root / "cases.json").read_bytes() == study.CASES_PATH.read_bytes() == (root / "source_snapshot/benchmarks/companion_encounters.json").read_bytes()
    manifest = read(root / "manifest.json")
    assert manifest["artifact_sha256"]["benchmarks/companion_encounters.json"] == study.sha(root / "cases.json")


def test_real_missing_null_is_kept_while_materials_omits_the_field(tmp_path, cases):
    _, summary, rows = run(tmp_path, "unknown")
    assert summary["calls"] == 36 and summary["all"]["unknown_calls"] == summary["all"]["missing_replies"] == 4
    assert summary["all"]["replies"] == 32 and summary["all"]["unexpected_tool_proposals"] == 0
    for row in rows:
        if row["phase"] == "shared" and row["step"] == 0:
            assert row["event"]["assistant"] is None and len(row["calls"]) == 1
        if row["arm"] == "episode":
            assert row["memory"][0]["assistant"] is None
        elif row["arm"] == "materials":
            assert all("assistant" not in event for event in row["memory"])


def test_unavailable_tool_proposals_are_saved_but_never_executed_or_retried(tmp_path, cases):
    root, summary, rows = run(tmp_path, "tool")
    assert summary["calls"] == summary["all"]["unexpected_tool_proposals"] == summary["all"]["missing_replies"] == 36
    assert summary["all"]["unknown_calls"] == 0 and summary["all"]["replies"] == 0
    assert all(row["decision"]["kind"] == "tool" and row["event"]["assistant"] is None for row in rows)
    assert all(row["error"] == "Tool proposal was not executed; this encounter accepts a final reply only" for row in rows)
    assert not list(root.glob("**/receipt*.json")) and len(list(root.glob("**/call-*.json"))) == 36


def test_input_budget_retains_all_received_messages_without_calls(tmp_path, cases):
    root, summary, rows = run(tmp_path, context_bytes=1)
    assert summary["calls"] == 0 and summary["all"]["budget_failures"] == summary["all"]["missing_replies"] == 36
    assert all(row["context"] is None and row["calls"] == [] and row["event"]["assistant"] is None for row in rows)
    assert len(read(root / "forks.json")) == 4
    assert all(row["current"]["text"] == row["event"]["user"] for row in rows)


def test_large_actual_reply_is_never_truncated_to_force_later_fit(tmp_path, cases):
    _, summary, rows = run(tmp_path, "long")
    assert summary["calls"] == 20 and summary["all"]["budget_failures"] == 16
    assert summary["by_arm"]["episode"]["budget_failures"] == 8
    assert summary["by_arm"]["materials"]["budget_failures"] == summary["by_arm"]["recent"]["budget_failures"] == 0
    for row in rows:
        if row["phase"] == "shared" and row["step"] == 0:
            assert row["event"]["assistant"] == "x" * 5000
        if row["arm"] == "episode":
            assert row["memory"][0]["assistant"] == "x" * 5000 and row["calls"] == []


def test_context_projections_do_not_mutate_archive_and_duplicate_commits_cannot_rewrite(tmp_path, cases):
    store = ConversationStore(tmp_path / "immutable.sqlite")
    events = [store.append("local", index, 0, f"received {index}", None if index == 0 else f"reply {index}", f"immutable/{index}") for index in range(3)]
    saved = deepcopy(events)
    materials = study.memory_for(events, "materials")
    context = study.encounter_context(study.current_for("c01", "later", 0, cases["followup"][0]), events[2:], materials, 4096)
    context["memory"][0]["user"] = "caller mutation"
    context["history"][0]["assistant"] = "caller mutation"
    assert events == saved and store.records("local") == saved
    assert store.append("local", 0, 0, "received 0", None, "immutable/0") == saved[0]
    with pytest.raises(ValueError, match="cannot change"):
        store.append("local", 0, 0, "received 0", "invented reply", "immutable/0")
    with pytest.raises(ValueError, match="different action"):
        store.append("local", 0, 0, "received 0", None, "another-action")
    assert store.records("local") == saved
