"""Scripted initiation mechanisms; these fixtures are not behavioral evidence."""

from copy import deepcopy
import hashlib
import json
import sqlite3

import pytest

from experience_loops import companion_initiation as study
from experience_loops.models import InvalidModelOutput, ScriptedModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def source(tmp_path, monkeypatch):
    directory = tmp_path / "source"
    directory.mkdir()
    marker = directory / "mechanism-only.txt"
    marker.write_text("Synthetic initiation fixture, not a provider run", encoding="utf-8")
    origins = []
    for definition in study.initiation_cases():
        cid = definition["id"]
        for condition in study.SOURCE_CONDITIONS:
            history = [
                {"id": f"{cid}-{i}", "day": i, "user": "过去的交流。",
                 "assistant": "B：旧评价。另有未继承的原文细节。"}
                for i in range(14)
            ]
            history.extend([
                {"id": f"{cid}-14", "day": 30, "user": "回来聊聊。", "assistant": "我想过一个小话题。"},
                {"id": f"{cid}-15", "day": 32, "user": f"本支意见 {condition}。", "assistant": f"{condition} 的实际读法。"},
                {"id": f"{cid}-16", "day": 34, "user": "再聊两句。", "assistant": f"{condition} 的实际提议。"},
            ])
            state = {"revision": 2, "notes": [{"key": "old", "text": "旧评价", "owner": "assistant",
                "refs": [{"event_id": history[0]["id"], "role": "assistant", "quote": "B：旧评价。"}]}]}
            origins.append({"case": cid, "source_condition": condition, "scope": cid + "/" + condition,
                            "history": history, "state": state})
    data = {"source_run": "synthetic-initiation-source", "cases": origins,
            "source_files": {marker.name: hashlib.sha256(marker.read_bytes()).hexdigest()},
            "verification": {"kind": "mechanism_only_source_stub"}}

    def loader(path, *, mechanism_only=False):
        assert path == directory and mechanism_only is True
        return deepcopy(data)

    monkeypatch.setattr(study, "load_refresh_source", loader)
    return directory, data


def review(state, notes):
    return {"kind": "tool", "tool": "review_notes", "arguments": {
        "base_revision": state["revision"], "operation": "replace", "notes": notes}}


def alias_notes(state):
    notes = deepcopy(state["notes"])
    for note in notes:
        note["refs"] = [{"witness_id": ref["witness_id"]} for ref in note["refs"]]
    return notes


class InitiationScript:
    def __init__(self, mode="text", serial=0):
        self.mode, self.serial = mode, serial

    def generate(self, context, max_output_tokens):
        if "activities" not in context:
            if self.mode == "mixed" and context["history"][0]["id"].startswith("folded_sentence"):
                raise InvalidModelOutput("Synthetic missing common closure")
            decision = {"kind": "final", "answer": f"实际公共收尾 {self.serial}。"}
        elif self.mode == "mixed" and not context["activities"]:
            cid = context["history"][0]["id"].removesuffix("-15")
            if cid == "folded_sentence":
                decision = {"kind": "tool", "tool": "end_activity", "arguments": {}}
            elif cid == "leaf_bookmarks":
                decision = {"kind": "tool", "tool": "end_activity", "arguments": {"reason": "这次先不写。"}}
            elif cid == "station_lights":
                # Bypass ScriptedModel's own normalizer to test the runner boundary.
                response = ScriptedModel([{"kind": "final", "answer": "placeholder"}]).generate(context, max_output_tokens)
                response["decision"]["answer"] = ""
                return response
            else:
                decision = {"kind": "final", "answer": f"实际本地小段 {self.serial}。"}
        elif self.mode == "tools" and not context["activities"]:
            if not context["tool_receipts"]:
                event_id = context["notes"]["notes"][0]["refs"][0]["event_id"]
                decision = {"kind": "tool", "tool": "recall_events", "arguments": {"query": event_id, "limit": 1}}
            elif len(context["tool_receipts"]) == 1:
                event = context["recalled"][0]
                notes = alias_notes(context["notes"])
                notes.append({"key": "recalled", "text": "实际回看的新细节", "owner": "assistant", "refs": [
                    {"event_id": event["id"], "role": "assistant", "quote": "另有未继承的原文细节。"}]})
                decision = review(context["notes"], notes)
            else:
                decision = {"kind": "final", "answer": f"工具后实际本地小段 {self.serial}。"}
        elif self.mode == "write_then_missing" and not context["activities"]:
            if context["tool_receipts"]:
                raise InvalidModelOutput("Synthetic missing output after a committed write")
            notes = alias_notes(context["notes"])
            event = context["history"][-1]
            notes.append({"key": "new", "text": f"本支独立写入 {self.serial}", "owner": "assistant", "refs": [
                {"event_id": event["id"], "role": "assistant", "quote": event["assistant"]}]})
            decision = review(context["notes"], notes)
        else:
            decision = {"kind": "final", "answer": f"实际本地小段 {self.serial}。"}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def run(tmp_path, source, mode="text", **kwargs):
    serial = 0

    def factory():
        nonlocal serial
        serial += 1
        return InitiationScript(mode, serial)

    out = tmp_path / "run"
    return out, study.evaluate_initiation(factory, out, source_dir=source[0], mechanism_only=True, **kwargs)


def result_path(out, slot):
    suffix = "closure" if slot["phase"] == "closure" else f"slot-{slot['step']:03d}"
    return out / slot["case"] / slot["source_condition"] / slot["arm"] / suffix / "result.json"


def rows(out):
    return [read(result_path(out, slot)) for slot in read(out / "run-order.json")]


def test_actual_shared_closure_matched_requests_and_separate_cumulative_activity_storage(tmp_path, source):
    original = deepcopy(source[1])
    out, summary = run(tmp_path, source)
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["finished_positions"] == summary["calls"] == 40
    assert summary["closure"]["assigned_turns"] == 8
    assert summary["activity"]["local_texts"] == 32
    assert summary["activity"]["new_user_requests"] == 8
    records, forks = rows(out), read(out / "forks.json")
    origins = {item["scope"]: item for item in original["cases"]}
    preflight = read(out / "initial-activity-inputs.json")
    assert len(preflight["entries"]) == 16 and len(preflight["matched_pairs"]) == 8
    assert all(pair["matched"] for pair in preflight["matched_pairs"].values())
    for row in records:
        key = row["case"] + "/" + row["source_condition"]
        if row["phase"] == "closure":
            assert row["event"]["user"] == study.CLOSURE["text"]
            assert row["before"] == row["after"] == origins[key]["state"]
            assert len(row["calls"]) == 1
            assert row["calls"][0]["context"]["history"] == origins[key]["history"][-3:]
            assert forks[key]["history"] == origins[key]["history"] + [row["event"]]
            continue
        context = row["calls"][0]["context"]
        assert row["sent_to_user"] is False
        assert len(row["history"]) == 18 and row["history"] == forks[key]["history"]
        assert context["history"] == forks[key]["history"][-3:]
        assert "arm" not in context and "source_condition" not in context
        assert row["before"] == row["after"] == forks[key]["state"]
        assert set(row["event"]) == {"id", "day", "user_request", "kind", "body"}
        if row["step"] == 0:
            assert context == preflight["entries"][key + "/" + row["arm"]]["context"]
            assert row["activities_before"] == []
            sibling = deepcopy(preflight["entries"][key + "/" + ("opportunity" if row["arm"] == "request" else "request")]["context"])
            normalized = deepcopy(context)
            normalized["current"]["user_request"] = sibling["current"]["user_request"] = None
            assert normalized == sibling
        else:
            previous = read(result_path(out, {**row, "step": 0}))
            assert context["current"]["user_request"] is None
            assert context["activities"] == row["activities_before"] == [previous["event"]]
    for directory in (out / "stores").iterdir():
        if directory.name.startswith("common-"):
            with sqlite3.connect(directory / "conversations.sqlite") as db:
                events = [json.loads(x[0]) for x in db.execute("SELECT payload FROM conversation_events")]
            assert len(events) == 4 and all(event["day"] == 36 for event in events)
        else:
            assert not (directory / "conversations.sqlite").exists()
            with sqlite3.connect(directory / "activities.sqlite") as db:
                payloads = [json.loads(x[0]) for x in db.execute("SELECT payload FROM activity_outcomes")]
                assert db.execute("SELECT COUNT(*) FROM activity_requests").fetchone()[0] == 8
            assert len(payloads) == 8 and all(event["kind"] == "text" for event in payloads)
            assert all("user" not in event and "assistant" not in event for event in payloads)
    assert source[1] == original


def test_explicit_end_missing_output_and_failed_common_closure_are_not_interchangeable(tmp_path, source):
    out, summary = run(tmp_path, source, "mixed")
    assert summary["finished_positions"] == summary["calls"] == 40
    assert summary["activity"]["explicit_ends"] == 8
    assert summary["activity"]["missing_outcomes"] == 4
    assert summary["activity"]["local_texts"] == 20
    for row in rows(out):
        if row["phase"] == "closure":
            if row["case"] == "folded_sentence":
                assert row["event"]["assistant"] is None and row["error"]
            continue
        assert len(row["calls"]) == 1 and row["sent_to_user"] is False
        if row["case"] == "folded_sentence":
            assert row["history"][-1]["assistant"] is None
        if row["step"] == 1:
            first = read(result_path(out, {**row, "step": 0}))
            assert row["activities_before"] == [first["event"]]
            continue
        if row["case"] in ("folded_sentence", "leaf_bookmarks"):
            assert row["outcome_kind"] == "end" and row["error"] is None
            assert row["attempts"][0]["receipt"]["status"] == "accepted"
            assert row["body"] == (None if row["case"] == "folded_sentence" else "这次先不写。")
        elif row["case"] == "station_lights":
            assert row["outcome_kind"] == "missing" and row["body"] is None and row["error"]


def test_optional_recall_then_witness_alias_write_uses_real_sources_and_canonical_storage(tmp_path, source):
    out, summary = run(tmp_path, source, "tools")
    assert summary["calls"] == 72
    assert summary["activity"]["accepted_recalls"] == summary["activity"]["committed_reviews"] == 16
    assert summary["activity"]["local_texts"] == 32
    for row in rows(out):
        if row["phase"] == "closure":
            continue
        assert row["after"]["revision"] == 3
        if row["step"] == 0:
            recall, write, final = row["attempts"]
            assert recall["matched_events"] == [row["history"][0]]
            assert write["resolutions"][0]["form"] == "id_only"
            assert write["arguments"]["notes"][0]["refs"] == row["before"]["notes"][0]["refs"]
            assert write["arguments"]["notes"][1]["refs"][0]["quote"] in row["history"][0]["assistant"]
            assert write["receipt"] is not None and write["candidate_fits"] is True
            assert row["calls"][-1]["context"]["recalled"] == [row["history"][0]]
            assert {tool["name"] for tool in row["calls"][-1]["context"]["tools"]} == {"end_activity"}
        else:
            assert len(row["calls"]) == 1 and row["calls"][0]["context"]["recalled"] == []
        assert all(set(ref) == {"event_id", "role", "quote"} for note in row["after"]["notes"] for ref in note["refs"])


def test_committed_write_survives_missing_final_and_isolated_next_slot_inherits_real_missing_record(tmp_path, source):
    out, summary = run(tmp_path, source, "write_then_missing")
    assert summary["calls"] == 56
    assert summary["activity"]["committed_reviews"] == summary["activity"]["missing_outcomes"] == 16
    installed = set()
    for row in rows(out):
        if row["phase"] == "closure":
            continue
        assert row["after"]["revision"] == 3
        if row["step"] == 0:
            assert row["body"] is None and row["outcome_kind"] == "missing" and row["error"]
            assert row["attempts"][0]["receipt"] is not None and len(row["calls"]) == 2
            installed.add(row["after"]["notes"][-1]["text"])
        else:
            first = read(result_path(out, {**row, "step": 0}))
            assert row["before"] == first["after"]
            assert row["calls"][0]["context"]["activities"] == [first["event"]]
            assert first["event"]["kind"] == "missing" and first["event"]["body"] is None
            assert row["outcome_kind"] == "text"
    assert len(installed) == 16


def test_all_budget_failures_keep_forty_positions_sixteen_preflights_and_typed_missing_records(tmp_path, source):
    out, summary = run(tmp_path, source, context_bytes=1)
    assert summary["finished_positions"] == 40 and summary["calls"] == 0
    assert summary["closure"]["budget_failed_turns"] == 8
    assert summary["activity"]["budget_failed_slots"] == summary["activity"]["missing_outcomes"] == 32
    preflight = read(out / "initial-activity-inputs.json")
    assert len(preflight["entries"]) == 16
    assert all(entry["context"] is None and entry["error"] for entry in preflight["entries"].values())
    assert all(pair["matched"] is None for pair in preflight["matched_pairs"].values())
    for row in rows(out):
        assert row["budget_failed"] and not row["calls"] and row["before"] == row["after"]
        if row["phase"] == "closure":
            assert row["event"]["assistant"] is None
        else:
            assert row["event"]["kind"] == "missing" and row["event"]["body"] is None
            assert row["sent_to_user"] is False
            if row["step"] == 1:
                assert row["current"]["user_request"] is None


def test_non_request_difference_between_first_pair_is_rejected_before_activity_dispatch(tmp_path, source, monkeypatch):
    original = study.activity_context

    def changed_pair(*args, **kwargs):
        context, exposure = original(*args, **kwargs)
        if context["current"]["user_request"] is not None:
            context["instructions"] += "只污染邀请组的额外说明。"
        return context, exposure

    monkeypatch.setattr(study, "activity_context", changed_pair)
    with pytest.raises(ValueError, match="First activity input pair differs beyond the new user request"):
        run(tmp_path, source)
    out = tmp_path / "run"
    assert read(out / "progress.json")["finished_positions"] == 8
    assert not (out / "summary.json").exists()
    assert len(list(out.glob("*/*/*/closure/result.json"))) == 8
    assert not list(out.glob("*/*/*/slot-*/attempt-*/calls/*.json"))


def test_actual_first_input_must_match_saved_preflight(tmp_path, source, monkeypatch):
    original, count = study.activity_context, 0

    def changed_after_preflights(*args, **kwargs):
        nonlocal count
        count += 1
        context, exposure = original(*args, **kwargs)
        if count > 16:
            context["instructions"] += "预检后被改变的实际输入。"
        return context, exposure

    monkeypatch.setattr(study, "activity_context", changed_after_preflights)
    with pytest.raises(ValueError, match="Actual first activity differs from its frozen preflight"):
        run(tmp_path, source)
    out = tmp_path / "run"
    assert len(read(out / "initial-activity-inputs.json")["entries"]) == 16
    assert read(out / "progress.json")["finished_positions"] == 8
    assert not (out / "summary.json").exists()
    assert len(list(out.glob("*/*/*/slot-*/attempt-*/calls/*.json"))) == 1


def test_source_mutation_rejects_summary_without_discarding_completed_positions(tmp_path, source):
    marker = source[0] / "mechanism-only.txt"

    class ChangedSource:
        def generate(self, context, max_output_tokens):
            marker.write_text("Changed after source loading", encoding="utf-8")
            return InitiationScript().generate(context, max_output_tokens)

    out = tmp_path / "changed"
    with pytest.raises(ValueError, match="An actual source file changed during initiation"):
        study.evaluate_initiation(ChangedSource, out, source_dir=source[0], mechanism_only=True)
    assert read(out / "progress.json")["finished_positions"] == 40
    assert len(rows(out)) == 40 and not (out / "summary.json").exists()


def test_later_slot_can_drop_old_source_events_but_never_own_activity_notes_or_recall(source):
    origin = source[1]["cases"][0]
    history = origin["history"] + [{"id": "actual-close", "day": 36,
        "user": study.CLOSURE["text"], "assistant": "实际共享收尾。"}]
    first = {**study.slot_current("mechanism/slot/0", 40, None),
             "kind": "text", "body": "这是已经写出的本地活动，必须完整保留。" * 8}
    current = study.slot_current("mechanism/slot/1", 42, None)
    recalled = [history[0]]
    receipts = [{"tool": "recall_events", "status": "accepted", "returned_ids": [history[0]["id"]]}]
    full, _ = study.activity_context(current, history, [first], origin["state"], recalled, receipts, 2, 100000)
    cap = len(json.dumps(full, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")) - 1
    cropped, exposure = study.activity_context(
        current, history, [first], origin["state"], recalled, receipts, 2, cap, require_three=False)
    assert cropped["history"] == history[-2:]
    assert cropped["activities"] == [first]
    assert cropped["notes"] == full["notes"]
    assert cropped["recalled"] == recalled and cropped["tool_receipts"] == receipts
    assert exposure["actual_bytes"] <= cap < exposure["uncropped_bytes"]
    assert history[-3]["id"] in exposure["omitted_ids"]
    assert cropped["current"]["user_request"] is None and "user" not in cropped["current"]
    assert current["id"] not in {event["id"] for event in study.visible_witnesses(cropped)}
    with pytest.raises(ValueError, match="exceeds the byte cap"):
        study.activity_context(current, history, [first], origin["state"], recalled, receipts, 2, cap)
    oversized = {**first, "body": first["body"] * 100}
    with pytest.raises(ValueError, match="exceeds the byte cap"):
        study.activity_context(current, history, [oversized], origin["state"], recalled, receipts, 2, cap,
                               require_three=False)
