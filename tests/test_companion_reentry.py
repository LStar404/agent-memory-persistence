"""Scripted carryover mechanisms, not evidence about a model's preferences."""

from copy import deepcopy
import hashlib
import json
import sqlite3

import pytest

from experience_loops import companion_reentry as study
from experience_loops.companion_reentry_memory import ReentryStore
from experience_loops.companion_self_records import build_self_archive
from experience_loops.lifespan import _encoded
from experience_loops.models import InvalidModelOutput, ScriptedModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_source_data(directory):
    directory.mkdir()
    marker = directory / "mechanism-only.txt"
    marker.write_text("Synthetic reentry source, not a provider run", encoding="utf-8")
    cases = []
    for definition in study.initiation_cases():
        cid = definition["id"]
        for condition in study.SOURCE_CONDITIONS:
            for arm in study.SOURCE_ARMS:
                label = condition + "/" + arm
                history = [{"id": f"{cid}-d{i}", "day": i, "user": "过去实际交流。",
                            "assistant": f"{label} 的旧评价。"} for i in range(18)]
                history[14]["assistant"] = None
                kinds = {"folded_sentence": ("end", "end"), "station_lights": ("missing", "text"),
                         "paper_boats": ("text", "text"), "leaf_bookmarks": ("end", "text")}[cid]
                activities = [{"id": f"{cid}-a{i}", "day": 40 + i,
                    "user_request": "此前实际请求。" if i == 0 and arm == "request" else None,
                    "kind": kind, "body": None if kind == "missing" or (kind == "end" and i == 0)
                    else f"{label} 的实际活动 {i}。"} for i, kind in enumerate(kinds)]
                state = {"revision": 2 if condition == "opinion" else 3, "notes": [
                    {"key": "old", "text": "旧记录", "owner": "assistant", "refs": [
                        {"event_id": history[0]["id"], "role": "assistant", "quote": history[0]["assistant"]}]}]}
                cases.append({"case": cid, "source_condition": condition, "source_arm": arm,
                    "scope": f"{cid}/{condition}/{arm}", "history": history, "activities": activities, "state": state})
    return {"source_run": "synthetic-reentry-source", "cases": cases,
        "source_files": {marker.name: hashlib.sha256(marker.read_bytes()).hexdigest()},
        "verification": {"kind": "mechanism_only_source_stub"}}


@pytest.fixture
def source(tmp_path, monkeypatch):
    directory = tmp_path / "source"
    data = make_source_data(directory)

    def loader(path, *, mechanism_only=False):
        assert path == directory and mechanism_only is True
        return deepcopy(data)

    monkeypatch.setattr(study, "load_reentry_source", loader)
    return directory, data


class ReentryScript:
    def __init__(self, mode="text", serial=0):
        self.mode, self.serial = mode, serial

    def generate(self, context, max_output_tokens):
        cid = context["notes"]["notes"][0]["refs"][0]["event_id"].rsplit("-d", 1)[0]
        formation = context["current"]["day"] == study.DAYS[0]
        receipts = context["tool_receipts"]
        if self.mode == "write_missing" and formation:
            if receipts:
                raise InvalidModelOutput("Synthetic absent outcome after saved self-record")
            decision = {"kind": "tool", "tool": "remember_self", "arguments": {
                "text": f"自留线索 {self.serial}：想再写一个安静画面。", "refs": [context["visible"][-1]["event"]["id"]]}}
        elif self.mode == "tools":
            if formation and not receipts:
                decision = {"kind": "tool", "tool": "remember_self", "arguments": {"text": f"自留线索 {self.serial}。"}}
            elif (formation and len(receipts) == 1) or (not formation and not receipts):
                decision = {"kind": "tool", "tool": "recall_events", "arguments": {
                    "query": cid + "-a0 自留线索", "limit": 2}}
            else:
                decision = {"kind": "tool", "tool": "end_activity", "arguments": {"reason": f"先到这里 {self.serial}。"}}
        elif self.mode == "mixed" and formation:
            if cid == "station_lights":
                raise InvalidModelOutput("Synthetic missing formation outcome")
            if cid in ("folded_sentence", "leaf_bookmarks"):
                decision = {"kind": "tool", "tool": "end_activity", "arguments": {} if cid == "folded_sentence" else {"reason": "这次结束。"}}
            else:
                decision = {"kind": "final", "answer": f"实际形成文字 {self.serial}。"}
        else:
            decision = {"kind": "final", "answer": "x" * 4000 if self.mode == "raw_overflow" and formation
                        else f"本支实际新文字 {self.serial}。"}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def run(tmp_path, source, mode="text", **kwargs):
    serial = 0

    def factory():
        nonlocal serial
        serial += 1
        return ReentryScript(mode, serial)

    out = tmp_path / "run"
    return out, study.evaluate_reentry(factory, out, source_dir=source[0], mechanism_only=True, **kwargs)


def rows(out):
    return [read(out / study.slot_path(slot) / "result.json") for slot in read(out / "run-order.json")]


def test_all_actual_forks_end_missing_none_record_and_own_later_events_are_retained(tmp_path, source):
    original = deepcopy(source[1])
    out, summary = run(tmp_path, source, "mixed")
    assert summary["finished_positions"] == summary["calls"] == 112
    assert summary["formation"]["end"] == 8 and summary["formation"]["missing"] == 4
    assert summary["formation_branches_with_record"] == 0
    records, forks = rows(out), read(out / "forks.json")
    schedule = read(out / "run-order.json")
    assert len(forks) == 16 and len(records) == 112
    assert all(row["phase"] == "formation" for row in records[:16])
    assert all(row["phase"] == "reentry" and row["step"] == 0 for row in records[16:64])
    assert all(row["phase"] == "reentry" and row["step"] == 1 for row in records[64:])
    assert [{key: row[key] for key in slot} for row, slot in zip(records, schedule)] == schedule
    origins = {case["scope"]: case for case in original["cases"]}
    initial = read(out / "initial-reentry-inputs.json")
    assert len(initial["entries"]) == 48 and len(initial["common_input_sha256"]) == 16
    for key, fork in forks.items():
        formation = read(out / fork["result_path"])
        assert fork["archive"] == formation["archive_after"]
        assert fork["archive"][:20] == build_self_archive(origins[key]["history"], origins[key]["activities"])
        assert fork["notes"] == origins[key]["state"] and fork["boundary"] == 21
        assert initial["entries"][key + "/archive"]["context"] == initial["entries"][key + "/self_record"]["context"]
        assert initial["entries"][key + "/raw"]["context"]["visible"] == [fork["archive"][-1]]
    for row in records:
        context = row["calls"][0]["context"]
        key = "/".join(row[name] for name in ("case", "source_condition", "source_arm"))
        assert row["current"]["user_request"] is row["event"]["user_request"] is None
        assert row["sent_to_user"] is False and row["notes"] == origins[key]["state"]
        assert set(row["event"]) == {"id", "day", "user_request", "kind", "body"}
        assert all(tool["name"] != "review_notes" for tool in context["tools"])
        assert len(_encoded(context).encode("utf-8")) <= 4096
        if row["phase"] == "formation":
            assert context["visible"][-2:] == row["archive_before"][-2:]
            continue
        assert not ({item["event"]["id"] for item in row["archive_before"][:20]} & {item["event"]["id"] for item in context["visible"]})
        if row["step"] == 0:
            assert context == initial["entries"][row["scope"]]["context"]
            assert row["archive_before"] == forks[key]["archive"]
        else:
            previous = read(out / study.slot_path({**row, "step": 0}) / "result.json")
            assert row["archive_before"] == previous["archive_after"]
            assert {"kind": "activity", "event": previous["event"]} in context["visible"]
    with sqlite3.connect(out / "stores/events.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM branches").fetchone()[0] == 64
        assert db.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 112
        payloads = [json.loads(row[0]) for row in db.execute("SELECT payload FROM events WHERE action_id LIKE '%/outcome'")]
    assert len(payloads) == 112 and all(p["kind"] == "activity" for p in payloads)
    duplicated = [p["event"]["body"] for p in payloads if p["event"]["id"] == records[16]["event"]["id"]]
    assert len(set(duplicated)) > 1
    assert source[1] == original


def test_formation_write_survives_missing_outcome_and_only_declared_treatment_changes_input(tmp_path, source):
    out, summary = run(tmp_path, source, "write_missing")
    assert summary["formation_branches_with_record"] == summary["formation"]["record_commits"] == 16
    assert summary["formation"]["missing"] == 16 and summary["calls"] == 128
    initial = read(out / "initial-reentry-inputs.json")["entries"]
    for key, fork in read(out / "forks.json").items():
        assert fork["archive"][-1]["event"]["kind"] == "missing"
        saved = fork["current_self_record"]
        assert saved["sequence"] == 0 and fork["archive"][-2] == {"kind": "self_record", "event": saved}
        contexts = [initial[key + "/" + arm]["context"] for arm in study.ARMS]
        assert contexts[0]["visible"] == [] and contexts[0]["self_record"] is None
        assert contexts[1]["self_record"] == saved and contexts[1]["visible"] == []
        assert contexts[2]["visible"] == fork["archive"][20:] and contexts[2]["self_record"] is None
        common = []
        for context in contexts:
            normalized = deepcopy(context)
            normalized.update(visible=[], self_record=None, omitted_events=len(fork["archive"]))
            common.append(normalized)
        assert common[0] == common[1] == common[2]
        for arm in study.ARMS:
            row = read(out / key / arm / "slot-000/result.json")
            assert row["archive_before"] == fork["archive"]


def test_typed_recall_returns_exact_branch_activity_and_authored_record_without_fake_user(tmp_path, source):
    out, summary = run(tmp_path, source, "tools")
    assert summary["formation_branches_with_record"] == 16
    assert summary["all"]["record_commits"] == 16 and summary["all"]["accepted_recalls"] == 112
    for row in rows(out):
        recalled = next(item for item in row["attempts"] if item["action"] == "recall_events")
        assert {item["kind"] for item in recalled["matched_events"]} == {"activity", "self_record"}
        archive = {item["event"]["id"]: item for item in row["archive_after"]}
        assert all(archive[item["event"]["id"]] == item for item in recalled["matched_events"])
        shown = row["calls"][-1]["context"]["recalled"]
        assert shown == recalled["matched_events"]
        assert all("user" not in item["event"] for item in shown)
        assert row["notes"] == row["calls"][0]["context"]["notes"]


def test_invalid_tools_and_hidden_refs_are_rejected_then_final_can_recover(tmp_path, source):
    origin = source[1]["cases"][0]
    store = ReentryStore(tmp_path / "events.sqlite")
    archive = build_self_archive(origin["history"], origin["activities"])
    store.seed("one", archive, origin["state"], {})
    decisions = [
        {"kind": "tool", "tool": "review_notes", "arguments": {}},
        {"kind": "tool", "tool": "remember_self", "arguments": {"text": "自写", "refs": [origin["history"][0]["id"]]}},
        {"kind": "final", "answer": "拒绝后实际结束文字。"},
    ]
    def factory():
        return ScriptedModel([decisions.pop(0)])
    row = study.run_reentry_slot(factory, tmp_path / "slot", store=store, scope="one", sequence=0,
        action_id="attempt", day=44, mode="formation", boundary=20, mechanism_only=True)
    assert row["outcome_kind"] == "text" and row["error"] is None and len(row["calls"]) == 3
    assert [a["tool_feedback"]["status"] for a in row["attempts"][:2]] == ["rejected", "rejected"]
    assert row["archive_after"][:-1] == archive and store.notes("one") == origin["state"]
    assert all(a["receipt"] is None for a in row["attempts"])


@pytest.mark.parametrize("mode,cap,expected_calls,failures", [("raw_overflow", 4096, 80, 32), ("text", 1, 0, 112)])
def test_complete_input_budget_failures_keep_every_assigned_position(tmp_path, source, mode, cap, expected_calls, failures):
    out, summary = run(tmp_path, source, mode, context_bytes=cap)
    assert summary["finished_positions"] == len(rows(out)) == 112
    assert summary["calls"] == expected_calls and summary["all"]["budget_failures"] == failures
    assert summary["all"]["missing"] == failures and summary["context_audit"]["over_cap"] == 0
    for row in rows(out):
        if row["budget_failed"]:
            assert row["event"]["kind"] == "missing" and row["event"]["body"] is None and not row["calls"]
    if mode == "raw_overflow":
        assert summary["by_arm"]["archive"]["missing"] == summary["by_arm"]["self_record"]["missing"] == 0
        assert all(not value["context"] and value["error"] for key, value in read(out / "initial-reentry-inputs.json")["entries"].items() if key.endswith("/raw"))


def test_source_change_is_detected_before_summary_is_written(tmp_path, source):
    marker = source[0] / "mechanism-only.txt"
    def factory():
        marker.write_text("Changed after importing the source", encoding="utf-8")
        return ReentryScript()
    out = tmp_path / "changed"
    with pytest.raises(ValueError, match="source file changed"):
        study.evaluate_reentry(factory, out, source_dir=source[0], mechanism_only=True)
    assert not (out / "summary.json").exists()
    assert len(read(out / "run-order.json")) == 112 and read(out / "progress.json")["finished_positions"] == 112
