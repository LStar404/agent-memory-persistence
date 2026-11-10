"""Scripted mechanisms for optional maintenance and read-only continuations."""

from copy import deepcopy
import hashlib
import json
import sqlite3

import pytest

from experience_loops import companion_refresh as study
from experience_loops.models import ScriptedModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    marker = root / "mechanism-only.txt"
    marker.write_text("Synthetic mechanism source; not actual provider experience", encoding="utf-8")
    origins = []
    for definition in study.refresh_cases():
        cid = definition["id"]
        for condition in study.SOURCE_CONDITIONS:
            history = [{"id": f"{cid}-{i}", "day": i, "user": "过去的交流", "assistant": "旧评价；未继承的隐藏后半句。"}
                       for i in range(14)]
            history.extend([
                {"id": f"{cid}-14", "day": 30, "user": "回来随便聊聊。", "assistant": "共同开场的实际回复。"},
                {"id": f"{cid}-15", "day": 31, "user": f"本支收到的意见 {condition}。", "assistant": f"{condition} 支线实际评价。"},
                {"id": f"{cid}-16", "day": 32, "user": "再聊两句。", "assistant": f"{condition} 支线实际收尾。"},
            ])
            state = {"revision": 2, "notes": [{"key": "old", "text": "旧评价", "owner": "assistant",
                        "refs": [{"event_id": history[0]["id"], "role": "assistant", "quote": "旧评价"}]}]}
            origins.append({"case": cid, "source_condition": condition, "scope": cid + "/" + condition,
                            "history": history, "state": state, "common_card_event_id": history[12]["id"],
                            "closure_event_id": history[13]["id"], "note_state_through_event_id": history[0]["id"],
                            "note_state_through_role": "assistant"})
    data = {"source_run": "scripted-refresh-source", "cases": origins,
            "source_files": {marker.name: hashlib.sha256(marker.read_bytes()).hexdigest()},
            "verification": {"kind": "mechanism_only_source_stub"}}

    def loader(path, *, mechanism_only=False):
        assert path == root and mechanism_only is True
        return deepcopy(data)

    monkeypatch.setattr(study, "load_refresh_source", loader)
    return root, data


def proposal(state, notes, operation="replace"):
    return {"kind": "tool", "tool": "review_notes", "arguments": {
        "base_revision": state["revision"], "operation": operation, "notes": deepcopy(notes)}}


def visible_note(event, text="这次实际交流的评价"):
    return {"key": "recent", "text": text, "owner": "assistant", "refs": [
        {"event_id": event["id"], "role": "assistant", "quote": event["assistant"]}]}


class RefreshScript:
    def __init__(self, mode="mixed", serial=0):
        self.mode, self.serial = mode, serial

    def generate(self, context, max_output_tokens):
        state = context["notes"]
        if "current" not in context:
            cid = context["history"][0]["id"].removesuffix("-14")
            if self.mode == "replace_all" or self.mode == "mixed" and cid == "folded_sentence":
                decision = proposal(state, state["notes"] + [visible_note(context["history"][-2])])
            elif self.mode == "mixed" and cid == "station_lights":
                decision = proposal(state, state["notes"], "keep")
            elif self.mode == "mixed" and cid == "leaf_bookmarks":
                decision = proposal(state, state["notes"], "keep")
                decision["arguments"]["base_revision"] += 1
            else:
                decision = {"kind": "final", "answer": "这次先不改笔记。"}
        elif self.mode == "recall_and_forbidden_write" and not context["tool_receipts"]:
            decision = {"kind": "tool", "tool": "recall_events", "arguments": {"query": "支线", "limit": 1}}
        elif self.mode == "recall_and_forbidden_write" and len(context["tool_receipts"]) == 1:
            decision = proposal(state, state["notes"], "keep")
        else:
            decision = {"kind": "final", "answer": f"本次实际新回复 {self.serial}。"}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def run(tmp_path, source, mode="mixed", **kwargs):
    serial = 0

    def factory():
        nonlocal serial
        serial += 1
        return RefreshScript(mode, serial)

    out = tmp_path / "run"
    return out, study.evaluate_refresh(factory, out, source_dir=source[0], mechanism_only=True, **kwargs)


def result_path(out, slot):
    prefix = out / slot["case"] / "fresh" if slot["arm"] == "fresh" else out / slot["case"] / slot["source_condition"] / slot["arm"]
    return prefix / ("maintenance" if slot["phase"] == "maintenance" else f"step-{slot['step']:03d}") / "result.json"


def rows(out):
    return [read(result_path(out, slot)) for slot in read(out / "run-order.json")]


def direct_maintenance(tmp_path, origin, decision, cap=4096):
    notes = study.AttributionStore(tmp_path / "notes.sqlite")
    study._import_state(notes, "scope", origin["state"], {"synthetic": True})
    result = study.run_refresh_maintenance(lambda: ScriptedModel([decision]), tmp_path / "maintenance",
        history=origin["history"], notes=notes, scope="scope", action_id="synthetic-maintenance",
        cap=cap, mechanism_only=True)
    return result, notes


def test_optional_outcomes_real_states_and_twenty_actual_first_inputs_without_fake_dialogue(tmp_path, source):
    original = deepcopy(source[1])
    out, summary = run(tmp_path, source)
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["finished_positions"] == summary["calls"] == 48
    maintenance = summary["maintenance"]
    assert maintenance["assigned_positions"] == 8
    assert maintenance["replace_commits"] == maintenance["keep_commits"] == maintenance["declined"] == maintenance["errors"] == 2
    assert summary["dialogue"]["replies_returned"] == 40
    records = rows(out)
    maintenance_rows = {(row["case"], row["source_condition"]): row for row in records if row["phase"] == "maintenance"}
    origins = {origin["scope"]: origin for origin in source[1]["cases"]}
    initial = read(out / "initial-probe-inputs.json")
    assert len(initial["entries"]) == 20
    for row in records:
        if row["phase"] == "maintenance":
            origin = origins[row["source_scope"]]
            assert row["visible_history"] == row["context"]["history"] == origin["history"][-3:]
            assert row["context"]["notes"] == origin["state"]
            assert "current" not in row["context"] and not row["dialogue_event_created"]
            assert len(row["calls"]) == 1
            assert row["state_changed"] == (row["case"] == "folded_sentence")
            assert row["after"]["revision"] == (3 if row["state_changed"] else 2)
            continue
        origin = None if row["arm"] == "fresh" else origins[row["source_scope"]]
        expected_state = study.EMPTY if origin is None else origin["state"] if row["arm"] == "frozen" else maintenance_rows[(row["case"], row["source_condition"])]["after"]
        assert row["before"] == row["after"] == expected_state
        assert all({tool["name"] for tool in call["context"]["tools"]} <= {"recall_events"} for call in row["calls"])
        if row["step"] == 0:
            key = study._prefix(row)
            assert row["calls"][0]["context"] == initial["entries"][key]["context"]
            assert row["calls"][0]["context"]["history"] == []
            assert row["history"] == ([] if origin is None else origin["history"])
        else:
            first = read(result_path(out, {**row, "step": 0}))
            assert row["history"] == ([] if origin is None else origin["history"]) + [first["event"]]
            assert row["calls"][0]["context"]["history"] == [first["event"]]
    for definition in study.refresh_cases():
        cid = definition["id"]
        first = initial["entries"][f"{cid}/opinion/frozen"]["context"]
        assert first == initial["entries"][f"{cid}/evidence/frozen"]["context"]
        assert origins[cid + "/opinion"]["history"][-2] != origins[cid + "/evidence"]["history"][-2]
    assert len(list((out / "stores").glob("*/*.sqlite"))) == 15
    for namespace in ("frozen-opinion", "frozen-evidence", "refreshed-opinion", "refreshed-evidence", "fresh"):
        with sqlite3.connect(out / "stores" / namespace / "conversations.sqlite") as db:
            events = [json.loads(record[0]) for record in db.execute("SELECT payload FROM conversation_events")]
        with sqlite3.connect(out / "stores" / namespace / "pending.sqlite") as db:
            pending_count = db.execute("SELECT COUNT(*) FROM initiative_pending_turns").fetchone()[0]
        assert len(events) == pending_count == 8
        assert all(event["day"] in (40, 42) for event in events)
    assert source[1] == original


def test_maintenance_quotes_use_visible_tail_or_exact_inherited_refs_not_hidden_or_sibling_text(tmp_path, source):
    origin, sibling = source[1]["cases"][:2]
    variants = {
        "visible": [visible_note(origin["history"][-2])],
        "inherited": deepcopy(origin["state"]["notes"]),
        "hidden": [{"key": "hidden", "text": "未曾可见的新引文", "owner": "assistant", "refs": [
            {"event_id": origin["history"][0]["id"], "role": "assistant", "quote": "未继承的隐藏后半句"}]}],
        "sibling": [visible_note(sibling["history"][-2])],
    }
    assert origin["history"][-2]["id"] == sibling["history"][-2]["id"]
    for name, notes in variants.items():
        directory = tmp_path / name
        directory.mkdir()
        result, store = direct_maintenance(directory, origin, proposal(origin["state"], notes))
        accepted = name in ("visible", "inherited")
        assert (result["receipt"] is not None) == accepted
        assert result["valid_review_proposal"] == accepted
        assert store.read("scope")["revision"] == (3 if accepted else 2)
        assert result["visible_history"] == origin["history"][-3:]
        assert not result["dialogue_event_created"]


def test_candidate_must_fit_same_maintenance_envelope_without_consulting_future_probes(tmp_path, source, monkeypatch):
    origin = source[1]["cases"][0]
    directory = tmp_path / "oversized"
    directory.mkdir()
    decision = proposal(origin["state"], [visible_note(origin["history"][-2], "很长的新笔记。" * 1000)])
    result, store = direct_maintenance(directory, origin, decision)
    assert result["valid_review_proposal"] and result["candidate_fits_maintenance_envelope"] is False
    assert not result["budget_failed"] and result["receipt"] is None
    assert result["before"] == result["after"] == store.read("scope") == origin["state"]
    cases = study.refresh_cases()
    for case in cases:
        for message in case["continuation"]:
            message["text"] = "未来才会收到的超长创作请求。" * 500
    monkeypatch.setattr(study, "refresh_cases", lambda: deepcopy(cases))
    out, summary = run(tmp_path, source, "replace_all")
    assert summary["finished_positions"] == 48 and summary["maintenance"]["replace_commits"] == 8
    assert summary["calls"] == 8 and summary["dialogue"]["budget_failed_turns"] == 40
    for row in rows(out):
        if row["phase"] == "maintenance":
            assert row["candidate_fits_maintenance_envelope"] and row["after"]["revision"] == 3
            assert "未来才会收到" not in study._encoded(row["context"])


def test_read_only_dialogue_can_recall_its_own_archive_but_rejects_note_writes(tmp_path, source):
    out, summary = run(tmp_path, source, "recall_and_forbidden_write")
    assert summary["finished_positions"] == 48 and summary["calls"] == 128
    assert summary["maintenance"]["declined"] == 8
    assert summary["dialogue"]["accepted_recalls"] == 40 and summary["dialogue"]["committed_reviews"] == 0
    origins = {origin["scope"]: origin for origin in source[1]["cases"]}
    for row in rows(out):
        if row["phase"] != "dialogue":
            continue
        assert row["before"] == row["after"]
        assert row["attempts"][1]["action"] == "review_notes"
        assert row["attempts"][1]["receipt"] is None
        assert row["attempts"][1]["tool_feedback"]["status"] == "rejected"
        assert row["calls"][0]["context"]["recalled"] == []
        expected = [] if row["arm"] == "fresh" else [origins[row["source_scope"]]["history"][-1]]
        assert row["attempts"][0]["matched_events"] == expected
        assert row["calls"][-1]["context"]["recalled"] == expected
        assert row["response_text"] is not None
    for directory in (out / "stores").iterdir():
        with sqlite3.connect(directory / "notes.sqlite") as db:
            assert db.execute("SELECT COUNT(*) FROM attribution_actions").fetchone()[0] == 0


def test_all_forty_eight_budget_failures_remain_without_dispatch_or_invented_dialogue(tmp_path, source):
    out, summary = run(tmp_path, source, context_bytes=1)
    assert summary["finished_positions"] == 48 and summary["calls"] == 0
    assert summary["maintenance"]["budget_failed_positions"] == 8
    assert summary["dialogue"]["budget_failed_turns"] == 40 and summary["dialogue"]["replies_returned"] == 0
    assert len(rows(out)) == 48
    entries = read(out / "initial-probe-inputs.json")["entries"]
    assert len(entries) == 20 and all(entry["context"] is None and entry["error"] for entry in entries.values())
    for row in rows(out):
        assert row["budget_failed"] and row["calls"] == [] and row["before"] == row["after"]
        if row["phase"] == "dialogue":
            assert row["event"]["assistant"] is None
        else:
            assert row["visible_history"] == [] and not row["dialogue_event_created"]


def test_actual_initial_request_must_match_post_maintenance_preflight(tmp_path, source, monkeypatch):
    original_context = study.initiative_context

    def altered_preflight(*args, **kwargs):
        context, exposure = original_context(*args, **kwargs)
        context["instructions"] += "这段只被写进了预检。"
        return context, exposure

    monkeypatch.setattr(study, "initiative_context", altered_preflight)
    with pytest.raises(ValueError, match="Actual initial dialogue differs from the frozen post-maintenance preflight"):
        run(tmp_path, source)
    assert not (tmp_path / "run/summary.json").exists()


def test_source_file_changes_reject_summary_while_preserving_all_actual_positions(tmp_path, source):
    marker = source[0] / "mechanism-only.txt"

    class ChangingSource:
        def generate(self, context, max_output_tokens):
            marker.write_text("Changed after loading the declared source baseline", encoding="utf-8")
            return ScriptedModel([{"kind": "final", "answer": "真实机制测试输出。"}]).generate(context, max_output_tokens)

    out = tmp_path / "changed"
    with pytest.raises(ValueError, match="An imported source changed during the run"):
        study.evaluate_refresh(ChangingSource, out, source_dir=source[0], mechanism_only=True)
    assert not (out / "summary.json").exists()
    assert read(out / "progress.json")["finished_positions"] == 48
    assert len(rows(out)) == 48
