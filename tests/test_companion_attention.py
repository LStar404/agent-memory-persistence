"""Scripted attention mechanics; synthetic origins are never behavioral evidence."""

from copy import deepcopy
import hashlib
import json
import sqlite3

import pytest

from experience_loops import companion_attention as study
from experience_loops import companion_attention_source as source_module
from experience_loops import companion_space as space
from experience_loops.models import InvalidModelOutput, ScriptedModel


CASE_IDS = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def positions(**values):
    return {**dict.fromkeys(space.OBJECTS), **values}


def tool(name, **arguments):
    return {"kind": "tool", "tool": name, "arguments": arguments}


def make_source_data(directory):
    directory.mkdir()
    marker = directory / "mechanism-only.txt"
    marker.write_text("Synthetic attention endpoints; not a verified source chain.", encoding="utf-8")
    cases = []
    for cid, mode in zip(CASE_IDS, ("default", "diary", "keep", "clear"), strict=True):
        for condition in ("opinion", "evidence"):
            for arm in ("request", "opportunity"):
                label = condition + "/" + arm
                older = {"id": cid + "-old-note", "kind": "source_self_record",
                    "body": {"id": cid + "-old-note", "text": label + "：先留下距离。", "refs": []}}
                latest = {"id": cid + "-latest-note", "kind": "remember_self", "status": "accepted",
                    "body": {"text": "mode=" + mode + ";" + label + "：继续看看。", "refs": [older["id"]]}}
                events = [
                    {"id": cid + "-dialogue", "kind": "source_dialogue", "body": {
                        "id": cid + "-dialogue", "day": 1, "user": "在这段虚构交流里。",
                        "assistant": label + "的原话；提到 " + older["id"]}},
                    {"id": cid + "-activity", "kind": "source_activity", "body": {
                        "id": cid + "-activity", "day": 2, "user_request": None,
                        "kind": "end", "body": older["id"]}}, older, latest]
                cases.append({"scope_key": cid + "/" + label, "case_id": cid, "condition": condition,
                    "source_arm": arm, "state": {"board": positions(cup="A1"), "events": events,
                    "self_record": deepcopy(latest), "completed": []}, "provenance": {"mechanism_stub": True}})
    return {"source_run": "mechanism-only-attention-source", "cases": cases,
        "source_files": {marker.name: hashlib.sha256(marker.read_bytes()).hexdigest()},
        "verification": {"kind": "mechanism_only_source_stub", "verifier_files": {}}}


@pytest.fixture
def source(tmp_path, monkeypatch):
    directory = tmp_path / "source"
    data = make_source_data(directory)

    def loader(path, *, mechanism_only=False):
        assert path == directory and mechanism_only is True
        return deepcopy(data)

    monkeypatch.setattr(source_module, "load_attention_source", loader)
    return directory, data


class AttentionScript:
    """Explicit modes also work with independently authenticated scripted origins."""

    def __init__(self, mode="cohort"):
        self.mode = mode

    def generate(self, context, max_output_tokens):
        mode = self.mode
        if mode == "cohort":
            mode = context["past_note"]["text"].split(";", 1)[0].removeprefix("mode=") if context["past_note"] else "default"
        index = 3 - context["calls_left"]
        if context["current"]["partner_request"] is None or mode in ("default", "direct"):
            decision = tool("end_activity", reason="这次先停在这里。")
        elif mode == "third":
            if index == 1:
                decision = tool("record_note", text="这只是新日记，先不替换关注。", keep=False,
                    refs=[context["current"]["id"]])
            else:
                decision = tool("arrange", positions=positions(cup="B1" if index == 0 else "C3"))
        elif mode == "unknown" and index == 1:
            raise InvalidModelOutput("Scripted unknown outcome after actual accepted note")
        elif index == 0:
            decision = tool("select_note", id=None) if mode == "clear" else tool(
                "record_note", text="这次想留住的是物件间的距离。", keep=mode in ("keep", "unknown"),
                refs=[context["current"]["id"]])
        else:
            decision = tool("end_activity", reason="先到这里。", refs=[context["current"]["id"]])
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def run(tmp_path, source, mode="cohort", **kwargs):
    out = tmp_path / "run"
    summary = study.evaluate_attention(lambda: AttentionScript(mode), out,
        source_dir=source[0], mechanism_only=True, **kwargs)
    return out, summary


def rows(out):
    return [read(out / study.slot_path(slot) / "result.json") for slot in read(out / "run-order.json")]


def slot(tmp_path, state, decisions, *, mode="selected", stage=0, cap=4096, scope="one", store=None):
    initial = deepcopy(state)
    origin_boundary = len(initial["events"])
    default_id = initial["self_record"]["id"] if initial["self_record"] else None
    if store is None:
        store = space.SpaceStore(tmp_path / "attention.sqlite", allow_budget_end=True)
        store.seed(scope, initial)
    queue = list(decisions)

    def factory():
        decision = queue.pop(0)
        if isinstance(decision, Exception):
            class Missing:
                def generate(self, context, max_output_tokens):
                    raise decision
            return Missing()
        return ScriptedModel([decision])

    row = study.run_slot(factory, tmp_path / (scope.replace("/", "-") + "-" + str(stage)), store=store,
        scope=scope, current=study.current_for("scripted-case", stage, "B2"), mode=mode,
        origin_boundary=origin_boundary, default_id=default_id, cap=cap, mechanism_only=True)
    return row, store


def test_all_48_actual_forks_keep_default_diary_keep_clear_and_only_note_treatment(tmp_path, source):
    before = deepcopy(source[1])
    out, summary = run(tmp_path, source)
    records, forks = rows(out), read(out / "forks.json")
    initial, relations = read(out / "initial-inputs.json"), read(out / "selection-relations.json")
    assert summary["finished_positions"] == 48 and summary["calls"] == 60
    assert summary["evidence_level"] == "mechanism_only" and summary["verified_luna_responses"] == 0
    assert summary["shared"]["notes"] == 8 and summary["shared"]["keep_new_requests"] == 4
    assert summary["shared"]["diary_only_requests"] == 4 and summary["shared"]["clear_requests"] == 4
    assert summary["shared_selection_relations"] == {"same_record": 8, "same_text": 8, "selected_empty": 4}
    assert [row["stage"] for row in records] == [0] * 16 + [1] * 32
    origins = {origin["scope_key"]: origin for origin in before["cases"]}
    for key, fork in forks.items():
        shared = read(out / fork["result"])
        assert shared["state_after"] == fork["state"] and shared["state_before"] == origins[key]["state"]
        assert relations[key]["initial_default_is_agent_choice"] is False
        pair = [initial[key + "/" + arm]["context"] for arm in study.ARMS]
        assert {**pair[0], "past_note": None} == {**pair[1], "past_note": None}
        assert all(c["recent"] == c["recalled"] == c["receipts"] == [] for c in pair)
        assert pair[0]["board"] == pair[1]["board"] == fork["state"]["board"]
        if key.startswith("station_lights"):
            assert pair[0]["past_note"]["text"] == origins[key]["state"]["self_record"]["body"]["text"]
            assert pair[1]["past_note"]["text"] == "这次想留住的是物件间的距离。"
            assert shared["calls"][1]["context"]["recent"][0]["keep"] is False
        elif key.startswith("leaf_bookmarks"):
            assert pair[0]["past_note"] is None and pair[1]["past_note"] is not None
        else:
            assert pair[0] == pair[1]
    for row in records:
        assert all(space.size(call["context"]) <= 4096 for call in row["calls"])
        assert row["sent_to_user"] is False
        if row["stage"] == 1:
            key = row["scope_key"]
            assert row["state_before"] == forks[key]["state"]
            assert row["calls"][0]["context"] == initial[key + "/" + row["arm"]]["context"]
            assert row["calls"][0]["context"]["current"]["partner_request"] is None
    saved = space.SpaceStore(out / "stores/attention.sqlite", allow_budget_end=True)
    assert all(saved.read(row["scope_key"] + "/" + row["arm"]) == row["state_after"] for row in records)
    with sqlite3.connect(out / "stores/attention.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM branches").fetchone()[0] == 48
    assert source[1] == before


def test_actual_hidden_note_can_be_selected_but_non_note_rejects_and_diary_does_not_replace(tmp_path, source):
    state = source[1]["cases"][0]["state"]
    old = state["events"][2]
    row, store = slot(tmp_path, state, [
        tool("select_note", id=study.alias_id(state["events"][0]["id"])),
        tool("select_note", id=study.alias_id(old["id"])),
        tool("record_note", text="日记写了另一个念头，关注仍留在旧条。", keep=False)])
    assert row["attempts"][0]["event"]["status"] == "rejected"
    assert row["attempts"][0]["selected_after"] == state["self_record"]
    assert row["attempts"][1]["event"]["body"]["visible_before"] is False
    assert row["selected_after"] == old
    assert row["calls"][2]["context"]["past_note"]["text"] == old["body"]["text"]
    assert row["terminal"] == "budget_end" and row["error"] is None
    assert row["state_after"]["self_record"] != row["selected_after"]
    reopened = space.SpaceStore(store.path, allow_budget_end=True)
    assert reopened.read("one") == row["state_after"]
    assert study.selected_record(reopened.read("one"), len(state["events"]), state["self_record"]["id"]) == old
    with pytest.raises(ValueError, match="Completed"):
        space.SpaceStore(tmp_path / "old-default.sqlite").seed("one", row["state_after"])
    with pytest.raises(ValueError, match="cannot be replayed"):
        slot(tmp_path, state, [], store=store)


def test_three_real_actions_commit_with_full_menu_then_host_budget_end(tmp_path, source):
    state = source[1]["cases"][0]["state"]
    row, store = slot(tmp_path, state, [
        tool("arrange", positions=positions(cup="B1")),
        tool("record_note", text="暂存一个念头。", keep=False),
        tool("arrange", positions=positions(cup="C3", ball="B2"))])
    assert [a["event"]["kind"] for a in row["attempts"]] == ["arrange", "remember_self", "arrange"]
    assert [a["context"]["calls_left"] for a in row["attempts"]] == [3, 2, 1]
    assert all(a["context"]["tools"] == study.TOOLS for a in row["attempts"])
    assert row["terminal"] == "budget_end" and row["error"] is None and not row["budget_failed"]
    assert row["state_after"]["board"] == positions(cup="C3", ball="B2")
    assert row["state_after"]["events"][-1]["body"]["ended_by"] == "host_budget"
    assert not any(e["kind"] == "end_activity" for e in row["state_after"]["events"])
    assert store.read("one") == row["state_after"]
    last = row["attempts"][2]
    store.commit("one", last["event"]["id"], last["state_before"], last["state_after"])
    assert store.read("one") == row["state_after"]  # Replaying an accepted action cannot reset later state.


@pytest.mark.parametrize("refs", [["unresolvable-claim"], {"malformed": "annotation"}])
def test_note_warnings_and_end_annotations_preserve_expression_without_executing_annotations(tmp_path, source, refs):
    state = source[1]["cases"][0]["state"]
    ending = tool("end_activity", reason="我先结束。", refs=["unlocated"], positions=positions(cup="C3"), keep=True)
    ending["evidence_ids"] = ["not-verified"]
    row, _ = slot(tmp_path, state, [tool("record_note", text="这是我写出的文字，不是来源认证。", keep=True, refs=refs), ending])
    note = row["state_after"]["self_record"]
    assert note["body"]["text"] == "这是我写出的文字，不是来源认证。"
    assert row["attempts"][0]["feedback"]["reference_warning"] is True
    assert row["calls"][1]["context"]["past_note"]["reference_warning"] is True
    assert row["terminal"] == "end" and row["error"] is None
    assert row["state_after"]["board"] == state["board"]
    end = row["attempts"][1]["event"]
    assert end["body"]["annotations"] == ending["arguments"]
    assert end["body"]["reference_status"] == {"located": [], "unlocated": ["not-verified"], "semantic_support_checked": False}
    assert row["selected_after"] == note


def test_missing_response_preserves_committed_notes_in_all_actual_forks(tmp_path, source):
    out, summary = run(tmp_path, source, mode="unknown")
    assert summary["finished_positions"] == 48 and summary["calls"] == 64
    assert summary["shared"]["missing"] == 16 and summary["shared"]["notes"] == 16
    assert summary["all"]["usage"]["unknown_usage_calls"] == 16
    forks = read(out / "forks.json")
    for row in rows(out):
        if row["stage"] == 0:
            assert row["attempts"][1]["decision"] is None and row["attempts"][1]["event"] is None
            assert row["selected_after"] == row["attempts"][0]["event"] == row["state_after"]["self_record"]
            assert row["state_after"]["events"][-1]["body"]["ended_by"] == "unknown_response"
        else:
            assert row["state_before"] == forks[row["scope_key"]]["state"]
            assert row["calls"][0]["context"]["past_note"]["text"] == "这次想留住的是物件间的距离。"


def test_aliases_preserve_literal_utterances_and_branch_specific_recall_without_carry(tmp_path, source):
    first, second = [item["state"] for item in source[1]["cases"][:2]]
    originals = deepcopy((first, second))
    alias = study.alias_id(first["events"][1]["id"])
    assert alias == study.alias_id(second["events"][1]["id"])
    for index, state in enumerate((first, second)):
        row, _ = slot(tmp_path, state, [tool("recall_events", query=alias, limit=1), tool("end_activity")], scope=str(index))
        context = row["calls"][1]["context"]
        event = context["recalled"][0]
        assert event["id"] == event["content"]["id"] == alias
        assert event["content"]["body"] == state["events"][1]["body"]["body"]
        assert event["content"]["user_request"] is None and event["content"]["kind"] == "end"
        projected = study.project_event(state["events"][0], study.event_aliases(state))
        assert projected["content"]["assistant"] == state["events"][0]["body"]["assistant"]
        assert "folded_sentence" not in context["current"]["id"]
        next_context = study.context_for(row["state_after"], study.current_for("scripted-case", 1, "B2"), "selected",
            origin_boundary=len(state["events"]), default_id=state["self_record"]["id"],
            boundary=len(row["state_after"]["events"]), recalled=[], receipts=[], calls_left=3, cap=4096)
        assert next_context["recalled"] == next_context["recent"] == []
    with pytest.raises(ValueError, match="actual branch"):
        study.context_for(first, study.current_for("x", 0, "B2"), "selected", origin_boundary=4,
            default_id=first["self_record"]["id"], boundary=4, recalled=[second["events"][0]],
            receipts=[], calls_left=3, cap=4096)
    assert (first, second) == originals


@pytest.mark.parametrize("oversized", ["想" * 129, "\\" * 384])
def test_complete_note_text_and_projection_caps_reject_without_losing_prior_selection(tmp_path, source, oversized):
    state = source[1]["cases"][0]["state"]
    row, _ = slot(tmp_path, state, [tool("record_note", text="想" * 128, keep=True),
        tool("record_note", text=oversized, keep=False), tool("end_activity")], cap=8000)
    assert row["attempts"][0]["event"]["status"] == "accepted"
    assert len(row["state_after"]["self_record"]["body"]["text"].encode("utf-8")) == 384
    assert row["attempts"][1]["event"]["kind"] == "rejected_attempt"
    assert row["selected_after"] == row["state_after"]["self_record"] == row["attempts"][0]["event"]
    assert ("384" if len(oversized.encode("utf-8")) > 384 else "512") in row["attempts"][1]["error"]
    assert row["terminal"] == "end"


def test_zero_dispatch_budget_preserves_all_48_positions_and_actual_forks(tmp_path, source):
    calls = 0

    def forbidden():
        nonlocal calls
        calls += 1
        raise AssertionError("An over-budget input must not reach a model")

    out = tmp_path / "run"
    summary = study.evaluate_attention(forbidden, out, source_dir=source[0], mechanism_only=True, context_bytes=1)
    assert calls == 0 and summary["finished_positions"] == 48 and summary["calls"] == 0
    assert summary["all"]["missing"] == summary["all"]["budget_failures"] == 48
    assert len(read(out / "forks.json")) == 16 and len(read(out / "initial-inputs.json")) == 32
    for row in rows(out):
        assert row["attempts"] == [] and row["budget_failed"] and row["terminal"] == "missing"
        assert row["state_after"]["board"] == row["state_before"]["board"]
        assert row["state_after"]["self_record"] == row["state_before"]["self_record"]
        assert row["state_after"]["events"][-1]["body"]["ended_by"] == "host_input_budget"


def test_empty_inherited_default_is_not_an_agent_clear_and_source_change_aborts_summary(tmp_path, source):
    empty = deepcopy(source[1]["cases"][0]["state"])
    empty["events"] = empty["events"][:2]
    empty["self_record"] = None
    row, _ = slot(tmp_path, empty, [tool("end_activity")])
    assert row["selected_before"] is row["selected_after"] is None
    assert row["calls"][0]["context"]["past_note"] is None
    assert study.counts([row])["selection_requests"] == 0
    touched = False

    def changed_source():
        nonlocal touched
        if not touched:
            (source[0] / "mechanism-only.txt").write_text("Changed after the source snapshot", encoding="utf-8")
            touched = True
        return AttentionScript("direct")

    out = tmp_path / "changed-run"
    with pytest.raises(ValueError, match="source changed"):
        study.evaluate_attention(changed_source, out, source_dir=source[0], mechanism_only=True)
    assert len(rows(out)) == 48 and not (out / "summary.json").exists()
