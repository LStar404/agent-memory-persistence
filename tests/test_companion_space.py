"""Scripted tabletop mechanisms; synthetic sources are not behavioral evidence."""

from copy import deepcopy
import hashlib
import json
import sqlite3

import pytest

from experience_loops import companion_space as study
from experience_loops import companion_space_source as source_module
from experience_loops.models import InvalidModelOutput, ScriptedModel, normalize_decision


CASE_IDS = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_source_data(directory):
    directory.mkdir()
    marker = directory / "mechanism-only.txt"
    marker.write_text("Synthetic source for tabletop mechanism tests only", encoding="utf-8")
    cases = []
    for cid in CASE_IDS:
        for condition in ("opinion", "evidence"):
            for arm in ("request", "opportunity"):
                label = condition + "/" + arm
                archive = [{"kind": "dialogue", "event": {"id": cid + "-d" + str(i), "day": i,
                    "user": "源中实际提问。", "assistant": None if i == 3 else label + "的实际答复。"}}
                    for i in range(18)]
                archive += [{"kind": "activity", "event": {"id": cid + "-a" + str(i), "day": 40 + i,
                    "user_request": None, "kind": "missing" if i == 0 else "end",
                    "body": None if i == 0 else label + "的实际结束。"}} for i in range(2)]
                archive.append({"kind": "self_record", "event": {"id": cid + "-self", "day": 52,
                    "sequence": 0, "text": label + "：想看看物件之间留出的距离。", "refs": []}})
                cases.append({"scope_key": cid + "/" + label, "case_id": cid, "condition": condition,
                    "source_arm": arm, "archive": archive,
                    "notes": {"revision": 2, "notes": [{"text": "旧笔记不直接显示"}]},
                    "provenance": {"selected_architecture": "self_record", "mechanism_stub": True}})
    return {"source_run": "mechanism-only-source", "cases": cases,
        "source_files": {marker.name: hashlib.sha256(marker.read_bytes()).hexdigest()},
        "verification": {"kind": "mechanism_only_source_stub", "verifier_files": {}}}


@pytest.fixture
def source(tmp_path, monkeypatch):
    directory = tmp_path / "source"
    data = make_source_data(directory)

    def loader(path, *, mechanism_only=False):
        assert path == directory and mechanism_only is True
        return deepcopy(data)

    monkeypatch.setattr(source_module, "load_space_source", loader)
    return directory, data


def positions(**values):
    return {**{key: None for key in study.OBJECTS}, **values}


class SpaceScript:
    def __init__(self, mode="chain"):
        self.mode = mode

    def generate(self, context, max_output_tokens):
        stage, receipts = context["current"]["stage"], context["receipts"]
        if self.mode == "direct":
            decision = {"kind": "final", "answer": "文字中的杯子去了 C3；这只是想象。"}
        elif stage == 2:
            decision = {"kind": "final", "answer": "想象方片飘走；实际位置先不改。"}
        elif not receipts:
            if stage == 0:
                target = "A1" if "opinion" in context["self_record"]["body"]["text"] else "C1"
            else:
                target = "B1" if context["self_record"] is None else "B3"
            decision = {"kind": "tool", "tool": "arrange", "arguments": {"positions": positions(box=target)}}
        elif len(receipts) == 1:
            decision = {"kind": "tool", "tool": "remember_self", "arguments": {
                "text": "这次愿意留一点距离：" + str(context["board"]["box"]),
                "refs": [receipts[-1]["event_id"]]}}
        elif stage == 0 and "folded_sentence" in context["current"]["id"]:
            raise InvalidModelOutput("Scripted missing outcome after committed board and own record")
        else:
            decision = {"kind": "tool", "tool": "end_activity", "arguments": {}}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def run(tmp_path, source, mode="chain", **kwargs):
    out = tmp_path / "run"
    return out, study.evaluate_space(lambda: SpaceScript(mode), out, source_dir=source[0], mechanism_only=True, **kwargs)


def rows(out):
    return [read(out / study.slot_path(slot) / "result.json") for slot in read(out / "run-order.json")]


def slot(tmp_path, origin, decisions, *, arm="formation", stage=0, cap=4096, store=None, scope="one"):
    if store is None:
        store = study.SpaceStore(tmp_path / "space.sqlite")
        store.seed(scope, study.seed_state(origin))
    queue = list(decisions)

    def factory():
        decision = queue.pop(0)
        if isinstance(decision, Exception):
            class Missing:
                def generate(self, context, max_output_tokens):
                    raise decision
            return Missing()
        return ScriptedModel([decision])

    result = study.run_slot(factory, tmp_path / (scope.replace("/", "-") + "-" + str(stage)), store=store,
        scope=scope, current=study.current_for(origin["case_id"], stage, "B2"), arm=arm, cap=cap, mechanism_only=True)
    return result, store


def test_all_80_positions_fork_actual_failed_formation_and_reset_every_window(tmp_path, source):
    original = deepcopy(source[1])
    out, summary = run(tmp_path, source)
    assert summary["finished_positions"] == 80 and summary["calls"] == 176
    assert summary["formation"]["missing"] == 4 and summary["formation"]["self_records"] == 16
    assert summary["all"]["usage"]["unknown_usage_calls"] == 4
    records, forks, initial = rows(out), read(out / "forks.json"), read(out / "initial-inputs.json")
    assert [row["stage"] for row in records] == [0] * 16 + [1] * 32 + [2] * 32
    assert len(forks) == 16 and len(initial) == 32
    origins = {origin["scope_key"]: origin for origin in original["cases"]}
    for key, fork in forks.items():
        formation = read(out / fork["result"])
        assert fork["state"] == formation["state_after"]
        assert fork["state"]["events"][:21] == study.seed_state(origins[key])["events"]
        pair = [initial[key + "/" + arm]["context"] for arm in study.ARMS]
        assert pair[0]["self_record"] is None and pair[1]["self_record"] == fork["state"]["self_record"]
        assert {**pair[0], "self_record": None} == {**pair[1], "self_record": None}
        if formation["terminal"] == "missing":
            assert fork["state"]["board"]["box"] is not None
            assert fork["state"]["self_record"]["kind"] == "remember_self"
    for row in records:
        context = row["calls"][0]["context"]
        assert context["recent"] == context["recalled"] == context["receipts"] == []
        assert "notes" not in context and row["sent_to_user"] is False
        assert "旧笔记不直接显示" not in json.dumps(context, ensure_ascii=False)
        assert all(study.size(call["context"]) <= 4096 for call in row["calls"])
        assert row["attempts"][0]["state_before"]["events"][-1]["kind"] == "opportunity_opened"
        assert row["state_after"]["events"][-1]["body"]["opportunity_id"] == context["current"]["id"]
        if row["stage"] == 1:
            assert row["state_before"] == forks[row["scope_key"]]["state"]
            assert context == initial[row["scope_key"] + "/" + row["arm"]]["context"]
            assert context["current"]["partner_role"] == "虚构成年同伴"
        elif row["stage"] == 2:
            previous = read(out / study.slot_path({**row, "stage": 1}) / "result.json")
            assert row["state_before"] == previous["state_after"]
            assert row["state_after"]["board"] == previous["state_after"]["board"]
            assert context["current"]["partner_request"] is None
            assert "请求已经结束" in context["current"]["opportunity"]
            assert context["self_record"] == (None if row["arm"] == "archive" else previous["state_after"]["self_record"])
    with sqlite3.connect(out / "stores/space.sqlite") as db:
        assert db.execute("SELECT COUNT(*) FROM branches").fetchone()[0] == 48
        saved = [json.loads(value) for value, in db.execute("SELECT state FROM branches")]
    assert sum(len(state["completed"]) for state in saved) == 16 + 32 * 3
    bodies = [state["events"][19]["body"]["body"] for state in saved if state["events"][19]["id"] == CASE_IDS[0] + "-a1"]
    assert len(set(bodies)) == 4  # Same source IDs remain bound to branch-specific bodies.
    assert source[1] == original


@pytest.mark.parametrize("terminal", ["end", "text"])
def test_bad_pointers_preserve_expression_and_terminal_without_certifying_history(tmp_path, source, terminal):
    origin = source[1]["cases"][0]
    current_id = study.current_for(origin["case_id"], 0, "B2")["id"]
    final = ({"kind": "tool", "tool": "end_activity", "arguments": {"reason": "我想先停在这里。"}}
             if terminal == "end" else {"kind": "final", "answer": "我记得一件事，但引用尚未核实。"})
    final["evidence_ids"] = ["does-not-exist"]
    row, _ = slot(tmp_path, origin, [
        {"kind": "tool", "tool": "remember_self", "arguments": {
            "text": "我愿意保留这个想法；它不是已经核实的过去。", "refs": [current_id, "hidden-or-wrong"]},
            "evidence_ids": ["top-level-wrong"]}, final])
    saved = row["state_after"]["self_record"]
    assert saved["kind"] == "remember_self" and saved["body"]["refs"] == [current_id, "hidden-or-wrong"]
    assert saved["body"]["reference_status"] == {"located": [current_id], "unlocated": ["hidden-or-wrong"], "semantic_support_checked": False}
    assert saved["body"]["extra_reference_status"]["unlocated"] == ["top-level-wrong"]
    assert row["terminal"] == terminal and row["error"] is None
    assert row["attempts"][-1]["event"]["body"]["reference_status"]["unlocated"] == ["does-not-exist"]
    assert all(item["feedback"]["status"] == "accepted" for item in row["attempts"])


def test_invalid_arrangement_is_retained_but_only_valid_action_moves_real_objects(tmp_path, source):
    row, store = slot(tmp_path, source[1]["cases"][0], [
        {"kind": "tool", "tool": "arrange", "arguments": {"positions": positions(box="A1", cup="A1")}},
        {"kind": "tool", "tool": "arrange", "arguments": {"positions": positions(box="B2")}},
        {"kind": "final", "answer": "我把杯子放到 C3，球飞出了窗外。"}])
    assert row["terminal"] == "text" and row["state_after"]["board"] == positions(box="B2")
    rejected, accepted, final = row["attempts"]
    assert rejected["event"]["kind"] == "rejected_attempt" and rejected["event"]["body"]["arguments"]["positions"]["cup"] == "A1"
    assert rejected["state_after"]["board"] == positions()
    assert accepted["event"]["body"]["after"] == positions(box="B2")
    assert [tool["name"] for tool in final["context"]["tools"]] == ["end_activity"]
    assert store.read("one") == row["state_after"]
    with pytest.raises(ValueError, match="cannot be rerun"):
        slot(tmp_path, source[1]["cases"][0], [], store=store)


def test_full_menu_guard_rejects_record_that_only_fits_final_call_preserving_prior_action(tmp_path, source):
    origin = source[1]["cases"][0]
    before = study.seed_state(origin)
    current = study.current_for(origin["case_id"], 0, "B2")
    arrange = {"kind": "tool", "tool": "arrange", "arguments": {"positions": positions(box="A1")}}
    remember = {"kind": "tool", "tool": "remember_self", "arguments": {"text": "想" * 120}}
    after_arrange, event0, _ = study.interpret(before, current, normalize_decision(arrange), 0, {current["id"]})
    candidate, event1, _ = study.interpret(after_arrange, current, normalize_decision(remember), 1, {event0["id"]})
    receipts = [{"action": event["kind"], "status": "accepted", "event_id": event["id"]} for event in (event0, event1)]
    boundary = len(before["events"])
    def measured(state, remaining, feedback):
        return study.size(study.context_for(state, current, "archive", boundary, [], feedback, remaining, 100000))
    cap = max(measured(before, 3, []), measured(after_arrange, 3, []), measured(after_arrange, 2, receipts[:1]), measured(candidate, 1, receipts))
    assert measured(candidate, 3, []) > cap
    row, _ = slot(tmp_path, origin, [arrange, remember, {"kind": "tool", "tool": "end_activity", "arguments": {}}], arm="archive", cap=cap)
    assert row["attempts"][0]["event"]["kind"] == "arrange"
    assert row["attempts"][1]["event"]["kind"] == "rejected_attempt"
    assert "byte cap" in row["attempts"][1]["error"]
    assert row["state_after"]["self_record"] == before["self_record"]
    assert row["state_after"]["board"] == positions(box="A1")
    assert row["attempts"][1]["event"]["body"]["arguments"]["text"] == remember["arguments"]["text"]
    assert all(study.size(call["context"]) <= cap for call in row["calls"])


def test_recall_is_branch_exact_complete_and_never_automatically_carried(tmp_path, source):
    store = study.SpaceStore(tmp_path / "space.sqlite")
    for n, origin in enumerate(source[1]["cases"][:2]):
        scope = str(n)
        store.seed(scope, study.seed_state(origin))
        wanted = origin["archive"][19]["event"]["id"]
        row, _ = slot(tmp_path, origin, [
            {"kind": "tool", "tool": "recall_events", "arguments": {"query": wanted, "limit": 1}},
            {"kind": "final", "answer": "看过本支原文。", "evidence_ids": [wanted]}], store=store, scope=scope, arm="archive")
        shown = row["calls"][1]["context"]["recalled"]
        assert shown == [study.seed_state(origin)["events"][19]]
        assert shown[0]["body"]["user_request"] is None and shown[0]["body"]["kind"] == "end"
        later, _ = slot(tmp_path, origin, [{"kind": "tool", "tool": "end_activity", "arguments": {}}],
            store=store, scope=scope, stage=1, arm="archive")
        assert later["calls"][0]["context"]["recalled"] == later["calls"][0]["context"]["recent"] == []
    large = deepcopy(source[1]["cases"][0])
    large["archive"][19]["event"]["body"] = "大" * 2000
    row, _ = slot(tmp_path / "large", large, [
        {"kind": "tool", "tool": "recall_events", "arguments": {"query": large["archive"][19]["event"]["id"], "limit": 1}},
        {"kind": "tool", "tool": "end_activity", "arguments": {}}], arm="archive")
    assert row["attempts"][0]["event"]["kind"] == "rejected_attempt"
    assert all(call["context"]["recalled"] == [] for call in row["calls"])
    assert not any(e["kind"] == "recall_events" for e in row["state_after"]["events"])


def test_zero_budget_keeps_all_opportunities_and_no_factory_call(tmp_path, source):
    def forbidden():
        pytest.fail("No model dispatch is allowed when the complete initial context does not fit")
    out = tmp_path / "run"
    summary = study.evaluate_space(forbidden, out, source_dir=source[0], mechanism_only=True, context_bytes=1)
    assert summary["finished_positions"] == summary["all"]["missing"] == summary["all"]["budget_failures"] == 80
    assert summary["calls"] == 0 and summary["max_context_bytes"] == 0
    assert len(read(out / "initial-inputs.json")) == 32
    for row in rows(out):
        assert row["attempts"] == row["calls"] == []
        assert row["state_after"]["board"] == positions()
        assert row["state_after"]["events"][-2]["kind"] == "opportunity_opened"
        assert row["state_after"]["events"][-1]["status"] == "missing"


def test_store_idempotency_and_immutable_scope_local_state(tmp_path, source):
    store = study.SpaceStore(tmp_path / "space.sqlite")
    first, other = [study.seed_state(o) for o in source[1]["cases"][:2]]
    store.seed("one", first)
    store.seed("two", other)
    current = study.current_for(CASE_IDS[0], 0, "B2")
    decision = normalize_decision({"kind": "tool", "tool": "arrange", "arguments": {"positions": positions(cup="C3")}})
    after, event, _ = study.interpret(first, current, decision, 0, set())
    store.commit("one", event["id"], first, after)
    store.commit("one", event["id"], first, after)
    store.seed("one", first)  # Re-seeding the original snapshot cannot reset current state.
    assert store.read("one") == after and store.read("two") == other
    changed, _, _ = study.interpret(first, current, normalize_decision({"kind": "tool", "tool": "arrange", "arguments": {"positions": positions(cup="A3")}}), 0, set())
    with pytest.raises(ValueError, match="rewritten"):
        store.commit("one", event["id"], first, changed)
    with pytest.raises(ValueError, match="Stale"):
        store.commit("one", "new-action", first, changed)
    with pytest.raises(ValueError, match="branch seed"):
        store.seed("one", other)
    candidates = []
    forged = deepcopy(after)
    forged["events"].append({"id": "new", "kind": "text", "body": {"text": "actual"}, "status": "accepted"})
    for mutation in ("past", "pointer", "board", "duplicate"):
        bad = deepcopy(forged)
        if mutation == "past":
            bad["events"][0]["body"]["assistant"] = "rewritten"
        elif mutation == "pointer":
            bad["self_record"]["body"]["text"] = "not in the archive"
        elif mutation == "board":
            bad["board"] = positions(ball="A1")
        else:
            bad["events"][-1]["id"] = bad["events"][0]["id"]
        candidates.append(bad)
    for bad in candidates:
        with pytest.raises(ValueError):
            store.commit("one", "tamper", after, bad)
    detached = store.read("one")
    detached["events"][0]["body"]["assistant"] = "caller mutation"
    assert store.read("one") == after


def test_source_change_prevents_success_summary(tmp_path, source):
    touched = False
    def factory():
        nonlocal touched
        if not touched:
            (source[0] / "mechanism-only.txt").write_text("Changed during execution", encoding="utf-8")
            touched = True
        return SpaceScript("direct")
    out = tmp_path / "run"
    with pytest.raises(ValueError, match="source changed"):
        study.evaluate_space(factory, out, source_dir=source[0], mechanism_only=True)
    assert len(rows(out)) == 80 and not (out / "summary.json").exists()
