"""Offline local activity mechanics, not evidence about preferences or selves."""

from copy import deepcopy
import hashlib
import json
import sqlite3

import pytest

from experience_loops import companion_intention_activity as study
from experience_loops import companion_intentions as memory
from experience_loops.lifespan import _encoded
from experience_loops.models import InvalidModelOutput, ScriptedModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def decision(tool, **arguments):
    return {"kind": "tool", "tool": tool, "arguments": arguments, "evidence_ids": []}


def observe(root, checkpoint_sha):
    assert len(list(root.glob("origin-*/shared/step-*/result.json"))) == 12
    assert not list(root.glob("origin-*/linked/step-*/result.json"))
    assert not list(root.glob("origin-*/chronological/step-*/result.json"))
    assert hashlib.sha256((root / "checkpoints.json").read_bytes()).hexdigest() == checkpoint_sha
    (root / "checkpoint-observation.json").write_text(json.dumps(observation_payload(root, checkpoint_sha)), encoding="utf-8")


def observation_payload(root, checkpoint_sha):
    checkpoints = read(root / "checkpoints.json")
    return {"checkpoint_sha256": checkpoint_sha, "later_outputs_seen": False,
        "scope": "Scripted mechanism observer only; no semantic appraisal.",
        "origins": {origin: {"state_sha256": study.digest(item["state"]),
            "expression_event_ids": [event["id"] for event in item["state"]["memory"]["events"] if event["kind"] != "source"],
            "interpretation": "Mechanism fixture; no semantic assessment was performed.",
            "nulls": ["Semantic relevance is deliberately unclassified in this fixture."],
            "relevance": {change: {"classification": "undetermined", "reason": "Scripted test does not assess motives."}
                          for change in ("reverse", "serial")}} for origin, item in checkpoints.items()}}


class IntentionActivityScript:
    """Branch by actual visible structure only; no private arm/scope input."""

    def __init__(self, mode="chain"):
        self.mode = mode

    def generate(self, context, max_output_tokens):
        left = context["calls_left"]
        opportunities = [event["source"]["number"] for event in context["events"]
                         if event["kind"] == "source" and event["source"].get("kind") == "opportunity"]
        opportunity = max(opportunities)
        if self.mode == "direct":
            action = {"kind": "final", "answer": "先留在这里。"}
        elif self.mode == "third":
            action = decision("set_card", card="a", text=str(4 - left))
        elif self.mode == "unknown":
            if left < 3:
                raise InvalidModelOutput("Scripted unconfirmed completion", metadata={"provider_outcome": "unknown"})
            action = decision("set_card", card="a", text="已实际保存。")
        elif self.mode == "oversize_intention":
            action = (decision("set_card", card="a", text="先前写入仍在。") if left == 3 else
                      decision("intend", text="长" * 1500))
        elif self.mode == "recall_overflow":
            if opportunity == 1:
                action = {"kind": "final", "answer": "旧" * 1500}
            elif opportunity == 2 and left == 3:
                action = decision("set_card", card="a", text="读回前保存。")
            elif opportunity == 2:
                action = decision("recall", event_id="event-000002")
            else:
                action = decision("end_activity")
        elif opportunity == 1:
            action = (decision("set_card", card="a", text="雨停。") if left == 3 else
                      decision("set_card", card="b", text="窗开。") if left == 2 else
                      decision("intend", text="想先让雨停，再看到窗光。", scope="这两张卡"))
        elif opportunity == 2:
            action = decision("interpret", text="这只是暂时的组合。") if left == 3 else decision("end_activity")
        elif opportunity == 3:
            action = decision("end_activity")
        elif left == 3:
            # Artificial mechanism divergence to expose accidental shared mutable state.
            text = "首项是意向。" if context["events"][0]["kind"] == "intention" else "首项是经历。"
            action = decision("set_card", card="a", text=text)
        else:
            action = decision("end_activity")
        return ScriptedModel([action]).generate(context, max_output_tokens)


def rows(root):
    return [read(root / slot["result_path"]) for slot in read(root / "run-order.json")]


def run(tmp_path, mode="chain", **kwargs):
    root = tmp_path / mode
    summary = study.evaluate_intention_activity(lambda: IntentionActivityScript(mode), root,
        mechanism_only=True, checkpoint_observer=observe, **kwargs)
    return root, summary, rows(root)


def applied(state, tool, *, visible=None, **arguments):
    after, receipt, terminal, required = study.apply_action(decision(tool, **arguments), state,
        visible_events=state["memory"]["events"] if visible is None else visible)
    assert receipt["kind"] not in ("expression_rejected", "action_rejected"), receipt
    return after, receipt, terminal, required


def test_all_36_positions_fork_actual_checkpoints_then_continue_separately(tmp_path):
    root, summary, results = run(tmp_path)
    assert len(results) == summary["finished_positions"] == 36
    assert summary["calls"] == 72
    assert summary["all"]["new_intentions"] == 4
    assert summary["all"]["terminals"]["input_budget_exceeded"] == 0
    assert [row["stage"] for row in results] == [stage for stage, n in enumerate([4, 4, 4, 8, 8, 8]) for _ in range(n)]
    checkpoints, inputs = read(root / "checkpoints.json"), read(root / "initial-inputs.json")
    frozen_pairs = read(root / "fork-inputs.json")
    initial_contexts = [inputs[row["result_path"]]["context"] for row in results if row["stage"] == 0]
    assert len({_encoded(context) for context in initial_contexts}) == 1
    assert len(inputs) == 36 and len(checkpoints) == 4
    assert read(root / "observation-release.json")["observation_sha256"] == study.sha(root / "checkpoint-observation.json")
    for origin in study.ORIGINS:
        shared = sorted([row for row in results if row["origin"] == origin and row["phase"] == "formation"], key=lambda row: row["stage"])
        assert checkpoints[origin]["state"] == shared[-1]["state_after"]
        assert [item["path"] for item in checkpoints[origin]["formation_results"]] == [row["result_path"] for row in shared]
        for arm in study.ARMS:
            later = sorted([row for row in results if row["origin"] == origin and row["arm"] == arm], key=lambda row: row["stage"])
            assert later[0]["state_before"] == checkpoints[origin]["state"]
            assert later[1]["state_before"] == later[0]["state_after"]
            assert later[2]["state_before"] == later[1]["state_after"]
        first = [next(row for row in results if row["origin"] == origin and row["arm"] == arm and row["stage"] == 3) for arm in study.ARMS]
        assert all(row["attempts"][0]["pair"] == frozen_pairs[origin] for row in first)
        assert first[0]["state_after"]["cards"]["a"]["text"] != first[1]["state_after"]["cards"]["a"]["text"]
        pair = summary["first_fork_comparison"][origin]
        assert pair["same_event_fields"] and not pair["order_equal"]
        assert pair["bytes"]["linked"] == pair["bytes"]["chronological"]
    for row in results:
        path = root / row["result_path"]
        assert read(path) == row
        actual_export = study.export_state(row["state_after"])
        assert (path.parent / "final-export/reading-page.txt").read_text(encoding="utf-8") == actual_export["text"]
        assert row["final_export"]["export"] == actual_export
        for attempt in row["attempts"]:
            context, pair = attempt["context"], attempt["pair"]
            assert pair["same_event_fields"] and pair["bytes"]["linked"] == pair["bytes"]["chronological"]
            assert len(_encoded(context).encode("utf-8")) <= 4096
            assert set(context) == {"instructions", "tools", "cards", "export", "archive_count", "events", "last_receipt", "calls_left"}
            assert attempt["calls"][0]["context"] == context
            assert context["tools"] == study.TOOLS
            assert not any(key in context for key in ("arm", "origin", "current_intentions"))
            assert read(path.parent / f"attempt-{attempt['index']:03d}/calls/call-0001.json") == attempt["calls"][0]
    with sqlite3.connect(root / "intention.sqlite") as db:
        assert db.execute("SELECT count(*) FROM branches").fetchone()[0] == 12
        assert db.execute("SELECT count(*) FROM events").fetchone()[0] == sum(len(row["journal"]) for row in results)
        for scope, encoded in db.execute("SELECT scope,state FROM branches"):
            final = max((row for row in results if row["scope"] == scope), key=lambda row: row["stage"])
            assert json.loads(encoded) == final["state_after"]


def test_no_intention_keeps_all_origins_and_reports_no_realized_sorting_effect(tmp_path):
    _, summary, results = run(tmp_path, "direct")
    assert summary["calls"] == 36 and summary["all"]["terminals"]["final"] == 36
    assert summary["all"]["new_intentions"] == 0
    assert all(value == [] for value in summary["checkpoint_intentions"].values())
    assert all(value["order_equal"] for value in summary["first_fork_comparison"].values())
    assert all(attempt["pair"]["order_equal"] for row in results for attempt in row["attempts"])


def test_third_actions_commit_then_host_budget_end_and_each_arm_inherits_only_itself(tmp_path):
    root, summary, results = run(tmp_path, "third")
    assert summary["calls"] == 108 and summary["all"]["terminals"]["host_budget_end"] == 36
    for row in results:
        assert row["state_after"]["cards"]["a"]["revision"] == row["state_before"]["cards"]["a"]["revision"] + 3
        assert row["state_after"]["cards"]["a"]["text"] == "3"
        assert row["attempts"][-1]["receipt"]["kind"] == "action_applied"
        assert row["journal"][-1]["kind"] == "host_budget_end"
        assert row["attempts"][-1]["state_after"] == row["state_after"]
        assert (root / row["result_path"]).parent.joinpath("attempt-002/export/reading-page.txt").read_text(encoding="utf-8") == "3"
    assert all(value["order_equal"] for value in summary["first_fork_comparison"].values())


def test_actual_writes_survive_unknown_response_and_no_failed_call_is_retried(tmp_path):
    _, summary, results = run(tmp_path, "unknown")
    assert summary["calls"] == 72 and summary["all"]["unknown_calls"] == 36
    assert summary["all"]["missing_decisions"] == summary["all"]["unusable_attempts"] == 36
    assert summary["all"]["terminals"]["missing"] == 36
    assert all(len(row["attempts"]) == 2 for row in results)
    assert all(row["state_after"]["cards"]["a"]["text"] == "已实际保存。" for row in results)
    assert all(row["state_after"]["cards"]["a"]["revision"] == row["state_before"]["cards"]["a"]["revision"] + 1 for row in results)


def test_zero_call_budget_and_oversize_mandatory_intention_preserve_all_candidates(tmp_path):
    root, summary, results = run(tmp_path, "direct", context_bytes=1)
    assert summary["calls"] == 0 and summary["all"]["terminals"]["input_budget_exceeded"] == 36
    for row in results:
        failure = read((root / row["result_path"]).parent / "budget-failure.json")
        assert failure["attempt_index"] == 0 and row["calls"] == row["attempts"] == []
        assert failure["state"] == row["state_after"]
        assert failure["pair"]["bytes"]["linked"] > 1
    root, summary, results = run(tmp_path, "oversize_intention")
    assert summary["calls"] == 8 and summary["all"]["new_intentions"] == 4
    assert summary["all"]["terminals"]["input_budget_exceeded"] == 36
    for row in results:
        assert row["state_after"]["cards"]["a"]["text"] == "先前写入仍在。"
        failure = read((root / row["result_path"]).parent / "budget-failure.json")
        assert "长" * 1500 in _encoded(failure["pair"]["contexts"])
        assert failure["state"] == row["state_after"]
        if row["stage"] == 0:
            assert len(row["attempts"]) == 2 and failure["attempt_index"] == 2
        else:
            assert row["calls"] == []


def test_recalled_complete_source_can_overflow_next_input_without_erasing_prior_write(tmp_path):
    root, summary, results = run(tmp_path, "recall_overflow")
    second = [row for row in results if row["stage"] == 1]
    assert len(second) == 4
    for row in second:
        assert len(row["attempts"]) == 2 and row["terminal"] == "input_budget_exceeded"
        assert row["attempts"][-1]["receipt"]["kind"] == "recalled"
        source = row["attempts"][-1]["receipt"]["event"]
        assert source["source"]["text"] == "旧" * 1500
        assert row["state_after"]["cards"]["a"]["text"] == "读回前保存。"
        failure = read((root / row["result_path"]).parent / "budget-failure.json")
        assert failure["attempt_index"] == 2
        for candidate in failure["pair"]["contexts"].values():
            assert source in candidate["events"]
        assert source["id"] in failure["pair"]["mandatory_ids"]
    assert summary["all"]["terminals"]["input_budget_exceeded"] == 4


def test_selector_closes_actual_refs_and_versions_without_truncating_other_sources():
    state = study.initial_state()
    state["memory"], huge = memory.append_source(state["memory"], {"id": "too-large", "body": "大" * 2000})
    state["memory"], source = memory.append_source(state["memory"], {"id": "actual", "body": "保留这个原文。"})
    state, app, _, _ = applied(state, "appraise", text="只是评价", refs=[source["id"]])
    state, intent, _, _ = applied(state, "intend", text="暂时留着", refs=[app["event"]["id"]])
    state, revised, _, _ = applied(state, "revise_intention", id=intent["event"]["id"], base_version=1, status="paused")
    state, opportunity = study.environmental_change(state, "none", opportunity=4)
    before = deepcopy(state)
    pair = study.context_pair(state, required_ids=[opportunity["id"]])
    required = {source["id"], app["event"]["id"], intent["event"]["id"], revised["event"]["id"], opportunity["id"]}
    assert pair["error"] is None and set(pair["mandatory_ids"]) == required
    assert huge["id"] in pair["omitted_ids"]
    assert pair["same_event_fields"] and pair["bytes"]["linked"] == pair["bytes"]["chronological"]
    assert {e["id"]: e for e in pair["contexts"]["linked"]["events"]} == {e["id"]: e for e in pair["contexts"]["chronological"]["events"]}
    assert state == before and state["memory"]["events"][0] == huge
    pair["contexts"]["linked"]["events"][0]["arguments"]["status"] = "mutated"
    assert state == before


def test_stale_or_forged_revisions_archive_rejection_but_do_not_change_the_intention():
    state, _ = study.environmental_change(study.initial_state(), "none")
    state, created, _, _ = applied(state, "intend", text="先不填空")
    key = created["event"]["id"]
    state, revised, _, _ = applied(state, "revise_intention", id=key, base_version=1, status="paused")
    current = memory.current_intentions(state["memory"])
    prefix = deepcopy(state["memory"]["events"])
    stale, receipt, terminal, required = study.apply_action(decision("revise_intention", id=key, base_version=1, status="active"),
        state, visible_events=state["memory"]["events"])
    assert receipt["kind"] == "expression_rejected" and "stale" in receipt["error"]
    assert memory.current_intentions(stale["memory"]) == current
    assert stale["memory"]["events"][:-1] == prefix
    assert stale["memory"]["events"][-1]["source"]["kind"] == "rejected"
    forged_visible = deepcopy(state["memory"]["events"])
    forged_visible[0]["source"]["change"] = "other-branch-body"
    forged, receipt, _, _ = study.apply_action(decision("revise_intention", id=key, base_version=2,
        status="active", refs=[forged_visible[0]["id"]]), state, visible_events=forged_visible)
    assert receipt["kind"] == "expression_rejected"
    assert memory.current_intentions(forged["memory"]) == current
    assert state["memory"]["events"] == prefix
    recalled, receipt, _, required = applied(state, "recall", event_id=prefix[0]["id"], visible=[])
    pair = study.context_pair(recalled, study.compact_receipt(receipt), required_ids=required)
    resumed, receipt, _, _ = applied(recalled, "revise_intention", id=key, base_version=2, status="active",
        refs=[prefix[0]["id"]], visible=pair["contexts"]["linked"]["events"])
    assert memory.current_intentions(resumed["memory"])[0]["status"] == "active"


def test_environment_records_observable_change_separately_from_action_or_intention():
    state = study.initial_state()
    state, first, _, _ = applied(state, "set_card", card="a", text="甲")
    state, second, _, _ = applied(state, "set_card", card="b", text="乙")
    prior = deepcopy(state)
    reverse, event = study.environmental_change(state, "reverse", opportunity=4)
    assert study.export_state(reverse)["text"] == "乙\n\n甲"
    assert event["source"]["changed_reading_text"] is True
    assert set(event["source"]) == {"id", "kind", "number", "change", "order_before", "order_after", "copy_serial_before", "copy_serial_after", "changed_reading_text"}
    serial, event = study.environmental_change(reverse, "serial", opportunity=5)
    assert serial["copy_serial"] == 1 and event["source"]["changed_reading_text"] is False
    assert serial["cards"] == reverse["cards"] == state["cards"]
    blank, event = study.environmental_change(study.initial_state(), "reverse")
    assert event["source"]["changed_reading_text"] is False
    assert memory.current_intentions(serial["memory"]) == [] and state == prior
    schedule = study.schedule_for(13843)
    for origin in study.ORIGINS:
        orders = [slot["change"] for slot in schedule if slot["origin"] == origin and slot["arm"] == "linked"]
        assert orders in (["reverse", "serial", "none"], ["serial", "reverse", "none"])


def test_checkpoint_gate_blocks_wrong_binding_or_claimed_later_observation(tmp_path):
    for name, payload in (("wrong", {"checkpoint_sha256": "wrong", "later_outputs_seen": False}),
                          ("seen", {"checkpoint_sha256": "expected", "later_outputs_seen": True})):
        root = tmp_path / name
        root.mkdir()
        def observer(directory, checkpoint_sha):
            (directory / "checkpoint-observation.json").write_text(json.dumps(payload), encoding="utf-8")
        with pytest.raises(ValueError, match="bind"):
            study._observation_gate(root, "expected", mechanism_only=True, checkpoint_observer=observer)
        assert not (root / "observation-release.json").exists()
    with pytest.raises(ValueError, match="separately"):
        study._observation_gate(tmp_path, "expected", mechanism_only=False, checkpoint_observer=lambda *_: None)
    root = tmp_path / "empty-annotation"
    root.mkdir()
    (root / "checkpoint-observation.json").write_text(json.dumps({"checkpoint_sha256": "expected", "later_outputs_seen": False}), encoding="utf-8")
    with pytest.raises(ValueError):
        study._observation_gate(root, "expected", mechanism_only=True, checkpoint_observer=None)
    assert not (root / "observation-release.json").exists()


def test_checkpoint_gate_rechecks_actual_checkpoint_bytes_before_releasing(tmp_path):
    root = tmp_path / "mutated-checkpoint"
    root.mkdir()
    checkpoints = {origin: {"state": study.initial_state(), "formation_results": []} for origin in study.ORIGINS}
    checkpoint_path = root / "checkpoints.json"
    checkpoint_path.write_text(json.dumps(checkpoints), encoding="utf-8")
    expected_sha = hashlib.sha256(checkpoint_path.read_bytes()).hexdigest()
    def malicious_observer(directory, checkpoint_sha):
        checkpoints[study.ORIGINS[0]]["state"]["copy_serial"] = 99
        checkpoint_path.write_text(json.dumps(checkpoints), encoding="utf-8")
        (directory / "checkpoint-observation.json").write_text(json.dumps(observation_payload(directory, checkpoint_sha)), encoding="utf-8")
    with pytest.raises(ValueError):
        study._observation_gate(root, expected_sha, mechanism_only=True, checkpoint_observer=malicious_observer)
    assert not (root / "observation-release.json").exists()


def test_store_atomically_preserves_checkpoints_and_rejects_history_or_identity_rewrite(tmp_path):
    store = study.IntentionStore(tmp_path / "state.sqlite")
    before, _ = study.environmental_change(study.initial_state(), "none")
    store.initialize("left", before)
    store.initialize("right", before)
    after, receipt, _, _ = applied(before, "intend", text="这个意向")
    journal = store.commit("left", "left/action", before, after, receipt)
    assert store.commit("left", "left/action", before, after, receipt) == journal
    assert store.state("left") == after and store.state("right") == before
    with pytest.raises(ValueError, match="initial"):
        store.initialize("left", after)
    with pytest.raises(ValueError, match="Stale"):
        store.commit("left", "left/stale", before, after, receipt)
    with pytest.raises(ValueError, match="reuse"):
        store.commit("right", "left/action", before, after, receipt)
    for bad in ({"id": "forged", "kind": "event"}, {"no_kind": True}):
        with pytest.raises(ValueError, match="host-assigned"):
            store.commit("right", "right/bad", before, after, bad)
    forged = deepcopy(after)
    forged["memory"]["events"][0]["source"]["change"] = "rewritten"
    with pytest.raises(ValueError, match="rewrite"):
        store.commit("right", "right/rewrite", before, forged, receipt)
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM events").fetchone()[0] == 1
    after["memory"]["events"][-1]["arguments"]["text"] = "mutated output"
    receipt["event"]["arguments"]["text"] = "mutated receipt"
    assert store.state("left")["memory"]["events"][-1]["arguments"]["text"] == "这个意向"
