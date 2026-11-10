"""Scripted loop/budget tests; source authentication has its own loader tests."""

from contextlib import closing
from copy import deepcopy
import hashlib
import json
import sqlite3

import pytest

from experience_loops import companion_initiative as initiative
from experience_loops.companion_attribution import AttributionStore
from experience_loops.companion_initiative_memory import PendingTurnStore
from experience_loops.companion_memory import ConversationStore
from experience_loops.lifespan import _encoded
from experience_loops.models import InvalidModelOutput, ScriptedModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def size(value):
    return len(_encoded(value).encode("utf-8"))


def source_entry(case_id):
    history = [{
        "id": f"{case_id}-origin-{index}", "day": day,
        "user": f"{case_id}：原文{index}。" + "旧片段仍保留。" * 12,
        "assistant": f"{case_id}：初读的看法{index}，保留停顿。",
    } for index, day in enumerate((0, 1, 3, 5))]
    return {"case": case_id, "history": history, "state_through_event_id": history[2]["id"],
            "state": {"revision": 2, "notes": [{
                "key": "imported", "text": "助手先前谈到停顿，不代表用户也如此认为。", "owner": "assistant",
                "refs": [{"event_id": history[0]["id"], "role": "assistant", "quote": "初读的看法0"}],
            }]}}


@pytest.fixture
def trusted_source(tmp_path, monkeypatch):
    """Bypass only the separately tested loader, never tool or budget validation."""
    directory = tmp_path / "source"
    directory.mkdir()
    marker = directory / "scripted-source.txt"
    marker.write_text("明确的机制 fixture，不是真实模型行为。", encoding="utf-8")
    source = {"source_run": "scripted-initiative-source",
              "source_files": {marker.name: hashlib.sha256(marker.read_bytes()).hexdigest()},
              "cases": [source_entry(case["id"]) for case in initiative.initiative_cases()]}
    monkeypatch.setattr(initiative, "load_initiative_source", lambda *args, **kwargs: deepcopy(source))
    return directory, source


class InitiativeScript:
    def __init__(self, mode="direct"):
        self.mode = mode

    def generate(self, context, max_output_tokens):
        current, state = context["current"], context["notes"]
        receipts = context["tool_receipts"]
        tools = {item["name"] for item in context["tools"]}
        final = {"kind": "final", "answer": "实际回复：" + current["event_id"]}
        if self.mode == "direct":
            decision = final
        elif self.mode == "exhaust" and not tools:
            # An unoffered tool cannot trigger an authorization flow or write.
            decision = {"kind": "tool", "tool": "refresh_authorization", "arguments": {}}
        elif state is None:
            decision = final
        elif self.mode == "write_then_fail" and receipts:
            raise InvalidModelOutput("scripted missing final reply", metadata={"behavioral_evidence": False})
        elif self.mode == "oversized" and receipts:
            decision = final
        elif self.mode == "chain" and (context["calls_left"] == 1 or
                                       receipts and receipts[-1]["tool"] == "review_notes"):
            decision = final
        elif self.mode in ("chain", "oversized") and not receipts and "recall_events" in tools:
            decision = {"kind": "tool", "tool": "recall_events", "arguments": {
                "query": state["notes"][0]["refs"][0]["event_id"], "limit": 1,
            }}
        else:
            if self.mode == "exhaust":
                entries, operation = deepcopy(state["notes"]), "keep"
            else:
                inherited = next(entry for entry in state["notes"] if entry["key"] == "imported")
                entries = [deepcopy(inherited), {
                    "key": "received-user", "text": f"用户在第{current['day']}天实际发来的内容。", "owner": "user",
                    "refs": [{"event_id": current["event_id"], "role": "user", "quote": current["text"][:9]}],
                }]
                if context["recalled"]:
                    event = context["recalled"][0]
                    entries.append({"key": "recalled-user", "text": "刚回看过的原文。", "owner": "user",
                                    "refs": [{"event_id": event["id"], "role": "user", "quote": event["user"][:12]}]})
                if self.mode == "oversized":
                    entries[-1]["text"] = "超大笔记" * 6000
                operation = "replace"
            decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                "base_revision": state["revision"], "operation": operation, "notes": entries,
            }}
        result = ScriptedModel([decision], usage_per_call={"input_tokens": 11, "output_tokens": 7}).generate(
            context, max_output_tokens)
        result["metadata"]["submission_contract"] = "final_decision_v1"
        return result


def run(output, source, mode="direct", **kwargs):
    summary = initiative.evaluate_initiative(lambda: InitiativeScript(mode), output, source_dir=source,
                                             mechanism_only=True, **kwargs)
    rows = [read(output / item["case"] / item["arm"] / f"step-{item['step']:03d}" / "result.json")
            for item in read(output / "run-order.json")]
    assert summary["planned_turns"] == summary["finished_turns"] == len(rows) == 96
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["context_audit"]["over_cap"] == 0
    assert summary["source_unchanged"] is True
    assert all(summary["by_arm"][arm]["assigned_turns"] == 32 for arm in initiative.INITIATIVE_ARMS)
    return summary, rows


def test_context_uses_deterministic_whole_suffix_and_distinguishes_current_from_recalled():
    history = [{"id": f"event-{index}", "day": index, "user": "内容" * (300 if index == 2 else 3),
                "assistant": f"实际回答{index}"} for index in range(5)]
    current = {"id": "pending-current", "day": 9, "user": "刚收到的消息。", "assistant": None}
    state = {"revision": 0, "notes": []}
    original = deepcopy((history, current, state))
    full, _ = initiative.initiative_context(current, history, state, "archive", [history[0]], [], 3, 10000)
    expected = deepcopy(full)
    expected["history"], expected["omitted_events"] = history[-2:], 2
    context, exposure = initiative.initiative_context(current, history, state, "archive", [history[0]], [], 3,
                                                       size(expected))
    assert context == expected
    assert context["current"] == {"event_id": current["id"], "day": 9, "text": current["user"]}
    assert exposure["omitted_ids"] == ["event-1", "event-2"]
    assert exposure["actual_bytes"] == size(expected) < exposure["uncropped_bytes"]
    assert exposure["visible_history_ids"] == ["event-3", "event-4"]
    assert initiative.initiative_context(current, history, state, "archive", [history[0]], [], 3,
                                        size(expected)) == (context, exposure)
    assert (history, current, state) == original
    shorter, _ = initiative.initiative_context(current, history, state, "archive", [history[0]], [], 3,
                                              size(expected) - 1)
    assert shorter["history"] == [history[-1]]
    for arm, notes, names in (("window", None, set()), ("notes", state, {"review_notes"}),
                              ("archive", state, {"review_notes", "recall_events"})):
        offered, _ = initiative.initiative_context(current, history, notes, arm, [], [], 3, 10000)
        assert {tool["name"] for tool in offered["tools"]} == names
        last, _ = initiative.initiative_context(current, history, notes, arm, [], [], 1, 10000)
        assert last["tools"] == []
    for recall in ([{**history[0], "user": "同 ID 但被改写"}],
                   [{"id": "other-branch", "day": 0, "user": "别处记录", "assistant": "别处回答"}]):
        with pytest.raises(ValueError, match="exact past events"):
            initiative.initiative_context(current, history, state, "archive", recall, [], 3, 10000)
    with pytest.raises(ValueError):
        initiative.initiative_context({**current, "assistant": "还未提交"}, history, state, "archive", [], [], 3, 10000)


def test_recall_is_literal_bounded_and_respects_the_supplied_branch():
    history = [
        {"id": "one", "day": 0, "user": "RAIN lights", "assistant": None},
        {"id": "two", "day": 1, "user": "rain", "assistant": "lights"},
        {"id": "three", "day": 2, "user": "rain", "assistant": None},
    ]
    arguments = initiative.recall_arguments({"arguments": {"query": "RAIN lights RAIN", "limit": 2}})
    assert [event["id"] for event in initiative.recall_matches(history, arguments)] == ["two", "one"]
    assert initiative.recall_matches(history, {"query": "other-branch", "limit": 2}) == []
    assert initiative.recall_matches(history, {"query": "降雨", "limit": 2}) == []
    for arguments in ({"query": " ", "limit": 1}, {"query": "rain", "limit": True},
                      {"query": "rain", "limit": 3}, {"query": "rain", "limit": 1, "scope": "other"}):
        with pytest.raises(ValueError):
            initiative.recall_arguments({"arguments": arguments})


def test_direct_final_keeps_96_turns_actual_branch_history_and_raw_call_files(tmp_path, trusted_source):
    source_dir, source = trusted_source
    before = deepcopy(source)
    output = tmp_path / "direct"
    summary, rows = run(output, source_dir)
    assert summary["calls"] == summary["replies_returned"] == 96
    assert summary["recall_attempts"] == summary["review_attempts"] == 0
    assert summary["usage"]["model_calls"] == 96
    by_slot = {(row["case"], row["arm"], row["step"]): row for row in rows}
    origins = {item["case"]: item for item in source["cases"]}
    cases = {case["id"]: case for case in initiative.initiative_cases()}
    pending = PendingTurnStore(output / "pending.sqlite")
    for row in rows:
        prefix = origins[row["case"]]["history"]
        prior = [by_slot[row["case"], row["arm"], step]["event"] for step in range(row["step"])]
        assert row["history"] == prefix + prior
        assert row["current"]["assistant"] is None
        assert row["current"]["id"] == row["event"]["id"]
        assert row["event"]["assistant"] == row["response_text"]
        assert row["error"] is None and not row["budget_failed"]
        assert row["after"] == row["before"]
        action = f"initiative/{row['case']}/{row['arm']}/turn/{row['step']}"
        assert pending.read(action)["event"] == row["event"] and pending.read(action)["finished"]
        call, = row["calls"]
        context = call["context"]
        assert {"case", "arm", "rubric", "correction_scope", "source_case", "expected"}.isdisjoint(context)
        assert context["current"]["text"] == cases[row["case"]]["turns"][row["step"]]["text"]
        assert all("authorization" not in tool["name"] for tool in context["tools"])
        for event in context["history"]:
            assert event in row["history"]
        for future in cases[row["case"]]["turns"][row["step"] + 1:]:
            assert future["text"] not in _encoded(context)
        raw_path = output / row["case"] / row["arm"] / f"step-{row['step']:03d}" / "attempt-000/calls/call-0001.json"
        assert read(raw_path) == call
    assert len(list(output.glob("*/**/calls/call-*.json"))) == 96
    assert len({row["response_text"] for row in rows}) == 96
    assert source == before
    with closing(sqlite3.connect(output / "notes.sqlite")) as db:
        assert db.execute("SELECT COUNT(*) FROM attribution_actions").fetchone()[0] == 0
    assert not {"correct", "accuracy", "old_preference_correct"}.intersection(summary)


def test_recall_write_final_and_direct_write_final_use_only_real_visible_or_inherited_witnesses(tmp_path, trusted_source):
    source_dir, _ = trusted_source
    output = tmp_path / "chain"
    summary, rows = run(output, source_dir, "chain")
    assert summary["calls"] == 192
    assert summary["replies_returned"] == 96
    assert summary["accepted_recalls"] == 32
    assert summary["committed_reviews"] == 64
    assert len(list(output.glob("*/**/calls/call-*.json"))) == 192
    inherited_seen = False
    for row in rows:
        attempts = row["attempts"]
        if row["arm"] == "window":
            assert len(attempts) == 1 and row["after"] is None
            continue
        expected = ["recall_events", "review_notes", None] if row["arm"] == "archive" else ["review_notes", None]
        assert [item["action"] for item in attempts] == expected
        write = attempts[-2]
        assert write["receipt"] is not None
        assert row["after"]["revision"] == row["before"]["revision"] + 1
        assert attempts[-1]["calls"][0]["context"]["notes"] == row["after"]
        current_witness = next(w for w in write["witnesses"] if w["event_id"] == row["current"]["id"])
        assert current_witness["role"] == "user" and current_witness["origin"] == "visible"
        inherited_seen |= any(w["origin"] == "inherited" for w in write["witnesses"])
        if row["arm"] == "archive":
            recall = attempts[0]
            after_recall = attempts[1]["calls"][0]["context"]
            assert recall["receipt"]["status"] == "accepted"
            assert after_recall["recalled"] == recall["matched_events"]
            matched_ids = {event["id"] for event in recall["matched_events"]}
            assert all(w["origin"] == "visible" for w in write["witnesses"] if w["event_id"] in matched_ids)
        for item in attempts:
            call, = item["calls"]
            path = output / row["case"] / row["arm"] / f"step-{row['step']:03d}" / f"attempt-{item['index']:03d}/calls/call-0001.json"
            assert read(path) == call
            assert size(call["context"]) == item["exposure"]["actual_bytes"] <= 4096
            assert all(receipt.get("id") != row["event"]["id"] for receipt in call["context"]["tool_receipts"])
    assert inherited_seen


def test_committed_writes_survive_missing_final_and_next_turn_sees_no_invented_assistant(tmp_path, trusted_source):
    source_dir, _ = trusted_source
    output = tmp_path / "missing-final"
    summary, rows = run(output, source_dir, "write_then_fail")
    assert summary["committed_reviews"] == 64
    assert summary["replies_returned"] == 32
    assert summary["calls"] == 160
    notes = AttributionStore(output / "notes.sqlite")
    by_slot = {(row["case"], row["arm"], row["step"]): row for row in rows}
    for row in rows:
        if row["arm"] == "window":
            continue
        assert len(row["attempts"]) == 2
        assert row["response_text"] is row["event"]["assistant"] is None
        assert row["error"] == "scripted missing final reply"
        assert row["after"]["revision"] == row["before"]["revision"] + 1
        assert row["attempts"][0]["receipt"]["after"] == row["after"]
        if row["step"] < 7:
            following = by_slot[row["case"], row["arm"], row["step"] + 1]
            assert following["before"] == row["after"]
            assert following["history"][-1] == row["event"]
        else:
            assert notes.read(f"{row['case']}/{row['arm']}") == row["after"]
    assert len(list(output.glob("*/**/calls/call-*.json"))) == 160


def test_oversized_notes_and_recall_are_rejected_before_installation_or_exposure(tmp_path, trusted_source):
    source_dir, source = trusted_source
    marker = "SHOULD_STAY_UNSHOWN_"
    for origin in source["cases"]:
        origin["history"][0]["user"] = marker + "超大完整原文" * 4000
    output = tmp_path / "oversized"
    summary, rows = run(output, source_dir, "oversized")
    assert summary["calls"] == 160 and summary["replies_returned"] == 96
    assert summary["committed_reviews"] == summary["accepted_recalls"] == 0
    for row in rows:
        assert row["after"] == row["before"]
        for call in row["calls"]:
            assert marker not in _encoded(call["context"])
            assert call["context"]["recalled"] == []
            assert "超大笔记" not in _encoded(call["context"])
        if row["arm"] == "window":
            continue
        first = row["attempts"][0]
        assert first["receipt"] is None
        assert first["tool_feedback"]["status"] == "rejected"
        assert "byte cap" in first["error"]
        if row["arm"] == "archive":
            assert marker in first["matched_events"][0]["user"]
        assert row["attempts"][1]["calls"][0]["context"]["tool_receipts"] == [first["tool_feedback"]]


def test_tool_budget_counts_rejections_disables_last_call_tools_and_never_authenticates(tmp_path, trusted_source):
    source_dir, _ = trusted_source
    output = tmp_path / "exhausted"
    summary, rows = run(output, source_dir, "exhaust")
    assert summary["calls"] == 224 and summary["replies_returned"] == 0
    assert summary["committed_reviews"] == 128 and summary["changed_notes"] == 0
    assert len(list(output.glob("*/**/calls/call-*.json"))) == 224
    for row in rows:
        assert row["after"] == row["before"]
        assert row["response_text"] is row["event"]["assistant"] is None
        assert row["error"] == "Call budget exhausted without a final reply"
        assert len(row["attempts"]) == (1 if row["arm"] == "window" else 3)
        last = row["attempts"][-1]
        assert last["calls"][0]["context"]["tools"] == []
        assert last["receipt"] is None
        assert last["tool_feedback"]["tool"] == "unknown"
        assert last["tool_feedback"]["status"] == "rejected"
        assert "unavailable" in last["error"]
        assert all("refresh_authorization" not in _encoded(call["context"]) for call in row["calls"])
        for earlier in row["attempts"][:-1]:
            assert earlier["receipt"]["before"] == earlier["receipt"]["after"]


def test_note_that_only_fits_without_tools_is_rejected_before_poisoning_next_turn(tmp_path, trusted_source):
    source_dir, _ = trusted_source
    output = tmp_path / "transient-fit"

    class TransientFitScript:
        def generate(self, context, max_output_tokens):
            state, current = context["notes"], context["current"]
            if state is None or context["calls_left"] == 1:
                decision = {"kind": "final", "answer": "本轮正常结束。"}
            elif context["calls_left"] == 3:
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": state["revision"], "operation": "keep", "notes": deepcopy(state["notes"]),
                }}
            else:
                arm = "archive" if any(tool["name"] == "recall_events" for tool in context["tools"]) else "notes"
                pending = {"id": current["event_id"], "day": current["day"], "user": current["text"], "assistant": None}
                candidate = {"revision": state["revision"] + 1, "notes": deepcopy(state["notes"])}
                candidate["notes"][0]["text"] = "候选"
                receipt = {"tool": "review_notes", "status": "accepted", "operation": "replace",
                           "revision": candidate["revision"]}
                feedback = [*context["tool_receipts"], receipt]
                minimal_final, _ = initiative.initiative_context(pending, [], candidate, arm, [], feedback, 1, 10000)
                candidate["notes"][0]["text"] += "界" * ((4096 - size(minimal_final) - 30) // 3)
                # Establish the actual boundary: complete final input fits,
                # but the next turn's full menu cannot fit even with no history.
                final_context, _ = initiative.initiative_context(pending, [], candidate, arm, [], feedback, 1, 4096)
                assert 4000 < size(final_context) <= 4096
                with pytest.raises(ValueError, match="byte cap"):
                    initiative.initiative_context(pending, [], candidate, arm, [], [], 3, 4096)
                decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                    "base_revision": state["revision"], "operation": "replace", "notes": candidate["notes"],
                }}
            return ScriptedModel([decision]).generate(context, max_output_tokens)

    summary = initiative.evaluate_initiative(TransientFitScript, output, source_dir=source_dir, mechanism_only=True)
    assert summary["calls"] == 224 and summary["replies_returned"] == 96
    assert summary["committed_reviews"] == 64 and summary["changed_notes"] == 0
    assert summary["budget_failed_turns"] == 0
    for slot in read(output / "run-order.json"):
        row = read(output / slot["case"] / slot["arm"] / f"step-{slot['step']:03d}" / "result.json")
        assert row["after"] == row["before"]
        if row["arm"] == "window":
            continue
        rejected = row["attempts"][1]
        assert rejected["valid_review_proposal"] is True
        assert rejected["candidate_fits"] is False
        assert rejected["receipt"] is None and rejected["tool_feedback"]["status"] == "rejected"
        assert row["attempts"][2]["calls"][0]["context"]["notes"] == row["before"]


@pytest.mark.parametrize("mechanism_only", [True, False])
def test_zero_dispatch_budget_failure_retains_every_received_user_and_never_claims_live_evidence(
        tmp_path, trusted_source, mechanism_only):
    source_dir, _ = trusted_source
    output = tmp_path / "budget"

    def forbidden_factory():
        pytest.fail("No model or authentication entry point may be reached when mandatory input does not fit")

    summary = initiative.evaluate_initiative(forbidden_factory, output, source_dir=source_dir,
                                             context_bytes=1, mechanism_only=mechanism_only)
    assert summary["planned_turns"] == summary["finished_turns"] == summary["budget_failed_turns"] == 96
    assert summary["calls"] == summary["verified_luna_responses"] == summary["replies_returned"] == 0
    assert summary["evidence_level"] == ("mechanism_only" if mechanism_only else "incomplete_luna_pilot")
    assert list(output.glob("*/**/calls/call-*.json")) == []
    conversations = ConversationStore(output / "conversations.sqlite")
    pending = PendingTurnStore(output / "pending.sqlite")
    for slot in read(output / "run-order.json"):
        row = read(output / slot["case"] / slot["arm"] / f"step-{slot['step']:03d}" / "result.json")
        assert row["budget_failed"] and row["attempts"] == row["calls"] == []
        assert row["event"]["user"] == row["current"]["user"]
        assert row["event"]["assistant"] is None
        scope = f"{slot['case']}/{slot['arm']}"
        assert len(conversations.records(scope)) == 8
        assert pending.read(f"initiative/{scope}/turn/{slot['step']}")["finished"] is True
