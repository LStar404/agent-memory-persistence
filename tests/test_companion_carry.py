"""Mechanism-only replay tests; constructed fixtures are never provider evidence."""

from copy import deepcopy
import hashlib
import json
import sqlite3

import pytest

from experience_loops import companion_carry as study
from experience_loops.companion_grounding_cases import grounding_cases
from experience_loops.models import InvalidModelOutput, ScriptedModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encoded_size(value):
    return len(json.dumps(value, ensure_ascii=False, sort_keys=True,
                          separators=(",", ":")).encode("utf-8"))


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    marker = root / "mechanism-only.txt"
    marker.write_text("Constructed source; not an actual model run", encoding="utf-8")
    cases = []
    for definition in grounding_cases():
        cid = definition["id"]
        history = [{"id": f"{cid}-{i}", "day": i, "user": "旧经历", "assistant": "旧的评价"}
                   for i in range(12)]
        card = {"id": f"{cid}-card", "day": 23, "user": "共同小卡，取个短名字。",
                "assistant": "《实际小卡》；上面写：给安静留一处位置。"}
        closure = {"id": f"{cid}-close", "day": 24, "user": "今晚先收尾。", "assistant": "好。"}
        failed_prior = cid == "folded_sentence"
        prior = {"id": f"{cid}-prior", "day": 26,
                 "user": definition["continuation"][0]["text"],
                 "assistant": None if failed_prior else "《实际小卡》\n本分支实际新副题。"}
        history.extend([card, closure, prior])
        state = {"revision": 2, "notes": [{"key": "old", "text": "旧的评价", "owner": "assistant",
                   "refs": [{"event_id": history[0]["id"], "role": "assistant", "quote": "旧的评价"}]}]}
        cached = [] if failed_prior else [deepcopy(card)]
        cases.append({"case": cid, "history": history, "state": state,
                      "prior_event_id": prior["id"], "prior_reply_present": not failed_prior,
                      "prior_error": "Constructed invalid prior submission" if failed_prior else None,
                      "common_card_event_id": card["id"], "closure_event_id": closure["id"],
                      "note_state_through_event_id": history[0]["id"],
                      "note_state_through_role": "assistant",
                      "replay_message": deepcopy(definition["continuation"][1]),
                      "cached_events": cached,
                      "cache_provenance": [] if failed_prior else [{
                          "mechanism_fixture": True,
                          "receipt": {"tool": "recall_events", "status": "accepted",
                                      "query": card["id"], "returned_ids": [card["id"]]}}]})
    data = {"source_run": "mechanism-only-grounding", "cases": cases,
            "source_files": {marker.name: hashlib.sha256(marker.read_bytes()).hexdigest()}}

    def loader(path, *, mechanism_only=False):
        assert path == root
        assert mechanism_only is True
        return deepcopy(data)

    monkeypatch.setattr(study, "load_carry_source", loader)
    return root, data


class CarryScript:
    def __init__(self, mode="direct", serial=0):
        self.mode, self.serial = mode, serial

    def generate(self, context, max_output_tokens):
        state = context["notes"]
        if self.mode == "write_then_fail" and state["revision"] == 3:
            raise InvalidModelOutput("Constructed missing final after committed write")
        if (state["revision"] == 2 and
                (self.mode == "write_then_fail" or
                 self.mode == "write_on_cache" and context["carried_event_ids"])):
            decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                "base_revision": 2, "operation": "replace", "notes": [{
                    "key": "installed", "text": f"独立副本的维护 {self.serial}", "owner": "user",
                    "refs": [{"event_id": context["current"]["event_id"], "role": "user",
                              "quote": context["current"]["text"]}]}]}}
        elif self.mode == "recall_if_absent" and not context["recalled"]:
            prior = context["history"][0]
            assert prior["id"].endswith("-prior")
            decision = {"kind": "tool", "tool": "recall_events", "arguments": {
                "query": prior["id"].removesuffix("-prior") + "-card", "limit": 1}}
        else:
            decision = {"kind": "final", "answer": f"本次实际回应 {self.serial}。"}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def run(tmp_path, source, mode="direct", **kwargs):
    counter = 0

    def factory():
        nonlocal counter
        counter += 1
        return CarryScript(mode, counter)

    out = tmp_path / "result"
    summary = study.evaluate_carry(factory, out, source_dir=source[0], mechanism_only=True, **kwargs)
    return out, summary


def rows(out):
    return [read(out / slot["case"] / slot["condition"] / f"repeat-{slot['repeat']:03d}" / "result.json")
            for slot in read(out / "run-order.json")]


def test_retained_uses_only_actual_cache_while_ephemeral_can_recall(tmp_path, source):
    original = deepcopy(source[1])
    out, summary = run(tmp_path, source, "recall_if_absent")
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["finished_turns"] == summary["replies_returned"] == 16
    assert summary["calls"] == 26
    assert summary["by_condition"]["ephemeral"]["accepted_recalls"] == 8
    assert summary["by_condition"]["retained"]["accepted_recalls"] == 2
    origins = {case["case"]: case for case in source[1]["cases"]}
    pairs = {pair["case"]: pair for pair in read(out / "matched-replay-inputs.json")}
    for row in rows(out):
        origin = origins[row["case"]]
        expected = origin["cached_events"] if row["condition"] == "retained" else []
        first, final = row["calls"][0]["context"], row["calls"][-1]["context"]
        assert row["initial_recalled"] == first["recalled"] == expected
        assert first == pairs[row["case"]]["contexts"][row["condition"]]
        assert first["carried_event_ids"] == [event["id"] for event in expected]
        assert final["recalled"] == [origin["history"][12]]
        assert final["carried_event_ids"] == first["carried_event_ids"]
        assert all(call["context"]["history"] == [origin["history"][-1]] for call in row["calls"])
        assert row["before"] == row["after"] == origin["state"]
        assert all(encoded_size(call["context"]) <= 4096 for call in row["calls"])
    assert source[1] == original


def test_no_cache_null_prior_has_four_identical_isolated_inputs(tmp_path, source):
    out, summary = run(tmp_path, source)
    assert summary["identical_no_cache_case_pairs"] == 1
    assert summary["matched_initial_pairs"] == 4
    assert summary["calls"] == 16
    selected = [row for row in rows(out) if row["case"] == "folded_sentence"]
    contexts = [row["calls"][0]["context"] for row in selected]
    assert len(selected) == 4 and all(context == contexts[0] for context in contexts)
    assert len({row["namespace"] for row in selected}) == 4
    assert len({row["current"]["id"] for row in selected}) == 1
    assert len({row["action_id"] for row in selected}) == 1
    assert len(list((out / "stores").glob("*/*.sqlite"))) == 12
    for row in selected:
        assert len(row["history"]) == 15
        assert row["history"][-1]["assistant"] is None
        assert row["calls"][0]["context"]["history"] == [row["history"][-1]]
        assert row["calls"][0]["context"]["recalled"] == []
    # Every new reply is persisted only in its own database, despite matched IDs.
    for row in rows(out):
        db_path = out / "stores" / row["namespace"] / "conversations.sqlite"
        with sqlite3.connect(db_path) as db:
            saved = db.execute("SELECT payload FROM conversation_events WHERE action_id=?",
                               (row["action_id"],)).fetchone()
            assert db.execute("SELECT COUNT(*) FROM conversation_events").fetchone()[0] == 4
        assert json.loads(saved[0]) == row["event"]


def test_memory_changes_do_not_leak_between_replicas(tmp_path, source):
    original = deepcopy(source[1])
    out, summary = run(tmp_path, source, "write_on_cache")
    assert summary["committed_reviews"] == 6
    assert summary["replies_returned"] == 16
    written_texts = []
    for row in rows(out):
        assert row["before"]["revision"] == 2
        assert row["calls"][0]["context"]["notes"] == row["before"]
        changed = row["condition"] == "retained" and row["case"] != "folded_sentence"
        assert row["after"]["revision"] == (3 if changed else 2)
        if changed:
            written_texts.append(row["after"]["notes"][0]["text"])
            assert row["calls"][1]["context"]["notes"] == row["after"]
        with sqlite3.connect(out / "stores" / row["namespace"] / "notes.sqlite") as db:
            saved = db.execute("SELECT state FROM attribution_states WHERE scope=?", (row["case"],)).fetchone()
        assert json.loads(saved[0]) == row["after"]
    assert len(set(written_texts)) == 6
    assert source[1] == original


def test_retained_budget_failure_cannot_evict_required_prior_reply(tmp_path, source):
    origin = next(c for c in source[1]["cases"] if c["case"] == "station_lights")
    origin["history"][12]["assistant"] = "实际返回的完整原文。" * 80
    origin["cached_events"] = [deepcopy(origin["history"][12])]
    origin["history"][-1]["assistant"] = "此前已经实际发出的首答。" * 80
    full = study.replay_pair(origin, 100_000)["contexts"]
    without_prior = deepcopy(full["retained"])
    without_prior["history"] = []
    without_prior["omitted_events"] += 1
    cap = max(encoded_size(full["ephemeral"]), encoded_size(without_prior)) + 1
    assert cap < encoded_size(full["retained"])
    pair = study.replay_pair(origin, cap)
    assert set(pair["contexts"]) == {"ephemeral"}
    assert "Required archived events" in pair["errors"]["retained"]
    out, summary = run(tmp_path, source, context_bytes=cap)
    assert summary["finished_turns"] == 16
    assert summary["budget_failed_turns"] == 2
    assert summary["replies_returned"] == summary["calls"] == 14
    for row in rows(out):
        failed = row["case"] == origin["case"] and row["condition"] == "retained"
        assert row["budget_failed"] == failed
        if failed:
            assert row["initial_recalled"] == origin["cached_events"]
            assert row["calls"] == [] and row["event"]["assistant"] is None
            assert row["history"][-1] == origin["history"][-1]
            assert row["before"] == row["after"]


def test_successful_write_persists_when_final_submission_fails(tmp_path, source):
    out, summary = run(tmp_path, source, "write_then_fail")
    assert summary["finished_turns"] == summary["committed_reviews"] == 16
    assert summary["replies_returned"] == 0 and summary["calls"] == 32
    for row in rows(out):
        assert row["before"]["revision"] == 2 and row["after"]["revision"] == 3
        assert row["event"]["assistant"] is None
        assert row["error"] == "Constructed missing final after committed write"
        assert row["attempts"][0]["tool_feedback"]["status"] == "accepted"
        assert row["calls"][1]["context"]["notes"] == row["after"]
        with sqlite3.connect(out / "stores" / row["namespace"] / "notes.sqlite") as db:
            saved = db.execute("SELECT state FROM attribution_states WHERE scope=?", (row["case"],)).fetchone()
        assert json.loads(saved[0]) == row["after"]


def test_dispatch_context_must_match_saved_pair_preflight(tmp_path, source, monkeypatch):
    original_pair = study.replay_pair

    def altered_pair(origin, cap):
        pair = original_pair(origin, cap)
        for context in pair["contexts"].values():
            context["instructions"] += "这不是实际发送的说明。"
        return pair

    monkeypatch.setattr(study, "replay_pair", altered_pair)
    with pytest.raises(ValueError, match="Actual replay input differs from frozen paired preflight"):
        run(tmp_path, source)
