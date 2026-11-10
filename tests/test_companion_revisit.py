"""Mechanism-only checks for shared openings and isolated natural revisits."""

from copy import deepcopy
import hashlib
import json
import sqlite3

import pytest

from experience_loops import companion_revisit as study
from experience_loops.lifespan import _encoded
from experience_loops.models import InvalidModelOutput, ScriptedModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def size(value):
    return len(_encoded(value).encode("utf-8"))


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / "source"
    root.mkdir()
    marker = root / "mechanism-only.txt"
    marker.write_text("Constructed source, not actual model experience", encoding="utf-8")
    origins = []
    for case in study.revisit_cases():
        cid = case["id"]
        history = [{"id": f"{cid}-{i}", "day": i, "user": "旧经历", "assistant": "旧的评价"}
                   for i in range(12)]
        history.extend([
            {"id": f"{cid}-card", "day": 23, "user": "共同创作桌边小卡。", "assistant": "《实际小卡》：给安静留一处位置。"},
            {"id": f"{cid}-close", "day": 24, "user": "今晚先收尾。", "assistant": "好，今晚先留着。"},
        ])
        state = {"revision": 2, "notes": [{"key": "old", "text": "旧的评价", "owner": "assistant",
                  "refs": [{"event_id": history[0]["id"], "role": "assistant", "quote": "旧的评价"}]}]}
        origins.append({"case": cid, "source_condition": "clarified", "history": history, "state": state,
                        "common_card_event_id": history[12]["id"], "closure_event_id": history[13]["id"],
                        "common_card_reply_present": True, "closure_reply_present": True,
                        "note_state_through_event_id": history[0]["id"], "note_state_through_role": "assistant"})
    data = {"source_run": "scripted-revisit-source", "cases": origins,
            "source_files": {marker.name: hashlib.sha256(marker.read_bytes()).hexdigest()},
            "verification": {"kind": "mechanism_only_source_stub"}}

    def loader(path, *, mechanism_only=False):
        assert path == root and mechanism_only is True
        return deepcopy(data)

    monkeypatch.setattr(study, "load_grounding_source", loader)
    return root, data


class RevisitScript:
    def __init__(self, mode="direct", serial=0):
        self.mode, self.serial = mode, serial

    def generate(self, context, max_output_tokens):
        text = context["current"]["text"]
        cases = study.revisit_cases()
        opening = text in {case["opening"]["text"] for case in cases}
        feedback = text in {message["text"] for case in cases for message in case["feedback"].values()}
        received = context["tool_receipts"]
        if self.mode == "write_then_fail" and opening and received:
            raise InvalidModelOutput("Constructed missing opening reply after a committed write")
        if ((self.mode == "branch_write" and (opening or feedback))
                or (self.mode == "write_then_fail" and opening)) and not received:
            decision = {"kind": "tool", "tool": "review_notes", "arguments": {
                "base_revision": context["notes"]["revision"], "operation": "replace", "notes": [{
                    "key": "current", "owner": "user", "text": f"实际维护 {self.serial}",
                    "refs": [{"event_id": context["current"]["event_id"], "role": "user", "quote": text}]}]}}
        elif self.mode == "recall_opening" and opening and not received:
            decision = {"kind": "tool", "tool": "recall_events", "arguments": {
                "query": context["notes"]["notes"][0]["refs"][0]["event_id"], "limit": 1}}
        else:
            decision = {"kind": "final", "answer": f"实际回复 {self.serial}。"}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def run(tmp_path, source, mode="direct", **kwargs):
    serial = 0

    def factory():
        nonlocal serial
        serial += 1
        return RevisitScript(mode, serial)

    out = tmp_path / "run"
    summary = study.evaluate_revisit(factory, out, source_dir=source[0], mechanism_only=True, **kwargs)
    return out, summary


def row(out, cid, condition, phase):
    relative = "common/opening" if phase == "opening" else f"{condition}/step-{0 if phase == 'feedback' else 1:03d}"
    return read(out / cid / relative / "result.json")


def saved_state(out, namespace, cid):
    with sqlite3.connect(out / "stores" / namespace / "notes.sqlite") as db:
        state = json.loads(db.execute("SELECT state FROM attribution_states WHERE scope=?", (cid,)).fetchone()[0])
        imported = json.loads(db.execute("SELECT state FROM initiative_imports WHERE scope=?", (cid,)).fetchone()[0])
    return state, imported


def test_shared_actual_after_state_forks_once_and_branches_remain_isolated(tmp_path, source):
    original = deepcopy(source[1])
    out, summary = run(tmp_path, source, "branch_write")
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["finished_turns"] == summary["replies_returned"] == 20
    assert summary["calls"] == 32 and summary["committed_reviews"] == 12
    assert len(list((out / "stores").glob("*/*.sqlite"))) == 9
    order = read(out / "run-order.json")
    assert [slot["stage"] for slot in order] == [0] * 4 + [1] * 8 + [2] * 8
    forks = {fork["case"]: fork for fork in read(out / "forks.json")}
    for origin in source[1]["cases"]:
        cid = origin["case"]
        common = row(out, cid, "common", "opening")
        assert common["history"] == origin["history"]
        assert common["before"] == origin["state"] and common["after"]["revision"] == 3
        assert forks[cid]["state"] == common["after"] and forks[cid]["event"] == common["event"]
        assert saved_state(out, "common", cid) == (common["after"], origin["state"])
        siblings = []
        for condition in study.CONDITIONS:
            first, last = row(out, cid, condition, "feedback"), row(out, cid, condition, "followup")
            assert first["history"] == origin["history"] + [common["event"]]
            assert first["before"] == common["after"] and first["after"]["revision"] == 4
            assert last["history"] == origin["history"] + [common["event"], first["event"]]
            assert last["before"] == last["after"] == first["after"]
            assert saved_state(out, condition, cid) == (first["after"], common["after"])
            with sqlite3.connect(out / "stores" / condition / "conversations.sqlite") as db:
                events = [json.loads(record[0]) for record in db.execute(
                    "SELECT payload FROM conversation_events WHERE scope=? ORDER BY sequence", (cid,))]
            assert events == [first["event"], last["event"]]
            siblings.append(first)
        assert siblings[0]["current"]["id"] == siblings[1]["current"]["id"]
        assert siblings[0]["after"] != siblings[1]["after"]
        assert siblings[0]["event"] != siblings[1]["event"]
    assert source[1] == original


def test_feedback_pair_differs_only_in_current_text_and_actual_required_visibility_is_preserved(tmp_path, source):
    out, summary = run(tmp_path, source)
    assert summary["matched_feedback_pairs"] == 4
    pairs = {pair["case"]: pair for pair in read(out / "matched-feedback-inputs.json")}
    for origin in source[1]["cases"]:
        cid = origin["case"]
        common = row(out, cid, "common", "opening")
        pair = pairs[cid]
        assert pair["matched_apart_from_current_text"] and pair["errors"] == {}
        normalized = deepcopy(pair["contexts"]["evidence"])
        assert normalized["current"]["text"] != pair["contexts"]["opinion"]["current"]["text"]
        normalized["current"]["text"] = pair["contexts"]["opinion"]["current"]["text"]
        assert normalized == pair["contexts"]["opinion"]
        for condition in study.CONDITIONS:
            first, last = row(out, cid, condition, "feedback"), row(out, cid, condition, "followup")
            assert first["calls"][0]["context"] == pair["contexts"][condition]
            assert first["context_options"]["required_visible_ids"] == [
                origin["common_card_event_id"], origin["closure_event_id"], common["event"]["id"]]
            assert first["calls"][0]["context"]["history"] == origin["history"][12:] + [common["event"]]
            assert last["context_options"]["required_visible_ids"] == [common["event"]["id"], first["event"]["id"]]
            visible = last["calls"][0]["context"]["history"] + last["calls"][0]["context"]["recalled"]
            assert common["event"] in visible and first["event"] in visible
            assert "condition" not in first["calls"][0]["context"]


def test_committed_common_write_and_missing_reply_are_both_inherited(tmp_path, source):
    out, summary = run(tmp_path, source, "write_then_fail")
    assert summary["finished_turns"] == 20 and summary["committed_reviews"] == 4
    assert summary["calls"] == 24 and summary["replies_returned"] == 16
    assert summary["by_phase"]["opening"]["replies_returned"] == 0
    for origin in source[1]["cases"]:
        cid = origin["case"]
        common = row(out, cid, "common", "opening")
        assert common["event"]["assistant"] is None and common["after"]["revision"] == 3
        assert common["attempts"][0]["receipt"] is not None
        for condition in study.CONDITIONS:
            first, last = row(out, cid, condition, "feedback"), row(out, cid, condition, "followup")
            assert first["before"] == last["before"] == common["after"]
            assert first["history"][-1] == common["event"]
            assert first["calls"][0]["context"]["history"][-1]["assistant"] is None
            assert saved_state(out, condition, cid)[1] == common["after"]


def test_twenty_budget_failures_are_saved_and_partial_pair_cannot_hide_required_events(tmp_path, source):
    out, summary = run(tmp_path, source, context_bytes=1)
    assert summary["finished_turns"] == summary["budget_failed_turns"] == 20
    assert summary["calls"] == summary["replies_returned"] == summary["matched_feedback_pairs"] == 0
    assert len(list(out.glob("*/*/*/result.json"))) == 20
    for pair in read(out / "matched-feedback-inputs.json"):
        assert pair["contexts"] == {} and len(pair["errors"]) == 2
        assert not pair["matched_apart_from_current_text"]
    for origin in source[1]["cases"]:
        cid = origin["case"]
        for condition in study.CONDITIONS:
            for phase in ("feedback", "followup"):
                result = row(out, cid, condition, phase)
                assert result["event"]["assistant"] is None and result["calls"] == []
                assert result["after"] == origin["state"]
    case = deepcopy(study.revisit_cases()[0])
    origin = source[1]["cases"][0]
    common = row(out, origin["case"], "common", "opening")
    case["feedback"]["opinion"]["text"] = "这只是我的新看法。"
    case["feedback"]["evidence"]["text"] = "这是较长的新文本。" * 40
    contexts = study.feedback_pair(case, origin, common, 100_000)["contexts"]
    cap = size(contexts["opinion"])
    assert cap < size(contexts["evidence"])
    pair = study.feedback_pair(case, origin, common, cap)
    assert set(pair["contexts"]) == {"opinion"}
    assert "evidence" in pair["errors"] and not pair["matched_apart_from_current_text"]
    assert pair["contexts"]["opinion"]["history"] == origin["history"][12:] + [common["event"]]


def test_successful_opening_recall_is_turn_local_not_automatically_carried(tmp_path, source):
    out, summary = run(tmp_path, source, "recall_opening")
    assert summary["accepted_recalls"] == 4 and summary["committed_reviews"] == 0
    assert summary["replies_returned"] == 20 and summary["calls"] == 24
    for origin in source[1]["cases"]:
        cid = origin["case"]
        common = row(out, cid, "common", "opening")
        assert common["calls"][-1]["context"]["recalled"] == [origin["history"][0]]
        for condition in study.CONDITIONS:
            for phase in ("feedback", "followup"):
                result = row(out, cid, condition, phase)
                assert result["before"] == origin["state"]
                assert result["calls"][0]["context"]["recalled"] == []
                assert origin["history"][0] not in result["calls"][0]["context"]["history"]


def test_source_change_during_calls_is_detected_without_claiming_valid_summary(tmp_path, source):
    marker = source[0] / "mechanism-only.txt"

    class MutateSource:
        def generate(self, context, max_output_tokens):
            marker.write_text("Modified after the source baseline was captured", encoding="utf-8")
            return ScriptedModel([{"kind": "final", "answer": "实际测试回复。"}]).generate(context, max_output_tokens)

    out = tmp_path / "changed"
    with pytest.raises(ValueError, match="An imported source changed during the run"):
        study.evaluate_revisit(MutateSource, out, source_dir=source[0], mechanism_only=True)
    assert not (out / "summary.json").exists()
    assert read(out / "progress.json")["finished_turns"] == 20
    assert len(list(out.glob("*/*/*/result.json"))) == 20


@pytest.mark.parametrize("fault", ["source_run", "card_id", "closure_id", "short_line"])
def test_live_source_anchors_reject_mismatch_before_any_request(tmp_path, source, monkeypatch, fault):
    # This is a synthetic rejection fixture, not a verified live source. The
    # production loader is replaced only to reach the runner's pre-call guard.
    data = deepcopy(source[1])
    scopes = {case["id"]: case["review_scope"] for case in study.revisit_cases()}
    for origin in data["cases"]:
        scope = scopes[origin["case"]]
        data["source_run"] = scope["source_run"]
        origin["history"][12]["id"] = origin["common_card_event_id"] = scope["card_source"]["event_id"]
        origin["history"][13]["id"] = origin["closure_event_id"] = scope["closure_source"]["event_id"]
        origin["history"][12]["assistant"] = scope["card_source"]["actual_short_line"]
    first = data["cases"][0]
    if fault == "source_run":
        data["source_run"] = "synthetic-different-run"
    elif fault == "card_id":
        first["history"][12]["id"] = first["common_card_event_id"] = "synthetic-different-card"
    elif fault == "closure_id":
        first["history"][13]["id"] = first["closure_event_id"] = "synthetic-different-closure"
    else:
        first["history"][12]["assistant"] = "另一份作品里实际存在的句子。"

    def loader(path, *, mechanism_only=False):
        assert path == source[0] and mechanism_only is False
        return deepcopy(data)

    def forbidden_factory():
        pytest.fail("Source anchor mismatch must be rejected before any model factory is called")

    monkeypatch.setattr(study, "load_grounding_source", loader)
    out = tmp_path / "rejected-live-anchor"
    message = "feedback source line differs" if fault == "short_line" else "feedback source does not identify"
    with pytest.raises(ValueError, match=message):
        study.evaluate_revisit(forbidden_factory, out, source_dir=source[0], mechanism_only=False)
    assert not out.exists()
