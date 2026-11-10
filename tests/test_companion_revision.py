"""Scripted revision pipelines; fixtures are not provider/source evidence."""

from copy import deepcopy
import json
import sqlite3

import pytest

from experience_loops import companion_revision as study
from experience_loops.models import InvalidModelOutput, ScriptedModel


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_source_data(directory, *, long=False):
    directory.mkdir()
    marker = directory / "mechanism.json"
    marker.write_text('{"mechanism_only":true}', encoding="utf-8")
    document = study.load_cases(study.CASES_PATH.read_bytes())
    cases = document["cases"]
    source_cases = directory / "cases.json"
    source_cases.write_text(json.dumps({"cases": [{"id": case["source_case"], "pairs": case["original_pairs"]} for case in cases]},
                                      ensure_ascii=False), encoding="utf-8")
    document["source_cases_sha256"] = study.sha(source_cases)
    (directory / "fixture-cases.json").write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    return {"source_run": directory.name, "source_files": {"mechanism.json": study.sha(marker), "cases.json": study.sha(source_cases)},
        "verification": {"source_is_mechanism_stub": True, "provider_provenance_complete": False,
                         "ancestor_preface_provenance_complete": False, "verifier_files": {}},
        "cases": [{"id": case["source_case"], "events": [
            {"id": f"same-local-id-{index}", "day": pair["day"], "user": study.pair_text(pair),
             "assistant": "长" * 2000 if long and index == 0 else f"这页的第{index + 1}个实际评价。"}
            for index, pair in enumerate(case["original_pairs"])], "result_paths": ["fixture/0.json", "fixture/1.json"]}
            for case in cases]}


@pytest.fixture
def source(tmp_path, monkeypatch):
    directory = tmp_path / "source"
    data = make_source_data(directory)
    monkeypatch.setattr(study, "CASES_PATH", directory / "fixture-cases.json")
    def loader(path, mechanism_only=False):
        assert mechanism_only is True and path == directory
        return deepcopy(data)
    monkeypatch.setattr(study, "load_revision_source", loader)
    return directory, data


class RevisionScript:
    def __init__(self, mode="normal"):
        self.mode = mode

    def generate(self, context, max_output_tokens):
        tools = [tool["name"] for tool in context["tools"]]
        if tools and tools[0] in ("replace_notes", "patch_notes"):
            history, state = context["history"], context["memory"]
            if self.mode == "decline":
                decision = {"kind": "final", "answer": "暂时保留。"}
            elif len(history) == 2:
                if self.mode == "initial_unknown":
                    raise InvalidModelOutput("Scripted initial uncertainty", metadata={"provider_outcome": "unknown"})
                entries = [{"id": f"n{index + 1}", "text": f"自己对第{index + 1}页的原评价。", "refs": [event["id"]]}
                           for index, event in enumerate(history) if event["assistant"]]
                decision = {"kind": "tool", "tool": "replace_notes", "arguments": {"base_revision": 0, "entries": entries},
                            "evidence_ids": ["unrelated-top-level-ref"]}
            else:
                entry = {"id": "n2", "text": "自己对第二页新版本的评价。", "refs": [history[-1]["id"]]}
                if self.mode == "oversize_notes":
                    entries = [{"id": f"n{index + 1}", "text": "汉" * 80, "refs": [history[-1]["id"]]} for index in range(4)]
                    args = {"base_revision": state["revision"], "entries": entries} if tools[0] == "replace_notes" else {
                        "base_revision": state["revision"], "upsert": entries, "retire": []}
                    return ScriptedModel([{"kind": "tool", "tool": tools[0], "arguments": args}]).generate(context, max_output_tokens)
                if tools[0] == "replace_notes":
                    entries = [*state["notes"][:1], entry] if self.mode == "equal" else [entry]
                    args = {"base_revision": state["revision"], "entries": entries}
                else:
                    args = {"base_revision": state["revision"], "upsert": [entry], "retire": []}
                decision = {"kind": "tool", "tool": tools[0], "arguments": args}
        elif not tools:
            if self.mode == "shared_unknown":
                raise InvalidModelOutput("Scripted shared uncertainty", metadata={"provider_outcome": "unknown"})
            if self.mode == "verified_invalid":
                raise InvalidModelOutput("Mechanism fixture: verified completion without a decision",
                    usage={"input_tokens": 10, "output_tokens": 2, "source": "reported"},
                    metadata={"model_identity_verified": True, "provider_receipt_verified": True,
                              "provider_receipt_id": "resp_fixture_" + context["current"]["id"],
                              "reasoning_effort": "low", "submission_contract": "final_decision_v1", "behavioral_evidence": False})
            decision = {"kind": "final", "answer": "长" * 2000 if self.mode == "write_recall_large" else "这一处变化让我重新看待原来的停顿。"}
        else:
            index = len(context["activity"])
            if self.mode == "decline":
                decision = {"kind": "tool", "tool": "end_activity", "arguments": {"reason": "先留空。", "refs": ["unlocated"]}, "evidence_ids": ["unlocated"]}
            elif self.mode == "third":
                decision = {"kind": "tool", "tool": "set_text", "arguments": {"text": ("一", "二", "三")[index]}}
            elif self.mode == "write_unknown":
                if index:
                    raise InvalidModelOutput("Scripted uncertainty after save", metadata={"provider_outcome": "unknown"})
                decision = {"kind": "tool", "tool": "set_text", "arguments": {"text": "已保存的这句不会消失。"}}
            elif self.mode == "write_recall_large":
                decision = ({"kind": "tool", "tool": "set_text", "arguments": {"text": "先保存这句。"}} if index == 0 else
                            {"kind": "tool", "tool": "recall", "arguments": {
                                "object_id": context["current"]["pages"][1]["object_id"], "version": 2}})
            elif index == 0:
                decision = {"kind": "tool", "tool": "recall", "arguments": {
                    "object_id": context["current"]["pages"][0]["object_id"], "version": 1}}
            elif index == 1:
                decision = {"kind": "tool", "tool": "set_text", "arguments": {"text": "从这里另写一句，留一个转身的空处。"}}
            else:
                decision = {"kind": "final", "answer": "这次这样就好。"}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def rows(root):
    return [read(root / slot["result_path"]) for slot in read(root / "run-order.json")]


def run(tmp_path, source, mode="normal", **kwargs):
    root = tmp_path / mode
    summary = study.evaluate_revision(lambda: RevisionScript(mode), root, source_dir=source[0], mechanism_only=True, **kwargs)
    return root, summary, rows(root)


def test_all_32_positions_share_actual_initial_notes_then_independent_maintenance_and_repeats(tmp_path, source):
    root, summary, results = run(tmp_path, source)
    assert len(results) == summary["finished_positions"] == 32 and summary["calls"] == 64
    assert summary["update_by_arm"]["replace"]["calls"] == 4 and summary["later_by_arm"]["replace"]["calls"] == 24
    assert summary["source_unchanged"] is True
    assert [row["stage"] for row in results] == [stage for stage, number in ((0, 4), (1, 4), (2, 8), (3, 8), (4, 8)) for _ in range(number)]
    inputs, later_inputs, forks = (read(root / name) for name in ("initial-inputs.json", "later-inputs.json", "forks.json"))
    assert len(inputs) == 32 and len(later_inputs) == 16 and len(forks) == 4
    for cid, fork in forks.items():
        initial = next(row for row in results if row["case_id"] == cid and row["phase"] == "initial")
        shared = next(row for row in results if row["case_id"] == cid and row["phase"] == "shared")
        updates = {row["arm"]: row for row in results if row["case_id"] == cid and row["phase"] == "update"}
        assert fork["initial_state"] == initial["state_after"]
        assert len(initial["history"]) == len(shared["history"]) == 2
        assert "notes" not in shared["context"] and "memory" not in shared["context"] and shared["context"]["tools"] == []
        assert shared["shared_event"]["object_id"] == shared["history"][1]["object_id"]
        assert shared["shared_event"]["version"] == 2 and shared["history"][1]["version"] == 1
        assert all(row["state_before"] == initial["state_after"] for row in updates.values())
        assert all(row["history"] == initial["history"] + [shared["shared_event"]] for row in updates.values())
        assert [note["id"] for note in updates["replace"]["state_after"]["notes"]["notes"]] == ["n2"]
        assert [note["id"] for note in updates["patch"]["state_after"]["notes"]["notes"]] == ["n1", "n2"]
        later = [row for row in results if row["case_id"] == cid and row["phase"] == "later"]
        assert len({study.digest({**row["context"], "notes": None}) for row in later}) == 1
        assert len({study.digest(row["context"]["current"]) for row in later}) == 1
        for row in later:
            assert row["state_before"] == updates[row["arm"]]["state_after"]
            assert row["state_before"]["card"]["text"] == "" and row["state_before"]["card"]["revision"] == 0
            assert row["state_after"]["card"]["revision"] == 1 and row["response_text"] != row["state_after"]["card"]["text"]
            assert row["context"] == later_inputs[row["scope"]]["context"]
            assert row["attempts"][0]["event"]["result"]["event"] == initial["history"][0]
            assert len(row["attempts"][1]["context"]["activity"]) == 1
    for row in results:
        assert inputs[row["scope"]]["context"] == row["context"] == row["calls"][0]["context"]
        for attempt in row["attempts"]:
            assert len(study._encoded(attempt["context"]).encode("utf-8")) <= 4096
            assert attempt["calls"][0]["context"] == attempt["context"]
            assert read(root / row["scope"] / f"attempt-{attempt['index']:03d}/calls/call-0001.json") == attempt["calls"][0]
    with sqlite3.connect(root / "revision.sqlite") as db:
        assert db.execute("SELECT count(*) FROM branches").fetchone()[0] == 32
        assert db.execute("SELECT count(*) FROM events").fetchone()[0] == sum(len(row["events"]) for row in results)


def test_source_texts_preserved_aliases_local_versions_bound_and_no_preface_or_arm_leaks(tmp_path, source):
    root, _, results = run(tmp_path, source, "equal")
    data = read(root / "source-data.json")
    aliases = data["projection"]["event_aliases"]
    assert len({entry["event_id"] for items in aliases.values() for entry in items}) == 8
    assert len(read(root / "input-classes.json")) == 4
    originals = {case["id"]: case for case in source[1]["cases"]}
    for case in study.load_cases(study.CASES_PATH.read_bytes())["cases"]:
        actual = data["projection"]["histories"][case["id"]]
        for original, projected in zip(originals[case["source_case"]]["events"], actual):
            assert {key: projected[key] for key in ("day", "user", "assistant")} == {key: original[key] for key in ("day", "user", "assistant")}
        later = [row for row in results if row["case_id"] == case["id"] and row["phase"] == "later"]
        assert len({study.digest(row["context"]) for row in later}) == 1
    for row in results:
        encoded = study._encoded(row["context"])
        assert not any(key in encoded for key in ('"source_case"', '"design_notes"', '"result_paths"', '"source_run"'))
        assert "same-local-id" not in encoded
        assert all(event["object_id"].startswith("e-") for event in row["history"])


def test_initial_failure_keeps_all_sources_and_shared_unknown_is_stored_but_not_a_note_reference(tmp_path, source):
    _, summary, results = run(tmp_path, source, "initial_unknown")
    assert summary["calls"] == 64 and summary["all"]["unknown_calls"] == 4
    assert all(row["state_before"]["notes"] == study.memory.EMPTY for row in results if row["phase"] == "update")
    _, summary, results = run(tmp_path, source, "shared_unknown")
    assert summary["all"]["unknown_calls"] == 4
    assert all(row["shared_event"]["assistant"] is None for row in results if row["phase"] == "shared")
    for row in results:
        if row["phase"] == "update":
            assert row["terminal"] == "rejected" and row["state_before"] == row["state_after"]
            assert row["history"][-1]["assistant"] is None


def test_verified_unparseable_completion_keeps_usage_without_becoming_unknown_or_new_appraisal(tmp_path, source):
    _, summary, results = run(tmp_path, source, "verified_invalid")
    counts = summary["by_phase"]["shared"]
    assert counts["calls"] == counts["missing_decisions"] == counts["verified_completions_without_decision"] == 4
    assert counts["unknown_calls"] == 0
    assert counts["usage"]["reported_calls"] == 4 and counts["usage"]["reported_input_tokens_subtotal"] == 40
    assert summary["verified_luna_completions"] == summary["verified_luna_responses"] == 4
    for row in results:
        if row["phase"] == "shared":
            assert row["shared_event"]["assistant"] is None and row["terminal"] == "missing"
        elif row["phase"] == "update":
            assert row["terminal"] == "rejected" and row["state_after"] == row["state_before"]


def test_all_third_actions_commit_then_budget_end_and_saved_card_survives_unknown(tmp_path, source):
    _, summary, results = run(tmp_path, source, "third")
    assert summary["calls"] == 64 and summary["all"]["terminals"]["host_budget_end"] == 16
    for row in results:
        if row["phase"] == "later":
            assert row["state_after"]["card"]["revision"] == 3 and row["state_after"]["card"]["text"] == "三"
            assert row["events"][-2]["tool"] == "set_text" and row["events"][-1]["kind"] == "host_budget_end"
    _, summary, results = run(tmp_path, source, "write_unknown")
    assert summary["all"]["unknown_calls"] == 16
    assert all(row["state_after"]["card"]["text"] == "已保存的这句不会消失。" for row in results if row["phase"] == "later")


def test_declined_memory_and_end_refs_preserve_blank_cards_and_all_inputs_under_cap1(tmp_path, source):
    _, summary, results = run(tmp_path, source, "decline")
    assert summary["calls"] == 32 and summary["all"]["terminals"]["end_activity"] == 16
    assert all(row["state_after"]["notes"] == study.memory.EMPTY and row["state_after"]["card"]["text"] == "" for row in results)
    root, summary, results = run(tmp_path, source, context_bytes=1)
    assert summary["calls"] == 0 and summary["all"]["terminals"]["input_budget_exceeded"] == 32
    assert len(read(root / "later-inputs.json")) == 16
    for row in results:
        failure = read(root / row["scope"] / "budget-failure.json")
        assert failure["context"] == row["context"] and failure["bytes"] > 1
        if row["phase"] == "shared":
            assert row["shared_event"]["assistant"] is None


def test_complete_recall_can_exceed_next_budget_without_truncation_or_retry(tmp_path, source):
    for item in source[1]["cases"]:
        item["events"][0]["assistant"] = "长" * 2000
    root, summary, results = run(tmp_path, source)
    assert summary["calls"] == 16 and summary["all"]["recalls"] == 16
    assert summary["all"]["terminals"]["input_budget_exceeded"] == 32
    for row in results:
        if row["phase"] == "later":
            assert len(row["attempts"]) == 1
            assert row["events"][0]["result"]["event"]["assistant"] == "长" * 2000
            failure = read(root / row["scope"] / "budget-failure.json")
            assert "长" * 2000 in study._encoded(failure["context"])


def test_oversize_note_candidate_and_maintenance_input_preserve_notes_and_prior_card_edits(tmp_path, source):
    _, summary, results = run(tmp_path, source, "oversize_notes")
    assert summary["all"]["terminals"]["rejected"] == 8
    for row in results:
        if row["phase"] == "update":
            assert row["state_after"] == row["state_before"]
            assert row["events"][0]["kind"] == "review_rejected"
    root, summary, results = run(tmp_path, source, "write_recall_large")
    assert summary["calls"] == 40 and summary["all"]["terminals"]["input_budget_exceeded"] == 24
    for row in results:
        if row["phase"] == "update":
            assert row["state_before"] == row["state_after"] and row["state_after"]["notes"]["revision"] == 1 and row["calls"] == []
        if row["phase"] == "later":
            assert row["state_after"]["card"]["text"] == "先保存这句。" and row["state_after"]["card"]["revision"] == 1
            assert len(row["calls"]) == 2
            assert row["attempts"][1]["event"]["result"]["event"]["assistant"] == "长" * 2000
            candidate = read(root / row["scope"] / "budget-failure.json")
            assert "长" * 2000 in study._encoded(candidate["context"]) and candidate["bytes"] > 4096


def test_fixed_material_requires_source_hash_and_exact_labels_before_any_model_call(tmp_path, source):
    directory, data = source
    document = read(study.CASES_PATH)
    document["source_cases_sha256"] = "0" * 64
    study.CASES_PATH.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="bind the verified source"):
        study.evaluate_revision(lambda: pytest.fail("No model may run before source binding"), tmp_path / "blocked", source_dir=directory, mechanism_only=True)
    assert not (tmp_path / "blocked").exists()
    original = read(directory / "cases.json")
    original["cases"][0]["pairs"][0]["labels"].reverse()
    (directory / "cases.json").write_text(json.dumps(original, ensure_ascii=False), encoding="utf-8")
    data["source_files"]["cases.json"] = study.sha(directory / "cases.json")
    document["source_cases_sha256"] = data["source_files"]["cases.json"]
    with pytest.raises(ValueError, match="labels, days or texts"):
        study.validate_material_source(document, data, directory)


def test_card_bound_recall_version_and_db_idempotency_keep_exact_prior_state(tmp_path):
    state = {"notes": deepcopy(study.memory.EMPTY), "card": {"id": "card", "revision": 0, "text": ""}}
    history = [{"id": "event", "day": 0, "object_id": "object", "version": 1, "user": "材料", "assistant": None}]
    after, event, terminal = study.later_action({"kind": "tool", "tool": "set_text", "arguments": {"text": "字" * 80}}, state, history)
    assert after["card"]["revision"] == 1 and event["result"]["changed_text"] is True and terminal is None
    same, event, _ = study.later_action({"kind": "tool", "tool": "set_text", "arguments": {"text": "字" * 80}}, after, history)
    assert same["card"]["revision"] == 2 and event["result"]["changed_text"] is False
    for text in ("x" * 241, "a\r\nb"):
        unchanged, event, _ = study.later_action({"kind": "tool", "tool": "set_text", "arguments": {"text": text}}, state, history)
        assert unchanged == state and event["kind"] == "rejected"
    for object_id, version in (("outside", 1), ("object", True), ("object", 2)):
        unchanged, event, _ = study.later_action({"kind": "tool", "tool": "recall", "arguments": {"object_id": object_id, "version": version}}, state, history)
        assert unchanged == state and event["kind"] == "rejected"
    _, event, _ = study.later_action({"kind": "tool", "tool": "recall", "arguments": {"object_id": "object", "version": 1}}, state, history)
    assert event["result"]["event"]["assistant"] is None
    store = study.RevisionStore(tmp_path / "journal.sqlite")
    store.initialize("s", state)
    event = {"kind": "test"}
    receipt = store.commit("s", "action", state, after, event)
    assert store.commit("s", "action", state, after, event) == receipt
    changed = deepcopy(after)
    changed["card"]["text"] = "不得改写"
    with pytest.raises(ValueError, match="cannot change"):
        store.commit("s", "action", state, changed, event)
    with pytest.raises(ValueError, match="stale"):
        store.commit("s", "new", state, changed, event)
    after["card"]["text"] = "外部变更"
    assert store.state("s")["card"]["text"] == "字" * 80
    with sqlite3.connect(store.path) as db:
        assert db.execute("SELECT count(*) FROM events").fetchone()[0] == 1
