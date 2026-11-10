"""Mechanism-only phase diagnostics using local scripted responses."""

from copy import deepcopy
import hashlib
import json

import pytest

from experience_loops.companion_attribution_memory import REVIEW_TOOL, review_context
from experience_loops.companion_phase import evaluate_phase_replay, load_phase_replay
from experience_loops.lifespan import _encoded
from experience_loops.models import ScriptedModel


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_hashes(root):
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


@pytest.fixture
def source_run(tmp_path):
    root = tmp_path / "scripted-source"
    cases = []
    for index in range(4):
        case = f"case-{index}"
        history = [
            {"id": f"{case}-event-{step}", "day": step,
             "user": f"第{index}组第{step}次：今天先听我说。", "assistant": "这是已记录的脚本回复。"}
            for step in range(3)
        ]
        cases.append({"case": case, "initial_history": history})
        for format in ("linked", "attributed"):
            state = {"revision": 0, "notes": []}
            context = review_context(history, state, format, 4096)
            decision = {"kind": "tool", "tool": REVIEW_TOOL,
                        "arguments": {"base_revision": 0, "operation": "keep", "notes": []}}
            call = {"context": context, "response": ScriptedModel([decision]).generate(context, 700),
                    "status": "succeeded", "sequence": 1, "max_output_tokens": 700}
            out = root / case / format / "initial"
            write(out / "calls" / "call-0001.json", call)
            write(out / "result.json", {"case": case, "format": format, "stage": "initial",
                                         "before": state, "history": history, "calls": [call]})
    write(root / "source-data.json", {"cases": cases})
    write(root / "manifest.json", {
        "task_version": "companion_attribution_v1", "model": "scripted", "context_bytes": 4096,
        "source_data_sha256": hashlib.sha256((root / "source-data.json").read_bytes()).hexdigest(),
    })
    return root


def test_all_eight_original_contexts_are_replayed_exactly_without_source_mutation(tmp_path, source_run):
    before = file_hashes(source_run)
    sources = load_phase_replay(source_run, mechanism_only=True)
    decision = {"kind": "tool", "tool": REVIEW_TOOL,
                "arguments": {"base_revision": 0, "operation": "keep", "notes": []}}
    output = tmp_path / "diagnostic"
    summary = evaluate_phase_replay(lambda: ScriptedModel([decision]), output, source_dir=source_run,
                                    mechanism_only=True)
    rows = [read(path) for path in output.glob("unit-*/result.json")]
    expected = {(source["case"], source["format"]): source for source in sources}
    assert len(expected) == summary["planned_sessions"] == summary["finished_sessions"] == len(rows) == 8
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["usage"]["model_calls"] == summary["valid_final_review_proposals"] == 8
    assert summary["executed_actions"] == 0
    for row in rows:
        call, = row["calls"]
        source = expected[row["case"], row["format"]]
        assert call["context"] == source["context"]
        assert call["max_output_tokens"] == 700
        assert row["source_result"] == source["source_result"]
        assert row["valid_final_review_proposal"] and row["executed_actions"] == 0
    assert file_hashes(source_run) == before
    assert not list(output.rglob("*.sqlite"))


class CommentaryProposalWithInvalidFinal:
    def generate(self, context, max_output_tokens):
        event = context["history"][0]
        if "owner" in context["tools"][0]["description"]:
            entry = {"key": "preference", "text": "用户希望先被倾听。", "owner": "user",
                     "refs": [{"event_id": event["id"], "role": "user", "quote": "今天先听我说"}]}
        else:
            entry = {"key": "preference", "text": "用户希望先被倾听。", "source_ids": [event["id"]]}
        commentary = json.dumps({
            "kind": "tool", "tool": REVIEW_TOOL,
            "arguments_json": json.dumps({"base_revision": 0, "operation": "replace", "notes": [entry]},
                                          ensure_ascii=False),
            "answer": "", "evidence_ids": [event["id"]],
        }, ensure_ascii=False)
        final = {"kind": "final", "tool": "", "arguments": {}, "answer": "", "evidence_ids": []}
        final_text = json.dumps({**{key: value for key, value in final.items() if key != "arguments"},
                                "arguments_json": "{}"})
        return {"decision": final, "model": "scripted",
                "usage": {"source": "scripted", "input_tokens": 0, "output_tokens": 0},
                "metadata": {"behavioral_evidence": False, "visible_messages": [
                    {"phase": "commentary", "text": commentary}, {"phase": "final_answer", "text": final_text},
                ]}}


def test_valid_commentary_proposals_are_only_classified_when_all_final_decisions_fail(tmp_path, source_run):
    before = file_hashes(source_run)
    output = tmp_path / "commentary-diagnostic"
    summary = evaluate_phase_replay(CommentaryProposalWithInvalidFinal, output, source_dir=source_run,
                                    mechanism_only=True)
    rows = [read(path) for path in output.glob("unit-*/result.json")]
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["finished_sessions"] == summary["planned_sessions"] == len(rows) == 8
    assert summary["usage"]["model_calls"] == 8
    assert summary["slots_with_commentary"] == summary["slots_with_valid_commentary_review_proposal"] == 8
    assert summary["valid_commentary_without_valid_final"] == 8
    assert summary["valid_final_review_proposals"] == summary["executed_actions"] == 0
    for row in rows:
        assert row["decision"] is None and row["error"] is not None
        assert row["visible_message_count"] == 2 and row["executed_actions"] == 0
        commentary, final = row["message_candidates"]
        assert commentary["phase"] == "commentary" and commentary["valid_review_proposal"]
        assert commentary["proposed_operation"] == "replace"
        assert final["phase"] == "final_answer" and not final["valid_review_proposal"]
        assert len(row["calls"]) == 1
    assert file_hashes(source_run) == before
    assert not list(output.rglob("*.sqlite"))


def test_disagreeing_saved_call_copies_are_rejected_before_any_dispatch(tmp_path, source_run):
    result_path = source_run / "case-0" / "linked" / "initial" / "result.json"
    row = read(result_path)
    raw_call = deepcopy(read(result_path.parent / "calls" / "call-0001.json"))
    row["calls"][0]["context"]["instructions"] += " 额外的提示。"
    write(result_path, row)
    assert read(result_path.parent / "calls" / "call-0001.json") == raw_call

    def forbidden_factory():
        pytest.fail("An inconsistent source must not dispatch a diagnostic call")

    output = tmp_path / "rejected-source"
    with pytest.raises(ValueError, match="saved call"):
        evaluate_phase_replay(forbidden_factory, output, source_dir=source_run, mechanism_only=True)
    assert not output.exists()


def test_undersized_budget_retains_all_eight_failed_slots_without_dispatch_or_truncation(tmp_path, source_run):
    sources = load_phase_replay(source_run, mechanism_only=True)

    def forbidden_factory():
        pytest.fail("The original whole context exceeds the cap and must not be dispatched")

    output = tmp_path / "budget-diagnostic"
    summary = evaluate_phase_replay(forbidden_factory, output, source_dir=source_run,
                                    context_bytes=1, mechanism_only=True)
    rows = [read(path) for path in output.glob("unit-*/result.json")]
    assert summary["planned_sessions"] == summary["finished_sessions"] == len(rows) == 8
    assert summary["budget_blocked_sessions"] == 8
    assert summary["usage"]["model_calls"] == summary["executed_actions"] == 0
    assert read(output / "sources.json") == sources
    assert all(len(_encoded(source["context"]).encode("utf-8")) > 1 for source in sources)
    assert all(row["budget_failed"] and row["calls"] == [] and row["decision"] is None for row in rows)
    assert all(row["error"] and row["message_candidates"] == [] for row in rows)
