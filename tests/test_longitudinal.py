"""Controlled-client checks of the lifecycle harness, not LLM efficacy."""

import hashlib
import json

import pytest

from experience_loops.longitudinal import STAGES, apply_stage, evaluate_longitudinal
from experience_loops.memory import MemoryStore
from experience_loops.models import ScriptedModel


def scripted_policy(policy, submit=True):
    decisions = [{"kind": "final", "answer": json.dumps(policy)}]
    if submit:
        decisions.insert(0, {"kind": "tool", "tool": "commit_policy", "arguments": policy})
    return ScriptedModel(decisions)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_memory_survives_reopening_and_selectively_invalidates(tmp_path):
    path = tmp_path / "memory.sqlite"
    memory = MemoryStore(path)
    apply_stage(memory, "initial")
    initial = memory.snapshot()
    memory.close()
    memory = MemoryStore(path)
    assert memory.snapshot() == initial
    update = apply_stage(memory, "corrected")
    assert update["invalidated_records"] == ["E01", "D01"]
    assert memory.get("D02")["status"] == "active"
    assert memory.get("D03")["status"] == "active"
    assert memory.get("E02")["status"] == "active"
    corrected = memory.snapshot()
    memory.close()
    memory = MemoryStore(path)
    assert memory.snapshot() == corrected
    apply_stage(memory, "resurfaced")
    assert memory.get("E01")["status"] == "retracted"
    assert memory.get("D01")["status"] == memory.get("D04")["status"] == "stale"
    assert memory.get("D02")["status"] == memory.get("D03")["status"] == "active"
    assert memory.get("E06")["subject"] != memory.get("E01")["subject"]
    with pytest.raises(ValueError):
        apply_stage(memory, "corrected")
    memory.close()


def test_paired_lifecycle_preserves_receipts_sources_and_exact_stage_traces(tmp_path):
    models = []

    def factory():
        stage = STAGES[len(models) // 2]
        model = scripted_policy(stage["expected"])
        models.append(model)
        return model

    output = tmp_path / "pilot"
    summary = evaluate_longitudinal(factory, output)
    assert len(models) == summary["run_count"] == 6
    assert summary["sample_unit"] == "whole_three_stage_lifecycle"
    assert summary["evidence_level"] == "mechanism_only"
    # Each stage is one decision: the successful commit is terminal.
    assert summary["usage"]["scripted_calls"] == 6
    assert summary["usage"]["total_input_tokens"] is None
    assert summary["comparative_validity"]["status"] == "valid"
    manifest = load(output / "manifest.json")
    assert [item["strategy_order"][0] for item in manifest["schedule"]] == ["reread", "dependency", "reread"]
    assert "src/experience_loops/longitudinal.py" in manifest["artifact_sha256"]
    for relative, digest in manifest["artifact_sha256"].items():
        assert hashlib.sha256((output / "source_snapshot" / relative).read_bytes()).hexdigest() == digest
    for strategy in ("reread", "dependency"):
        metric = summary["strategies"][strategy]
        assert metric["correct_cases"] == metric["completed_cases"] == 3
        assert metric["lifecycle"]["all_stages_correct"] is True
        previous = None
        for stage in STAGES:
            run_dir = output / strategy / stage["id"]
            result = load(run_dir / "result.json")
            assert result["policy_before"] == previous
            assert result["committed"]["policy"] == stage["expected"]
            previous = result["policy_after"]
            assert result["state"]["repairs"] == 0
            assert load(run_dir / "stage.json")["status"] == "finished"
            for call in result["calls"]:
                assert "expected" not in call["context"]
                assert "stage" not in call["context"]
                assert load(run_dir / "calls" / f"call-{call['sequence']:04d}.json") == call
        assert previous["receipt_id"].startswith(f"lifecycle-{strategy}-resurfaced/tool/")
    for stage in STAGES:
        assert load(output / "reread" / stage["id"] / "result.json")["archive_sha256"] == load(output / "dependency" / stage["id"] / "result.json")["archive_sha256"]
    assert load(output / "progress.json")["finished_stages"] == 6
    with pytest.raises(FileExistsError):
        evaluate_longitudinal(factory, output)


def test_old_stage_receipt_cannot_complete_later_stage_and_failure_stays_in_score(tmp_path):
    made = []

    def factory():
        index = len(made)
        # Submit only in stage 1. Later answers repeat its actual stored policy,
        # which the base verifier alone would accept as matching the environment.
        model = scripted_policy(STAGES[0]["expected"], submit=index == 0)
        made.append(model)
        return model

    output = tmp_path / "no-new-commit"
    summary = evaluate_longitudinal(factory, output, strategies=("dependency",))
    metric = summary["strategies"]["dependency"]
    assert metric["attempted_cases"] == 3
    assert metric["correct_cases"] == metric["completed_cases"] == 1
    assert metric["lifecycle"]["all_stages_correct"] is False
    for stage in ("corrected", "resurfaced"):
        result = load(output / "dependency" / stage / "result.json")
        assert result["state"]["status"] == "verification_failed"
        assert result["committed"] is None
        assert result["policy_after"]["policy"] == STAGES[0]["expected"]
        assert "previous stage" in " ".join(result["state"]["feedback"])


def test_wrong_current_stage_policy_is_not_corrected_by_online_verifier(tmp_path):
    wrong = {"restrict_access": False, "deadline_check": False}
    output = tmp_path / "wrong"
    summary = evaluate_longitudinal(lambda: scripted_policy(wrong), output, strategies=("reread",))
    metric = summary["strategies"]["reread"]
    assert metric["attempted_cases"] == metric["completed_cases"] == 3
    assert metric["correct_cases"] == 0
    for stage in STAGES:
        result = load(output / "reread" / stage["id"] / "result.json")
        assert result["state"]["feedback"] == []
        assert result["committed"]["policy"] == wrong


def test_a_reused_model_is_a_failed_attempt_not_silently_shared(tmp_path):
    model = scripted_policy(STAGES[0]["expected"])
    summary = evaluate_longitudinal(lambda: model, tmp_path / "shared", strategies=("reread",))
    metric = summary["strategies"]["reread"]
    assert metric["attempted_cases"] == 3
    assert metric["terminal_statuses"] == {"completed": 1, "exception": 2}
    assert metric["lifecycle"]["all_stages_correct"] is False


@pytest.mark.parametrize("strategies", [(), ("unknown",), ("reread", "reread")])
def test_invalid_strategy_sets_fail_before_start(tmp_path, strategies):
    with pytest.raises(ValueError):
        evaluate_longitudinal(lambda: None, tmp_path / "invalid", strategies=strategies)
