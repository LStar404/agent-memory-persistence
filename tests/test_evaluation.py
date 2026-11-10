import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from experience_loops.evaluation import (
    PolicyEnvironment, _RecordingModel, build_memory, comparative_validity,
    completion_verifier, evaluate, judge, load_cases, summarize_results, task_for, usage_summary,
)
from experience_loops.memory import MemoryStore
from experience_loops.models import ModelError, ScriptedModel


POLICY = {"restrict_access": False, "deadline_check": False}


def model_factory():
    return ScriptedModel([
        {"kind": "tool", "tool": "commit_policy", "arguments": POLICY},
        {"kind": "final", "answer": json.dumps(POLICY)},
    ])


def test_simulated_provider_is_durable_and_verifier_never_corrects_gold(tmp_path):
    path = tmp_path / "environment.sqlite"
    env = PolicyEnvironment(path, "Lin")
    verify = completion_verifier(env)
    answer = {"kind": "final", "answer": json.dumps(POLICY)}
    assert verify(answer, {})
    receipt = env.commit(POLICY, "stable")
    assert env.commit(dict(reversed(list(POLICY.items()))), "stable") == receipt
    with pytest.raises(ValueError):
        env.commit({"restrict_access": True, "deadline_check": False}, "stable")
    with pytest.raises(ValueError):
        env.commit({"restrict_access": 0, "deadline_check": False}, "bad")
    env.close()
    env = PolicyEnvironment(path, "Lin")
    assert env.reconcile(POLICY, "stable") == {"status": "succeeded", "result": receipt}
    assert completion_verifier(env)(answer, {}) == []
    # C02 requires restricting access, but the online verifier still accepts
    # this wrong, genuinely committed, well-formed policy.
    case = load_cases()["cases"][1]
    score = judge(case, {"status": "completed"}, env.latest())
    assert score["correct"] is False
    assert score["completed"] is True
    assert "expected" not in task_for(case)
    env.close()


def test_case_annotations_preserve_independent_support_and_old_text_provenance(tmp_path):
    cases = load_cases()["cases"]
    for case_id, expected_general in (("C01", "stale"), ("C04", "active"), ("C05", "active")):
        case = next(case for case in cases if case["id"] == case_id)
        memory = MemoryStore(tmp_path / f"{case_id}.sqlite")
        build_memory(memory, case)
        assert memory.get("E01")["status"] == "retracted"
        assert memory.get("D01")["status"] == "stale"
        assert memory.get("D02")["status"] == expected_general
        if case_id == "C05":
            assert memory.get("E05")["status"] == "active"
            assert memory.get("D03")["status"] == "stale"
            assert "not a new observation" in memory.get("E05")["text"]
        memory.close()


def test_paired_evaluation_counts_wrong_actions_and_rotates_fresh_runs(tmp_path):
    models = []

    def factory():
        model = model_factory()
        models.append(model)
        return model

    output = tmp_path / "evaluation"
    summary = evaluate(factory, output, case_limit=3)
    assert len(models) == summary["run_count"] == 12
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["usage"]["total_input_tokens"] is None
    # One decision per run: a successful commit is terminal and ends the run,
    # so no call is spent reading the receipt back.
    assert summary["usage"]["scripted_calls"] == 12
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert [entry["strategy_order"][0] for entry in manifest["schedule"]] == ["retrieval", "reread", "dependency"]
    assert summary["comparative_validity"]["status"] == "valid"
    assert summary["comparative_validity"]["run_counts"] == {"valid": 12}
    assert manifest["planned_run_count"] == 12
    for relative, digest in manifest["artifact_sha256"].items():
        assert hashlib.sha256((output / "source_snapshot" / relative).read_bytes()).hexdigest() == digest
    for strategy, metrics in summary["strategies"].items():
        assert metrics["attempted_cases"] == metrics["completed_cases"] == 3
        assert metrics["correct_cases"] == 1
        assert metrics["family_count"] == 2
    for case_id in ("C01", "C02", "C03"):
        runs = [json.loads((output / case_id / strategy / "result.json").read_text(encoding="utf-8")) for strategy in ("retrieval", "reread", "dependency", "state")]
        assert len({result["archive_sha256"] for result in runs}) == 1
        for result in runs:
            assert result["state"]["status"] == "completed"
            assert result["state"]["feedback"] == []
            assert result["committed"]["policy"] == POLICY
            assert all("expected" not in call["context"] for call in result["calls"])
            run_dir = output / result["case_id"] / result["strategy"]
            assert json.loads((run_dir / "trial.json").read_text(encoding="utf-8"))["status"] == "finished"
            for call in result["calls"]:
                assert json.loads((run_dir / "calls" / f"call-{call['sequence']:04d}.json").read_text(encoding="utf-8")) == call
    with pytest.raises(FileExistsError):
        evaluate(factory, output, case_limit=1)


def test_unsubmitted_final_and_model_failures_stay_in_denominator(tmp_path):
    no_submission = lambda: ScriptedModel([{"kind": "final", "answer": json.dumps(POLICY)}])
    summary = evaluate(no_submission, tmp_path / "missing", strategies=("dependency",), case_limit=1)
    metric = summary["strategies"]["dependency"]
    assert metric["attempted_cases"] == 1
    assert metric["correct_cases"] == metric["completed_cases"] == 0
    assert metric["terminal_statuses"] == {"verification_failed": 1}

    class FailedModel:
        def generate(self, **kwargs):
            raise ModelError("billed call failed", usage={"input_tokens": 12, "output_tokens": 2, "source": "reported"}, metadata={"behavioral_evidence": False})

    summary = evaluate(FailedModel, tmp_path / "failure", strategies=("retrieval",), case_limit=1)
    assert summary["strategies"]["retrieval"]["correct_cases"] == 0
    assert summary["usage"]["total_input_tokens"] == 12
    assert summary["usage"]["total_output_tokens"] == 2


def test_state_audit_distinguishes_recalled_originals_from_default_conclusions():
    derived = {"id": "D01", "status": "active", "kind": "belief"}
    original = {"id": "E01", "status": "active", "kind": "evidence"}
    context = {"memory": [derived], "observations": [
        {"tool": "recall", "result": {"records": [original]}},
    ]}
    assert comparative_validity([{"context": context}], "state")["status"] == "valid"
    context["observations"][0]["result"]["records"] = [derived]
    assert comparative_validity([{"context": context}], "state")["status"] == "invalid"


def test_unknown_usage_is_not_zero_and_family_variants_are_not_independent():
    call = {"response": {"model": "unverified-command", "usage": {"source": "unknown", "input_tokens": None, "output_tokens": None}}}
    usage = usage_summary([call])
    assert usage["unknown_usage_calls"] == 1
    assert usage["total_input_tokens"] is None
    assert usage["billing_cost"] is None
    results = [
        {"strategy": "retrieval", "family": family, "calls": [call], "state": {"status": "completed"},
         "judge": {"correct": correct, "completed": True}}
        for family, correct in [("A", True)] * 5 + [("B", False)]
    ]
    summary = summarize_results(results, ("retrieval",))
    metric = summary["strategies"]["retrieval"]
    assert metric["case_accuracy"] == pytest.approx(5 / 6)
    assert metric["family_macro_accuracy"] == 0.5
    assert metric["family_count"] == 2
    assert summary["evidence_level"] == "mechanism_only"


def test_partial_usage_keeps_known_fields_without_inventing_complete_totals():
    calls = [
        {"response": {"usage": {"source": "reported", "input_tokens": 13, "output_tokens": None}}},
        {"error": {"usage": {"source": "reported", "input_tokens": None, "output_tokens": 5}}},
    ]
    usage = usage_summary(calls)
    assert usage["reported_input_tokens_subtotal"] == 13
    assert usage["reported_output_tokens_subtotal"] == 5
    assert usage["unknown_usage_calls"] == usage["partially_reported_calls"] == 2
    assert usage["total_input_tokens"] is usage["total_output_tokens"] is None


@pytest.mark.parametrize("location", ["memory", "recall"])
@pytest.mark.parametrize("strategy,kind,status,valid", [
    ("retrieval", "evidence", "retracted", True),
    ("retrieval", "evidence", "unaccepted", True),
    ("retrieval", "belief", "active", False),
    ("reread", "evidence", "active", True),
    ("reread", "evidence", "retracted", False),
    ("reread", "belief", "active", False),
    ("dependency", "belief", "active", True),
    ("dependency", "evidence", "unaccepted", False),
])
def test_comparison_audit_checks_initial_context_and_recall(location, strategy, kind, status, valid):
    record = {"id": "a", "kind": kind, "status": status}
    context = {"memory": [], "observations": []}
    if location == "memory":
        context["memory"] = [record]
    else:
        context["observations"] = [{"tool": "recall", "result": {"records": [record]}}]
    audit = comparative_validity([{"context": context}], strategy)
    assert audit["status"] == ("valid" if valid else "invalid")
    assert audit["checked_record_appearances"] == 1


def test_truncated_recall_requires_matching_full_receipt_and_checks_hidden_records():
    result = {"records": [{"id": "a", "kind": "evidence", "status": "active"},
                           {"id": "b", "kind": "belief", "status": "active"}]}
    encoded = json.dumps(result, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    observation = {"tool": "recall", "action_id": "run/tool/1", "truncated": True,
                   "result": encoded[:15], "result_sha256": hashlib.sha256(encoded.encode()).hexdigest()}
    calls = [{"context": {"memory": [], "observations": [observation]}}]
    assert comparative_validity(calls, "reread")["status"] == "unverified"
    receipts = {"run/tool/1": {"action_id": "run/tool/1", "tool": "recall", "status": "succeeded", "result": result}}
    assert comparative_validity(calls, "reread", receipts)["status"] == "invalid"
    assert comparative_validity(calls, "dependency", receipts)["status"] == "valid"
    observation["result_sha256"] = "unmatched"
    assert comparative_validity(calls, "dependency", receipts)["status"] == "unverified"


def test_invalid_comparison_keeps_correct_behavior_in_descriptive_denominator(tmp_path, monkeypatch):
    from experience_loops.runtime import ExperienceLoop
    original = ExperienceLoop._context

    def leak_derived_context(loop, state):
        update = original(loop, state)
        if "context" in update:
            update["context"]["memory"].append({"id": "leak", "kind": "belief", "status": "active"})
        return update

    monkeypatch.setattr(ExperienceLoop, "_context", leak_derived_context)
    summary = evaluate(model_factory, tmp_path / "leaked", strategies=("reread",), case_limit=1)
    metric = summary["strategies"]["reread"]
    assert metric["attempted_cases"] == metric["correct_cases"] == 1
    assert metric["comparative_validity"] == {"invalid": 1}
    assert summary["comparative_validity"]["status"] == "invalid"


def test_commit_only_model_finishes_in_one_call_under_terminal_completion(tmp_path):
    # commit_policy is terminal in this harness, so a model that only ever commits
    # now finishes on that commit instead of spending further calls on receipts.
    # The non-terminal repeat/stall contract is covered in test_runtime_v2.py.
    repeat = lambda: ScriptedModel([{"kind": "tool", "tool": "commit_policy", "arguments": POLICY}])
    summary = evaluate(repeat, tmp_path / "repeat", strategies=("dependency",), case_limit=1)
    metric = summary["strategies"]["dependency"]
    assert metric["terminal_statuses"] == {"completed": 1}
    assert metric["usage"]["model_calls"] == 1
    assert metric["attempted_cases"] == metric["correct_cases"] == 1


def test_hard_process_exit_preserves_completed_calls_and_in_flight_unknown(tmp_path):
    calls_dir = tmp_path / "calls"
    script = """
import os, sys
from pathlib import Path
from experience_loops.evaluation import _RecordingModel
class Model:
    def __init__(self): self.count = 0
    def generate(self, **kwargs):
        self.count += 1
        if self.count == 2: os._exit(7)
        return {'decision': {'kind': 'final', 'answer': 'done'},
                'usage': {'source': 'reported', 'input_tokens': 2, 'output_tokens': 1}}
model = _RecordingModel(Model(), Path(sys.argv[1]))
model.generate({'memory': [], 'observations': []}, 50)
model.generate({'memory': [], 'observations': []}, 50)
"""
    process = subprocess.run([sys.executable, "-c", script, str(calls_dir)], timeout=30)
    assert process.returncode == 7
    calls = [json.loads(path.read_text(encoding="utf-8")) for path in sorted(calls_dir.glob("call-*.json"))]
    assert len(calls) == 2
    assert calls[0]["status"] == "succeeded"
    assert calls[1]["status"] == "in_flight"
    usage = usage_summary(calls)
    assert usage["reported_input_tokens_subtotal"] == 2
    assert usage["unknown_usage_calls"] == 1
    assert usage["total_input_tokens"] is None
