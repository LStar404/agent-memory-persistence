"""Behavioral regressions for the actual LangGraph execution engine.

The deterministic model below supplies controlled proposals, not evidence of
real language-model behavior. Assertions come from known task outcomes.
"""

import copy
import json
import sqlite3

import pytest

from experience_loops.memory import MemoryStore
from experience_loops.models import ModelError
from experience_loops.runtime import ExperienceLoop, Limits, ToolSpec


class ProposalModel:
    def __init__(self, proposals, usage=None):
        self.proposals = proposals
        self.usage = usage
        self.contexts = []
        self.output_limits = []

    def generate(self, context, max_output_tokens):
        index = len(self.contexts)
        self.contexts.append(copy.deepcopy(context))
        self.output_limits.append(max_output_tokens)
        proposal = self.proposals(context, index) if callable(self.proposals) else self.proposals[min(index, len(self.proposals) - 1)]
        result = {"decision": copy.deepcopy(proposal)}
        if self.usage is not None:
            result["usage"] = dict(self.usage)
        return result


def final(answer="Verified result", evidence_ids=None):
    return {"kind": "final", "answer": answer, "evidence_ids": evidence_ids or []}


def action(tool="poll", arguments=None, evidence_ids=None):
    return {"kind": "tool", "tool": tool, "arguments": arguments or {}, "evidence_ids": evidence_ids or []}


@pytest.fixture
def memory(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite")
    yield store
    store.close()


@pytest.fixture
def loops(tmp_path, memory):
    opened = []

    def make(model, *, name=None, cls=ExperienceLoop, **kwargs):
        loop = cls(tmp_path / (name or f"run-{len(opened)}"), memory, model, **kwargs)
        opened.append(loop)
        return loop

    yield make
    for loop in opened:
        loop.close()


def add_evidence(memory, id, *, subject="alice", dimension="preference", text=None):
    return memory.put_evidence(id, text or f"Fact {id}", subject, dimension, "fixture")


def test_self_reported_completion_must_pass_independent_verifier(loops):
    model = ProposalModel([final("I am done"), final("42")])
    checked = []

    def verifier(decision, state):
        checked.append(decision["answer"])
        return [] if decision["answer"] == "42" else ["The expected answer is 42; verify before completing."]

    result = loops(model, verifier=verifier).run("verified", "Compute the required answer")
    assert result["status"] == "completed"
    assert result["answer"] == "42"
    assert checked == ["I am done", "42"]
    assert result["repairs"] == 1
    assert "expected answer" in " ".join(model.contexts[1]["feedback"])


def test_retracted_evidence_cannot_pass_final_validation(memory, loops):
    add_evidence(memory, "old")
    add_evidence(memory, "correction")
    memory.retract("old", "correction")
    model = ProposalModel([final("The old claim is still current", ["old"])])
    result = loops(model, limits=Limits(max_repairs=1)).run("revoked", "State the current preference")
    assert result["status"] == "verification_failed"
    assert result["answer"] == ""
    assert any("old" in item for item in result["feedback"])


def test_repeating_action_without_new_observation_stops(loops):
    calls = []

    def poll(arguments, action_id):
        calls.append(action_id)
        return {"state": "unchanged"}

    model = ProposalModel([action()])
    result = loops(model, tools=[ToolSpec("poll", "Check state", poll)],
                   limits=Limits(max_steps=10, max_identical_actions=2)).run("stuck", "Wait for useful progress")
    assert result["status"] == "stuck"
    assert 1 <= len(calls) <= 3
    assert len(calls) < 10
    assert result["steps"] < 10


def test_same_tool_with_changing_results_is_progress(loops):
    calls = []

    def poll(arguments, action_id):
        calls.append(action_id)
        return {"completed_units": len(calls)}

    def propose(context, index):
        observations = context["observations"]
        if observations and observations[-1]["result"]["completed_units"] >= 3:
            return final("Three units finished")
        return action()

    model = ProposalModel(propose)
    result = loops(model, tools=[ToolSpec("poll", "Observe completed units", poll)],
                   limits=Limits(max_steps=7, max_identical_actions=2)).run("progress", "Wait for three completed units")
    assert result["status"] == "completed"
    assert len(calls) == 3
    assert [item["result"]["completed_units"] for item in result["observations"]] == [1, 2, 3]


def test_restart_after_tool_receipt_does_not_repeat_successful_effect(tmp_path, memory):
    class SimulatedCrash(BaseException):
        pass

    class CrashAfterReceipt(ExperienceLoop):
        def _execute(self, state):
            super()._execute(state)
            raise SimulatedCrash("process stopped before LangGraph persisted the node result")

    calls = []

    def dispatch(arguments, action_id):
        calls.append(action_id)
        return {"receipt": "delivered-once"}

    tools = [ToolSpec("deliver", "A consequential action", dispatch)]
    path = tmp_path / "persistent-loop"
    before = CrashAfterReceipt(path, memory, ProposalModel([action("deliver")]), tools=tools)
    try:
        with pytest.raises(SimulatedCrash):
            before.run("restart", "Deliver once")
        assert calls == ["restart/tool/1"]
    finally:
        before.close()

    after_model = ProposalModel([final("Delivery confirmed")])
    after = ExperienceLoop(path, memory, after_model, tools=tools)
    try:
        result = after.resume("restart")
        assert result["status"] == "completed"
        assert calls == ["restart/tool/1"]
        assert result["observations"][0]["result"] == {"receipt": "delivered-once"}
        assert len(after_model.contexts) == 1
    finally:
        after.close()


def test_run_identity_rejects_different_task_and_reuses_completed_result(loops):
    model = ProposalModel([final("One result")])
    loop = loops(model)
    first = loop.run("same-id", "Task one")
    assert loop.run("same-id", "Task one") == first
    assert len(model.contexts) == 1
    with pytest.raises(ValueError, match="different inputs"):
        loop.run("same-id", "Task two")


def test_revision_between_validation_and_dispatch_blocks_stale_action(memory, loops):
    add_evidence(memory, "old")
    add_evidence(memory, "correction")
    calls = []

    class ReviseBeforeDispatch(ExperienceLoop):
        def _execute(self, state):
            if self.memory.get("old")["status"] == "active":
                self.memory.retract("old", "correction")
            return super()._execute(state)

    def execute(arguments, action_id):
        calls.append(action_id)
        return {"sent": True}

    model = ProposalModel([action("send", evidence_ids=["old"]), final("The plan has been corrected", ["correction"])])
    loop = loops(model, cls=ReviseBeforeDispatch, tools=[ToolSpec("send", "Send based on evidence", execute)])
    result = loop.run("revision-race", "Act on the current preference")
    assert calls == []
    assert result["status"] == "completed"
    assert result["answer"] == "The plan has been corrected"
    assert result["repairs"] >= 1


def test_memory_strategies_share_original_evidence_and_scope(memory, loops):
    add_evidence(memory, "one")
    add_evidence(memory, "two")
    add_evidence(memory, "other-person", subject="bob")
    add_evidence(memory, "other-dimension", dimension="work")
    memory.derive("interpretation", "Declared interpretation", "alice", "preference", [["one", "two"]])
    evidence_by_strategy = {}
    for strategy in ("retrieval", "reread", "dependency"):
        model = ProposalModel([final("Matched input evaluated", ["one", "two"])])
        result = loops(model, limits=Limits(max_context_chars=16000)).run(
            strategy, "Compare preferences", strategy=strategy, subject="alice", dimension="preference"
        )
        assert result["status"] == "completed"
        records = model.contexts[0]["memory"]
        evidence_by_strategy[strategy] = {r["id"] for r in records if r["kind"] == "evidence"}
        assert all(r["subject"] == "alice" and r["dimension"] == "preference" for r in records)
        assert model.output_limits == [700]
        assert ("interpretation" in {r["id"] for r in records}) == (strategy == "dependency")
    assert evidence_by_strategy == {
        "retrieval": {"one", "two"}, "reread": {"one", "two"}, "dependency": {"one", "two"}
    }


def test_missing_model_usage_remains_explicitly_unknown(loops):
    result = loops(ProposalModel([final()])).run("unknown-cost", "Answer without usage metadata")
    assert result["status"] == "completed"
    assert result["unknown_usage_calls"] == 1
    assert result["input_tokens"] == 0
    assert result["output_tokens"] == 0


def test_known_model_usage_accumulates_across_repairs(loops):
    model = ProposalModel([final("bad"), final("good")], usage={"input_tokens": 11, "output_tokens": 7})
    result = loops(model, verifier=lambda d, s: [] if d["answer"] == "good" else ["Wrong answer"]).run(
        "known-cost", "Produce the expected answer"
    )
    assert result["status"] == "completed"
    assert result["unknown_usage_calls"] == 0
    assert result["input_tokens"] == 22
    assert result["output_tokens"] == 14


def test_context_omission_is_reported_and_budget_is_obeyed(memory, loops):
    for index in range(10):
        add_evidence(memory, f"e-{index}", text=f"Evidence {index}: " + "detail " * 50)
    model = ProposalModel([final("Only a bounded context was supplied")])
    result = loops(model, limits=Limits(max_context_chars=2000)).run("truncation", "Review available evidence")
    assert result["status"] == "completed"
    context = model.contexts[0]
    assert context["omitted_records"] > 0
    assert context["omitted_records"] + len(context["memory"]) == 10
    assert len(json.dumps(context, ensure_ascii=False, sort_keys=True, separators=(",", ":"))) <= 2000


def test_oversized_tool_observation_is_explicitly_truncated(loops):
    model = ProposalModel([action("read"), final("Read completed")])
    tool = ToolSpec("read", "Read a long result", lambda args, id: {"text": "x" * 2000})
    result = loops(model, tools=[tool], limits=Limits(max_observation_chars=100)).run("long-tool", "Inspect a long output")
    assert result["status"] == "completed"
    observation = result["observations"][0]
    assert observation["truncated"] is True
    assert isinstance(observation["result"], str)
    assert len(observation["result"]) <= 100
    assert model.contexts[1]["observations"][0]["truncated"] is True


def test_unknown_action_replay_after_reconciliation_rechecks_current_memory(memory, loops):
    add_evidence(memory, "old")
    add_evidence(memory, "correction")
    attempts = []

    def dispatch(arguments, action_id):
        attempts.append(action_id)
        if len(attempts) == 1:
            raise TimeoutError("Outcome was not confirmed")
        return {"sent": True}

    model = ProposalModel([action("send", evidence_ids=["old"]), final("Corrected without sending", ["correction"])])
    loop = loops(model, tools=[ToolSpec(
        "send", "Send a consequential message", dispatch,
        reconcile=lambda args, id: {"status": "not_found"},
    )])
    interrupted = loop.run("unknown-revision", "Act on the current preference")
    assert interrupted["status"] == "needs_reconciliation"
    memory.retract("old", "correction")
    recovered = loop.resume("unknown-revision")
    assert len(attempts) == 1, "Confirmed nonexecution is permission to retry only a still-valid proposal"
    assert recovered["status"] == "completed"
    assert recovered["answer"] == "Corrected without sending"


def test_action_evidence_rejection_happens_before_prepare_and_can_be_repaired(memory, loops):
    add_evidence(memory, "delivery", dimension="timeliness")
    add_evidence(memory, "correction", dimension="confidentiality")
    dispatched = []

    def commit(arguments, action_id):
        dispatched.append((action_id, arguments))
        return arguments

    def validate_evidence(decision, state):
        return ([] if "correction" in decision["evidence_ids"] else
                ["Provide evidence for the access choice as well as the delivery choice."])

    wrong = {"restrict_access": True, "deadline_check": True}
    corrected = {"restrict_access": False, "deadline_check": True}
    model = ProposalModel([action("commit", wrong, ["delivery"]),
                           action("commit", corrected, ["correction", "delivery"])])
    loop = loops(model, tools=[ToolSpec("commit", "Submit policy", commit, terminal=True,
                                       evidence_validator=validate_evidence)])
    result = loop.run("per-field", "Submit an evidenced policy")

    assert result["status"] == "completed"
    assert result["action_evidence_rejections"] == 1
    assert set(result["action_evidence_rejection_details"]) == {"per-field/tool/1"}
    assert loop.journal.get("per-field/tool/1") is None
    assert dispatched == [("per-field/tool/2", corrected)]
    assert len(model.contexts) == 2
    assert model.contexts[1]["feedback"] == result["action_evidence_rejection_details"]["per-field/tool/1"]


@pytest.mark.parametrize("outcome", ["succeeded", "not_found", "unknown", "validator_missing"])
def test_reconciliation_precedes_fresh_action_evidence_validation(loops, outcome):
    dispatched = []
    reconciled = False

    def send(arguments, action_id):
        dispatched.append(action_id)
        raise TimeoutError("The first dispatch has no confirmed receipt")

    def reconcile(arguments, action_id):
        nonlocal reconciled
        reconciled = True
        status = "not_found" if outcome == "validator_missing" else outcome
        return {"status": status, "result": {"sent": True}}

    def validate_evidence(decision, state):
        return ["Evidence changed during reconciliation."] if reconciled else []

    model = ProposalModel([action("send"), final("Revised after the send was blocked")])
    tool = ToolSpec("send", "Send once", send, reconcile=reconcile, idempotent=True,
                    terminal=True, evidence_validator=validate_evidence)
    loop = loops(model, tools=[tool])
    first = loop.run("guarded-replay", "Send if supported")
    assert first["status"] == "needs_reconciliation"
    if outcome == "validator_missing":
        tool.evidence_validator = None
    result = loop.resume("guarded-replay")

    assert reconciled and dispatched == ["guarded-replay/tool/1"]
    assert result["action_evidence_rejections"] == int(outcome in {"not_found", "unknown"})
    if outcome == "succeeded":
        assert result["status"] == "completed" and len(model.contexts) == 1
        assert result["observations"][0]["result"] == {"sent": True}
    elif outcome == "not_found":
        assert result["status"] == "completed" and len(model.contexts) == 2
        assert result["last_receipt"]["status"] == "prepared"
    elif outcome == "unknown":
        assert result["status"] == "needs_reconciliation" and len(model.contexts) == 1
        repeated = loop.resume("guarded-replay")
        assert repeated["action_evidence_rejections"] == 1
        assert dispatched == ["guarded-replay/tool/1"]
    else:
        assert result["status"] == "tool_configuration_error"
        assert "requires an evidence validator" in result["reason"]


def test_progress_in_truncated_tail_does_not_look_stuck(loops):
    calls = []

    def poll(arguments, action_id):
        calls.append(action_id)
        return {"padding": "x" * 1000, "progress": len(calls)}

    model = ProposalModel(lambda context, index: action() if index < 4 else final("Four changes observed"))
    result = loops(model, tools=[ToolSpec("poll", "Read changing state", poll)],
                   limits=Limits(max_steps=7, max_identical_actions=2, max_observation_chars=80)).run(
        "tail-progress", "Follow four changing observations"
    )
    assert result["status"] == "completed"
    assert len(calls) == 4
    assert all(item["truncated"] for item in result["observations"])


def test_ambiguous_model_call_counts_as_unknown_cost_and_is_not_reissued(loops):
    class TimeoutModel:
        calls = 0

        def generate(self, context, max_output_tokens):
            self.calls += 1
            raise TimeoutError("The provider may already have processed this request")

    model = TimeoutModel()
    loop = loops(model)
    first = loop.run("ambiguous-billing", "Get an answer")
    assert first["status"] == "needs_reconciliation"
    assert first["unknown_usage_calls"] == 1
    second = loop.resume("ambiguous-billing")
    assert second["unknown_usage_calls"] == 1
    assert model.calls == 1


@pytest.mark.parametrize("output_tokens,expected_output,expected_unknown", [(9, 9, 0), (None, 0, 1)])
def test_model_error_preserves_reported_or_partial_billable_usage(
    loops, output_tokens, expected_output, expected_unknown
):
    class BilledFailure:
        calls = 0

        def generate(self, context, max_output_tokens):
            self.calls += 1
            raise ModelError(
                "Provider finished work but the trial was invalid",
                usage={"input_tokens": 17, "output_tokens": output_tokens, "source": "provider"},
            )

    model = BilledFailure()
    loop = loops(model)
    first = loop.run("billed-failure", "Produce a valid answer")
    assert first["status"] != "completed"
    assert first["input_tokens"] == 17
    assert first["output_tokens"] == expected_output
    assert first["unknown_usage_calls"] == expected_unknown
    resumed = loop.resume("billed-failure")
    assert resumed["input_tokens"] == 17
    assert resumed["output_tokens"] == expected_output
    assert resumed["unknown_usage_calls"] == expected_unknown
    assert model.calls == 1


def test_pending_model_receipt_replaces_unknown_usage_without_reissuing(loops):
    class TimedOutProvider:
        calls = 0

        def generate(self, context, max_output_tokens):
            self.calls += 1
            raise TimeoutError("Response transport was interrupted")

    model = TimedOutProvider()
    loop = loops(model)
    first = loop.run("late-receipt", "Recover the provider's eventual answer")
    assert first["status"] == "needs_reconciliation"
    assert first["unknown_usage_calls"] == 1
    call_id = "late-receipt/model/0"
    assert loop.journal.get(call_id)["status"] == "unknown"

    recovered_provider_result = {
        "decision": final("Recovered answer"),
        "usage": {"input_tokens": 23, "output_tokens": 5, "source": "provider"},
        "model": "test-provider",
    }
    # Simulate an independent provider reconciliation importing a late receipt.
    # This is the test's newly created database, not any user or credential data.
    with sqlite3.connect(loop.directory / "actions.sqlite") as database:
        updated = database.execute(
            "UPDATE action_receipts SET status='succeeded', result_json=?, error=NULL, "
            "owner_token=NULL, owner_pid=NULL WHERE action_id=?",
            (json.dumps(recovered_provider_result), call_id),
        )
        assert updated.rowcount == 1

    recovered = loop.resume("late-receipt")
    assert recovered["status"] == "completed"
    assert recovered["answer"] == "Recovered answer"
    assert recovered["input_tokens"] == 23
    assert recovered["output_tokens"] == 5
    assert recovered["unknown_usage_calls"] == 0
    assert model.calls == 1
    assert set(recovered["usage_by_call"]) == {call_id}

    replay = loop.resume("late-receipt")
    assert replay["input_tokens"] == 23
    assert replay["output_tokens"] == 5
    assert replay["unknown_usage_calls"] == 0
    assert model.calls == 1
    with sqlite3.connect(loop.directory / "actions.sqlite") as database:
        model_calls = database.execute(
            "SELECT action_id FROM action_receipts WHERE tool='model.generate'"
        ).fetchall()
    assert model_calls == [(call_id,)]
