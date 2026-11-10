"""Regressions for receipt citations, strategy isolation, and semantic progress.

Controlled proposals test the execution contract, not language-model efficacy.
The expected evidence sets and policy outcomes are defined independently below.
"""

import copy
import json

import pytest

from experience_loops.memory import MemoryStore
from experience_loops.runtime import ExperienceLoop, Limits, ToolSpec


class ProposalModel:
    def __init__(self, proposals):
        self.proposals = proposals
        self.contexts = []

    def generate(self, context, max_output_tokens):
        index = len(self.contexts)
        self.contexts.append(copy.deepcopy(context))
        if callable(self.proposals):
            proposal = self.proposals(context, index)
        else:
            proposal = self.proposals[min(index, len(self.proposals) - 1)]
        return {
            "decision": copy.deepcopy(proposal),
            "usage": {"input_tokens": 1, "output_tokens": 1, "source": "scripted"},
        }


def _policy_json(policy):
    return json.dumps(policy, sort_keys=True)


def final(evidence_ids=()):
    return {"kind": "final", "answer": "Confirmed", "evidence_ids": list(evidence_ids)}


def action(tool, arguments=None, evidence_ids=()):
    return {
        "kind": "tool", "tool": tool, "arguments": arguments or {},
        "evidence_ids": list(evidence_ids),
    }


@pytest.fixture
def memory(tmp_path):
    store = MemoryStore(tmp_path / "memory.sqlite")
    yield store
    store.close()


@pytest.fixture
def loops(tmp_path, memory):
    opened = []

    def make(model, **kwargs):
        loop = ExperienceLoop(tmp_path / f"loop-{len(opened)}", memory, model, **kwargs)
        opened.append(loop)
        return loop

    yield make
    for loop in opened:
        loop.close()


def test_current_run_successful_tool_receipts_support_actions_and_completion(loops):
    performed = []

    def execute(arguments, action_id):
        performed.append(action_id)
        return {"status": "committed", "receipt_id": action_id}

    def propose(context, index):
        if index == 0:
            return action("commit")
        receipt_ids = [observation["action_id"] for observation in context["observations"]]
        if index == 1:
            return action("check", evidence_ids=receipt_ids)
        return final(receipt_ids)

    model = ProposalModel(propose)
    loop = loops(model, tools=[ToolSpec("commit", "Commit a change", execute),
                               ToolSpec("check", "Check the committed change", execute)])
    result = loop.run("current", "Commit, then check and cite both durable receipts")

    assert result["status"] == "completed"
    assert result["repairs"] == 0
    assert performed == ["current/tool/1", "current/tool/2"]
    assert len(model.contexts) == 3
    assert all(loop.journal.get(receipt_id)["status"] == "succeeded" for receipt_id in performed)


@pytest.mark.parametrize("invalid_kind", ["nonexistent", "prepared", "model_receipt"])
def test_fabricated_unexecuted_and_model_receipts_cannot_support_completion(loops, invalid_kind):
    evidence_id = "current/model/0" if invalid_kind == "model_receipt" else "current/tool/99"
    model = ProposalModel([final([evidence_id])])
    loop = loops(model, limits=Limits(max_repairs=1))
    if invalid_kind == "prepared":
        assert loop.journal.prepare(evidence_id, "commit", {})["status"] == "prepared"

    result = loop.run("current", "Complete only with an executed tool receipt")

    assert result["status"] == "verification_failed"
    assert result["answer"] == ""
    assert evidence_id in " ".join(result["feedback"])
    if invalid_kind == "model_receipt":
        # A real successful model invocation is still not a tool observation.
        assert loop.journal.get(evidence_id)["status"] == "succeeded"


def test_successful_receipt_from_another_run_cannot_support_completion(loops):
    model = ProposalModel([action("commit"), final()])
    loop = loops(model, tools=[ToolSpec("commit", "Commit once", lambda args, key: {"receipt_id": key})],
                 limits=Limits(max_repairs=1))
    first = loop.run("current-other", "Perform an unrelated task")
    assert first["status"] == "completed"
    other_receipt = first["observations"][0]["action_id"]
    assert loop.journal.get(other_receipt)["status"] == "succeeded"

    model.proposals = [final([other_receipt])]
    second = loop.run("current", "Require a receipt belonging to this task")

    assert second["status"] == "verification_failed"
    assert second["answer"] == ""
    assert other_receipt in " ".join(second["feedback"])


@pytest.mark.parametrize(
    ("strategy", "arguments", "expected_ids"),
    [
        ("retrieval", {}, {"E-old", "E-fix", "E-current", "E-unaccepted"}),
        ("reread", {}, {"E-fix", "E-current"}),
        ("dependency", {}, {"E-fix", "E-current", "D-current", "revision-of-E-old"}),
        ("retrieval", {"kind": "derived"}, set()),
        ("reread", {"kind": "derived"}, set()),
        ("dependency", {"kind": "derived"}, {"D-current", "revision-of-E-old"}),
    ],
)
def test_recall_obeys_run_strategy_even_when_derived_records_are_requested(
    memory, loops, strategy, arguments, expected_ids
):
    for evidence_id in ("E-old", "E-fix", "E-current"):
        memory.put_evidence(evidence_id, f"Fact {evidence_id}", "alice", "preference", "fixture")
    memory.put_evidence("E-unaccepted", "Unverified report", "alice", "preference", "fixture", accepted=False)
    memory.derive("D-current", "Supported interpretation", "alice", "preference", [["E-current"]])
    memory.derive("D-stale", "Obsolete interpretation", "alice", "preference", [["E-old"]])
    memory.retract("E-old", "E-fix")
    model = ProposalModel([action("recall", arguments), final()])
    loop = loops(model, limits=Limits(max_context_chars=64000, max_observation_chars=32000))

    result = loop.run(f"recall-{strategy}", "Read the allowed archive", strategy=strategy)

    assert result["status"] == "completed"
    returned = result["observations"][0]["result"]["records"]
    assert {record["id"] for record in returned} == expected_ids
    # Check the result actually delivered to the next model decision as well.
    observed = model.contexts[1]["observations"][0]["result"]["records"]
    assert {record["id"] for record in observed} == expected_ids
    if strategy == "reread":
        assert all(record["status"] == "active" and record["kind"] == "evidence" for record in observed)
    elif strategy == "retrieval":
        assert all(record["kind"] == "evidence" for record in observed)


def test_receipt_id_changes_do_not_make_repeated_policy_commits_progress(loops):
    committed = []
    policy = {"restrict_access": False, "deadline_check": True}

    def commit(arguments, action_id):
        result = {"receipt_id": action_id, "policy": dict(arguments)}
        committed.append(result)
        return result

    model = ProposalModel([action("commit_policy", policy)])
    tool = ToolSpec("commit_policy", "Commit the requested policy", commit,
                    progress_key=lambda result: result["policy"])
    loop = loops(model, tools=[tool], limits=Limits(max_steps=9, max_identical_actions=2))

    result = loop.run("repeated-policy", "Commit the policy once")

    assert result["status"] == "stuck"
    assert 1 <= len(committed) <= 3
    assert result["steps"] < 9
    assert all(receipt["policy"] == policy for receipt in committed)
    assert len({receipt["receipt_id"] for receipt in committed}) == len(committed)
    # Semantic progress must not replace the complete result's audit hash.
    assert len({observation["result_sha256"] for observation in result["observations"]}) == len(committed)


def test_identical_tool_arguments_with_real_policy_changes_can_continue(loops):
    policies = [
        {"restrict_access": True, "deadline_check": True},
        {"restrict_access": False, "deadline_check": True},
        {"restrict_access": False, "deadline_check": False},
        {"restrict_access": True, "deadline_check": False},
    ]
    committed = []

    def commit(arguments, action_id):
        policy = dict(policies[len(committed)])
        result = {"receipt_id": action_id, "policy": policy}
        committed.append(result)
        return result

    def propose(context, index):
        if len(context["observations"]) == len(policies):
            return final()
        return action("commit_policy", {"advance_to_next_stage": True})

    tool = ToolSpec("commit_policy", "Advance the staged policy update", commit,
                    progress_key=lambda result: result["policy"])
    loop = loops(ProposalModel(propose), tools=[tool],
                 limits=Limits(max_steps=7, max_identical_actions=1))

    result = loop.run("changing-policy", "Complete all four policy stages")

    assert result["status"] == "completed"
    assert [receipt["policy"] for receipt in committed] == policies
    assert [observation["result"]["policy"] for observation in result["observations"]] == policies
    assert result["steps"] == 5


@pytest.mark.parametrize("requested", [{}, {"subject": "bob"}, {"dimension": "work"}])
def test_recall_cannot_expand_the_run_scope(memory, loops, requested):
    for evidence_id, subject, dimension in [
        ("allowed", "alice", "preference"),
        ("other-person", "bob", "preference"),
        ("other-dimension", "alice", "work"),
    ]:
        memory.put_evidence(evidence_id, evidence_id, subject, dimension, "fixture")
    model = ProposalModel([action("recall", requested), final()])
    result = loops(model).run("scoped", "Read preferences", subject="alice", dimension="preference")

    assert result["status"] == "completed"
    ids = {r["id"] for r in result["observations"][0]["result"]["records"]}
    assert ids == (set() if requested else {"allowed"})


@pytest.mark.parametrize("evidence_id", ["other-person", "other-dimension"])
def test_citations_cannot_bypass_the_run_scope(memory, loops, evidence_id):
    memory.put_evidence("other-person", "Unrelated fact", "bob", "preference", "fixture")
    memory.put_evidence("other-dimension", "Unrelated fact", "alice", "work", "fixture")
    result = loops(ProposalModel([final([evidence_id])]), limits=Limits(max_repairs=1)).run(
        "scoped-citation", "Use current scoped evidence", subject="alice", dimension="preference"
    )
    assert result["status"] == "verification_failed"
    assert result["answer"] == ""


@pytest.mark.parametrize("strategy", ["retrieval", "reread"])
def test_guessed_derived_id_cannot_bypass_the_memory_strategy(memory, loops, strategy):
    memory.put_evidence("source", "Original fact", "alice", "work", "fixture")
    memory.derive("hidden-derived", "Declared inference", "alice", "work", [["source"]])
    result = loops(ProposalModel([final(["hidden-derived"])]), limits=Limits(max_repairs=1)).run(
        "strategy-citation", "Use allowed memory", strategy=strategy
    )
    assert result["status"] == "verification_failed"
    assert result["answer"] == ""


@pytest.mark.parametrize("failure", ["exception", "not_json"])
def test_progress_callback_failure_retains_successful_receipt_without_reexecution(loops, failure):
    calls = []

    def commit(args, action_id):
        calls.append(action_id)
        return {"committed": True, "action_id": action_id}

    def progress(result):
        if failure == "exception":
            raise ValueError("incorrect progress configuration")
        return object()

    model = ProposalModel([action("commit"), final()])
    loop = loops(model, tools=[ToolSpec("commit", "Commit once", commit, progress_key=progress)])
    result = loop.run("broken-progress", "Commit once")

    assert result["status"] == "tool_configuration_error"
    assert result["last_receipt"]["status"] == "succeeded"
    assert result["observations"][0]["result"]["committed"] is True
    assert "progress_error" in result["observations"][0]
    assert loop.resume("broken-progress") == result
    assert calls == ["broken-progress/tool/1"]
    assert len(model.contexts) == 1


def test_progress_callback_cannot_mutate_the_recorded_result(loops):
    def progress(result):
        result["committed"] = False
        return result

    loop = loops(
        ProposalModel([action("commit"), final()]),
        tools=[ToolSpec("commit", "Commit once", lambda args, key: {"committed": True}, progress_key=progress)],
    )
    result = loop.run("mutating-progress", "Commit once")
    assert result["status"] == "completed"
    assert result["observations"][0]["result"] == {"committed": True}
    assert result["last_receipt"]["result"] == {"committed": True}
    assert loop.journal.get("mutating-progress/tool/1")["result"] == {"committed": True}


def test_verifier_memory_update_requires_a_new_proposal(memory, loops):
    memory.put_evidence("old", "Prior fact", "alice", "work", "fixture")
    memory.put_evidence("correction", "Corrected fact", "alice", "work", "fixture")

    def verify(decision, state):
        if memory.get("old")["status"] == "active":
            memory.retract("old", "correction")
        return []

    model = ProposalModel([final(["old"]), final(["correction"])])
    result = loops(model, verifier=verify).run("verify-revision", "Use current evidence")
    assert result["status"] == "completed"
    assert result["repairs"] == 1
    assert len(model.contexts) == 2
    assert result["decision"]["evidence_ids"] == ["correction"]


POLICY = {"restrict_access": False, "deadline_check": True}


def test_terminal_action_ends_the_run_without_a_read_back_call(loops):
    committed = []

    def commit(arguments, action_id):
        committed.append(dict(arguments))
        return {"receipt_id": action_id, "policy": dict(arguments)}

    model = ProposalModel([action("commit_policy", POLICY)])
    tool = ToolSpec("commit_policy", "Commit the policy; success ends the run", commit,
                    terminal=True, terminal_answer=lambda result: _policy_json(result["policy"]))
    result = loops(model, tools=[tool]).run("terminal", "Commit the collaboration policy")

    assert result["status"] == "completed"
    assert committed == [POLICY]
    # One decision, no call spent reading the receipt back.
    assert len(model.contexts) == 1
    assert _policy_json(POLICY) == result["answer"]


def test_terminal_action_still_runs_the_completion_verifier(loops):
    seen = []

    def commit(arguments, action_id):
        return {"receipt_id": action_id, "policy": dict(arguments)}

    def verify(decision, state):
        seen.append(decision["answer"])
        return ["Answer does not describe the committed policy."] if len(seen) == 1 else []

    model = ProposalModel([action("commit_policy", POLICY), final()])
    tool = ToolSpec("commit_policy", "Commit the policy; success ends the run", commit,
                    terminal=True, terminal_answer=lambda result: "wrong")
    result = loops(model, tools=[tool], verifier=verify).run("terminal-verify", "Commit, then answer")

    assert seen == ["wrong", "Confirmed"]
    assert result["status"] == "completed"
    # The rejected receipt went back to the model instead of being trusted.
    assert len(model.contexts) == 2


def test_terminal_answer_projection_failure_is_reported_not_swallowed(loops):
    def commit(arguments, action_id):
        return {"receipt_id": action_id}

    def broken(result):
        raise KeyError("policy")

    tool = ToolSpec("commit_policy", "Commit the policy", commit, terminal=True, terminal_answer=broken)
    result = loops(ProposalModel([action("commit_policy", POLICY)]), tools=[tool]).run(
        "terminal-broken", "Commit the collaboration policy"
    )

    assert result["status"] == "tool_configuration_error"
    assert "answer projection failed" in result["reason"]


def test_unresolved_actions_are_supplied_as_continuing_state(loops):
    model = ProposalModel([final(), final()])
    loop = loops(model)
    loop.journal.prepare("carry/tool/0", "send", {"to": "lin"})

    first = loop.run("carry", "Answer using the current state")
    second = loop.run("other-run", "Answer using the current state")

    assert first["status"] == second["status"] == "completed"
    assert model.contexts[0]["continuing_state"] == [{
        "action_id": "carry/tool/0", "tool": "send", "status": "prepared",
        "arguments": {"to": "lin"}, "error": None,
    }]
    # Continuing state is scoped to its own run, not leaked into another thread.
    assert model.contexts[1]["continuing_state"] == []


def _seed_preference(memory):
    for evidence_id in ("E-old", "E-fix", "E-current"):
        memory.put_evidence(evidence_id, f"Fact {evidence_id}", "alice", "preference", "fixture")
    memory.derive("D-current", "Supported interpretation", "alice", "preference", [["E-current"]])
    memory.derive("D-stale", "Obsolete interpretation", "alice", "preference", [["E-old"]])
    memory.retract("E-old", "E-fix")


def test_state_strategy_holds_conclusions_and_reads_evidence_on_request(memory, loops):
    _seed_preference(memory)

    def propose(context, index):
        if index == 0:
            # Current conclusions only: the surviving belief plus the notice that
            # the earlier one was withdrawn. No raw evidence yet.
            assert [record["id"] for record in context["memory"]] == ["D-current", "revision-of-E-old"]
            return action("recall", {"kind": "evidence"})
        recalled = [record["id"] for record in context["observations"][-1]["result"]["records"]]
        assert set(recalled) == {"E-fix", "E-current"}
        return final(["D-current", "E-current"])

    loop = loops(ProposalModel(propose), limits=Limits(max_context_chars=64000, max_observation_chars=32000))
    result = loop.run("state-default", "Decide from the current state", strategy="state")

    assert result["status"] == "completed"
    assert len(loop_touch := [item["tool"] for item in result["observations"]]) == 1
    assert loop_touch == ["recall"]


def test_state_strategy_rejects_citing_evidence_that_was_never_shown(memory, loops):
    _seed_preference(memory)
    model = ProposalModel([final(["E-current"])])
    loop = loops(model, limits=Limits(max_repairs=1))

    result = loop.run("state-unshown", "Decide from the current state", strategy="state")

    assert result["status"] == "verification_failed"
    assert "E-current" in " ".join(result["feedback"])


def test_oversized_observation_degrades_to_fit_instead_of_ending_the_run(memory, loops):
    memory.put_evidence("big", "x" * 3000, "alice", "preference", "fixture")
    model = ProposalModel([action("recall", {}), final()])
    loop = loops(model, limits=Limits(max_context_chars=3200, max_observation_chars=4000))

    result = loop.run("tight-budget", "Review the stored preference")

    assert result["status"] == "completed"
    observation = model.contexts[1]["observations"][0]
    assert observation["truncated"] is True
    assert len(observation["result"]) <= 200


def test_recall_result_shrinks_record_by_record_under_tight_budget(memory, loops):
    for index in range(6):
        memory.put_evidence(f"E{index}", "y" * 400, "alice", "preference", "fixture")
    model = ProposalModel([action("recall", {}), final()])
    loop = loops(model, limits=Limits(max_context_chars=3200, max_observation_chars=4000))

    # State-first keeps the archive out of the default context, so the recall
    # result is what has to be trimmed to fit.
    result = loop.run("trimmed-recall", "Review the stored preferences", strategy="state")

    assert result["status"] == "completed"
    observation = model.contexts[1]["observations"][0]
    assert observation["truncated"] is True
    trimmed = observation["result"]
    # A structured result stays structured: some records survive, the rest are counted.
    assert isinstance(trimmed, dict) and trimmed["records"]
    assert trimmed["omitted_records"] == 6 - len(trimmed["records"])


def test_focus_subject_rejects_citing_another_persons_record(memory, loops):
    memory.put_evidence("mine", "Maya's own finding", "Maya", "confidentiality", "audit")
    memory.put_evidence("theirs", "Noah's finding", "Noah", "other_person", "audit")
    model = ProposalModel([final(["theirs", "mine"]), final(["mine"])])
    loop = loops(model, limits=Limits(max_repairs=2))

    result = loop.run("focus", "Decide for Maya only", focus_subject="Maya")

    assert result["status"] == "completed"
    assert "concerns 'Noah'" in " ".join(result["feedback"])
    assert len(model.contexts) == 2
    # The foreign record stays visible in the archive; only citing it is refused.
    assert {record["id"] for record in model.contexts[1]["memory"]} >= {"theirs", "mine"}


def test_recall_can_be_narrowed_to_one_record_or_a_bounded_number(memory, loops):
    for index in range(5):
        memory.put_evidence(f"E{index}", f"Fact {index}", "alice", "preference", "fixture")
    model = ProposalModel([
        action("recall", {"limit": 2}),
        action("recall", {"id": "E1"}),
        final(),
    ])
    loop = loops(model, limits=Limits(max_context_chars=64000, max_observation_chars=32000))

    result = loop.run("granular-recall", "Read the archive narrowly")

    assert result["status"] == "completed"
    recent = result["observations"][0]["result"]
    assert [record["id"] for record in recent["records"]] == ["E3", "E4"]
    assert recent["omitted_records"] == 3
    single = result["observations"][1]["result"]
    assert [record["id"] for record in single["records"]] == ["E1"]


def test_unusable_recall_limit_is_repaired_before_dispatch(memory, loops):
    memory.put_evidence("E0", "Fact 0", "alice", "preference", "fixture")
    model = ProposalModel([action("recall", {"limit": 99}), final()])
    loop = loops(model, limits=Limits(max_repairs=1))

    result = loop.run("bad-limit", "Read the archive")

    assert result["status"] == "completed"
    assert "recall.limit" in " ".join(result["feedback"])
    assert result["observations"] == []


def test_state_mode_reports_what_arrived_since_the_last_decision(memory, loops):
    memory.put_evidence("E1", "First finding", "alice", "preference", "fixture")
    first = ProposalModel([final()])
    loop = loops(first)
    assert loop.run("first-thought", "Decide now", strategy="state")["status"] == "completed"
    assert first.contexts[0]["since_last_decision"] == []

    memory.put_evidence("E2", "A later report arrived", "alice", "preference", "fixture")
    second = ProposalModel([final()])
    result = loops(second).run("second-thought", "Decide again", strategy="state")

    assert result["status"] == "completed"
    delta = second.contexts[0]["since_last_decision"]
    assert [record["id"] for record in delta] == ["E2"]
    assert "later report" in delta[0]["text"]
    # The archive itself stays out of the default state context.
    assert second.contexts[0]["memory"] == []


def test_state_mode_can_cite_records_it_was_shown_in_the_delta(memory, loops):
    memory.put_evidence("E1", "First finding", "alice", "preference", "fixture")
    loops(ProposalModel([final()])).run("delta-cite-a", "Decide now", strategy="state")
    memory.put_evidence("E2", "A later finding", "alice", "preference", "fixture")

    model = ProposalModel([final(["E2"])])
    result = loops(model).run("delta-cite-b", "Decide again", strategy="state")

    assert result["status"] == "completed"
    assert result["feedback"] == []


@pytest.mark.parametrize("policy", ["linked", "source"])
def test_state_citation_policies_distinguish_a_live_alternative_from_an_original(memory, loops, policy):
    _seed_preference(memory)
    memory.derive("D-alternative", "A precaution is still supported", "alice", "preference",
                  [["E-old", "E-current"], ["D-current"]])

    def propose(context, index):
        if index == 0:
            return action("commit", evidence_ids=["D-alternative"])
        if not context["observations"]:
            return action("recall", {"id": "E-current"}, evidence_ids=["D-alternative"])
        return action("commit", evidence_ids=["E-current"])

    loop = loops(ProposalModel(propose), tools=[ToolSpec("commit", "Submit", lambda args, key: {}, terminal=True)])
    result = loop.run("proof", "Submit a justified choice", strategy="state", state_citations=policy)
    assert result["status"] == "completed"
    assert [o["tool"] for o in result["observations"]] == (
        ["commit"] if policy == "linked" else ["recall", "commit"]
    )
    assert result["repairs"] == (0 if policy == "linked" else 1)
    with pytest.raises(ValueError, match="different inputs"):
        loop.run("proof", "Submit a justified choice", strategy="state", state_citations="legacy")


@pytest.mark.parametrize("reference", ["D-retold", "D-cross-subject", "D-hidden"])
def test_linked_state_rejects_stale_foreign_and_unseen_support(memory, loops, reference):
    _seed_preference(memory)
    memory.put_evidence("E-bob", "A report about Bob", "bob", "preference", "fixture")
    memory.write_cursor(memory.revision)
    memory.derive("D-retold", "An obsolete conclusion repeated", "alice", "preference", [["E-old"]])
    memory.derive("D-cross-subject", "Alice needs a precaution", "alice", "preference",
                  [["E-current", "E-bob"], ["E-old"]])
    memory.derive("D-hidden", "x" * 5000, "alice", "preference", [["E-current"]])
    model = ProposalModel([action("commit", evidence_ids=[reference])])
    loop = loops(model, tools=[ToolSpec("commit", "Submit", lambda args, key: {}, terminal=True)],
                 limits=Limits(max_context_chars=4200, max_repairs=1))
    result = loop.run("misuse", "Submit a justified choice", strategy="state", focus_subject="alice",
                      state_citations="linked")

    if reference == "D-retold":
        assert reference in {r["id"] for r in model.contexts[0]["since_last_decision"]}
    if reference == "D-cross-subject":
        assert reference in {r["id"] for r in model.contexts[0]["memory"]}
    if reference == "D-hidden":
        assert reference not in {r["id"] for r in model.contexts[0]["memory"]}
    assert result["status"] == "verification_failed"
    assert result["observations"] == []
    assert reference in result["reason"]


@pytest.mark.parametrize("reference", ["delta", "receipt", "empty", "trimmed"])
def test_source_state_requires_original_actually_displayed_by_recall(memory, loops, reference):
    memory.put_evidence("seed", "Existing fact", "alice", "preference", "fixture")
    memory.write_cursor(memory.revision)
    memory.put_evidence("original", "x" * (6000 if reference == "trimmed" else 50),
                        "alice", "preference", "fixture")

    def propose(context, index):
        if reference in {"receipt", "trimmed"} and index == 0:
            return action("recall", {"id": "original"})
        if reference == "receipt":
            return action("commit", evidence_ids=[context["observations"][0]["action_id"]])
        return action("commit", evidence_ids=[] if reference == "empty" else ["original"])

    model = ProposalModel(propose)
    loop = loops(model, tools=[ToolSpec("commit", "Submit", lambda args, key: {}, terminal=True)],
                 limits=Limits(max_context_chars=3400, max_observation_chars=8000, max_repairs=1))
    result = loop.run("require-recall", "Submit a justified choice", strategy="state", state_citations="source")

    assert result["status"] == "verification_failed"
    assert not any(o["tool"] == "commit" for o in result["observations"])
    if reference == "trimmed":
        # It exists in the durable tool result but the model saw only a fragment.
        assert result["observations"][0]["result"]["records"][0]["id"] == "original"
        assert isinstance(model.contexts[1]["observations"][0]["result"], str)
