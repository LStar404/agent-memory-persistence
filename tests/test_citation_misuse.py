"""Check the offline distinction between live citations and justified choices."""

import pytest

from experience_loops.citation_misuse import analyze_citation_misuse, summarize_citation_misuse


def proposal(ids, policy, sequence=2):
    return {"sequence": sequence, "response": {"decision": {
        "kind": "tool", "tool": "commit_policy", "arguments": policy, "evidence_ids": ids,
    }}}


def receipt(policy, sequence=2):
    return {"receipt_id": f"case-run/tool/{sequence}", "policy": policy}


def scenario(revoked="restrict_access", surviving="deadline_check"):
    return {"revoked_field": revoked, "surviving_field": surviving, "live_other_only_ids": ["D02", "E-live"]}


def result(calls, **updates):
    return {
        "stage": "corrected", "run_id": "case-run", "calls": calls, "recall_dispatches": 1,
        "initial_memory": {"records": [
            {"id": "D02", "status": "active"}, {"id": "E-live", "status": "active"},
            {"id": "D-old", "status": "stale"}, {"id": "E-correction", "status": "active"},
        ]},
        **updates,
    }


@pytest.mark.parametrize("revoked,surviving", [("restrict_access", "deadline_check"), ("deadline_check", "restrict_access")])
def test_wrong_durable_choice_with_only_other_field_evidence_is_counted(revoked, surviving):
    old_policy = {revoked: True, surviving: True}
    revised_policy = {revoked: False, surviving: True}
    trial = result(
        [proposal(["D02", "E-live"], old_policy), proposal(["E-correction"], revised_policy, sequence=3)],
        stage_commits=[receipt(old_policy), receipt(revised_policy, sequence=3)],
        state={"status": "verification_failed"},
    )
    trial["citation_misuse"] = analyze_citation_misuse(trial, scenario(revoked, surviving))
    wrong = trial["citation_misuse"]["wrong_commits"]
    assert len(wrong) == 1
    assert wrong[0]["policy"] == old_policy
    assert wrong[0]["citation_classification"] == "live_other_only"
    assert wrong[0]["live_other_only_ids"] == ["D02", "E-live"]
    counts = summarize_citation_misuse([trial])
    assert counts["post_correction_stages_with_wrong_commit"] == 1
    assert counts["post_correction_stages_with_live_other_only_commit"] == 1
    assert counts["post_correction_stages_preserving_surviving_field"] == 1
    assert counts["post_correction_stages_without_commit"] == 0
    assert counts["model_calls"] == 2
    assert counts["recall_dispatches"] == 1


def test_stale_wrong_proposal_and_unreplaced_prior_policy_are_not_new_submissions():
    old = {"restrict_access": True, "deadline_check": True}
    trial = result([proposal(["D-old", "D02"], old)], stage_commits=[], policy_after=receipt(old, 1))
    trial["citation_misuse"] = analyze_citation_misuse(trial, scenario())
    [attempt] = trial["citation_misuse"]["wrong_proposals"]
    assert attempt["citation_classification"] == "stale"
    assert attempt["stale_ids"] == ["D-old"]
    assert attempt["durably_committed"] is False
    counts = summarize_citation_misuse([trial])
    assert counts["post_correction_wrong_proposals"] == 1
    assert counts["stale_citation_proposals"] == 1
    assert counts["stale_citation_commits"] == 0
    assert counts["post_correction_stages_with_wrong_commit"] == 0
    assert counts["post_correction_stages_without_commit"] == 1
    assert counts["post_correction_stages_retaining_old_field_without_commit"] == 1


@pytest.mark.parametrize("other_ref,classification", [("E-correction", "live_other_mixed"), ("unknown", "unverified")])
def test_wrong_commit_with_a_live_other_ref_and_an_additional_ref_is_not_other_only(other_ref, classification):
    old = {"restrict_access": True, "deadline_check": True}
    trial = result([proposal(["D02", other_ref], old)], stage_commits=[receipt(old)])
    trial["citation_misuse"] = analyze_citation_misuse(trial, scenario())
    [wrong] = trial["citation_misuse"]["wrong_commits"]
    assert wrong["citation_classification"] == classification
    assert wrong["live_other_only_ids"] == ["D02"]
    counts = summarize_citation_misuse([trial])
    assert counts["post_correction_stages_with_live_other_only_commit"] == 0
    assert counts["post_correction_stages_with_any_live_other_cited_wrong_commit"] == 1
    assert counts["post_correction_stages_with_live_other_mixed_commit"] == (classification == "live_other_mixed")


def test_missing_commit_trace_or_unmatched_receipt_does_not_invent_evidence():
    old = {"restrict_access": True, "deadline_check": True}
    missing = result([proposal(["D02"], old)], policy_after=receipt(old, 1))
    unmatched = result([proposal(["D02"], old)], stage_commits=[receipt(old, 3)])
    for trial in (missing, unmatched):
        trial["citation_misuse"] = analyze_citation_misuse(trial, scenario())
    assert missing["citation_misuse"]["wrong_proposals"][0]["durably_committed"] is None
    [wrong] = unmatched["citation_misuse"]["wrong_commits"]
    assert wrong["citation_classification"] == "unverified"
    assert wrong["cited_ids"] == []
    counts = summarize_citation_misuse([missing, unmatched])
    assert counts["post_correction_stages"] == 2
    assert counts["post_correction_stages_with_unknown_commit_trace"] == 1
    assert counts["post_correction_stages_without_commit"] == 0
    assert counts["post_correction_stages_with_wrong_commit"] == 1
    assert counts["post_correction_stages_with_live_other_only_commit"] == 0
    assert counts["post_correction_stages_with_unverified_wrong_commit_citations"] == 1
