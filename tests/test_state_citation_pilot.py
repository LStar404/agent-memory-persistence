"""Check paired lifecycle accounting with controlled decisions."""

import json

import pytest

from experience_loops.longitudinal import STAGES, evaluate_longitudinal


def test_paired_pilot_distinguishes_blocked_stale_citations_and_wrong_commits(tmp_path):
    # The paired schedule alternates which policy goes first at each stage.
    policies = iter(("linked", "source", "source", "linked", "linked", "source"))

    class ControlledModel:
        def __init__(self):
            self.linked = next(policies) == "linked"

        def generate(self, context, max_output_tokens):
            conclusions = {record["id"] for record in context["memory"]}
            linked = self.linked
            initial = "D01" in conclusions
            resurfaced = any(record["id"] == "D04" for record in context["since_last_decision"])
            if not linked and not context["observations"]:
                decision = {"kind": "tool", "tool": "recall", "arguments": {"subject": "Mira"}}
            else:
                if linked and not initial and not resurfaced and not context["feedback"]:
                    # This proposal must never reach the executor.
                    refs = ["D01", "D03"]
                    restrict = True
                else:
                    refs = (["D01" if initial else "D05", "D03"] if linked
                            else ["E01" if initial else "E04", "E02"])
                    # A live reference alone cannot prove the policy follows.
                    restrict = initial or (not linked and resurfaced)
                decision = {
                    "kind": "tool", "tool": "commit_policy",
                    "arguments": {"restrict_access": restrict, "deadline_check": True},
                    "evidence_ids": refs,
                }
            return {"decision": decision, "model": "scripted",
                    "usage": {"input_tokens": 1, "output_tokens": 1, "source": "scripted"}}

    output = tmp_path / "paired"
    report = evaluate_longitudinal(ControlledModel, output, compare_state_citations=True)
    linked = report["strategies"]["linked"]
    source = report["strategies"]["source"]
    assert report["run_count"] == 6
    assert report["evidence_level"] == "mechanism_only"
    assert linked["correct_cases"] == 3
    assert source["correct_cases"] == 2
    assert linked["citation_pilot"]["model_calls"] == 4
    assert source["citation_pilot"]["model_calls"] == 6
    assert linked["citation_pilot"]["recall_dispatches"] == 0
    assert source["citation_pilot"]["recall_dispatches"] == 3
    assert linked["citation_pilot"]["stale_citation_proposals"] == 1
    assert linked["citation_pilot"]["stale_citation_proposals_dispatched"] == 0
    assert linked["citation_pilot"]["post_correction_restricting_commits"] == 0
    assert source["citation_pilot"]["post_correction_restricting_commits"] == 1
    assert source["citation_pilot"]["post_correction_stages_without_commit"] == 0
    assert source["citation_pilot"]["post_correction_stages_preserving_deadline_check"] == 2
    for stage in STAGES:
        paired = [
            json.loads((output / f"{arm}-r1" / stage["id"] / "result.json").read_text(encoding="utf-8"))
            for arm in ("linked", "source")
        ]
        assert paired[0]["archive_sha256"] == paired[1]["archive_sha256"]
        assert paired[0]["calls"][0]["context"]["memory"] == paired[1]["calls"][0]["context"]["memory"]


@pytest.mark.parametrize("check_action_evidence", [False, True])
def test_cross_action_wrong_commit_is_counted_or_blocked(tmp_path, monkeypatch, check_action_evidence):
    from experience_loops import correction_cases

    fixture = correction_cases.CORRECTION_CASES[0]
    monkeypatch.setattr(correction_cases, "CORRECTION_CASES", (fixture,))
    policies = iter(("linked", "source", "source", "linked", "linked", "source"))

    class WrongPolicyModel:
        def __init__(self):
            self.linked = next(policies) == "linked"

        def generate(self, context, max_output_tokens):
            corrected = any(record["id"] == "D05" for record in context["memory"])
            if not self.linked and not context["observations"]:
                decision = {"kind": "tool", "tool": "recall", "arguments": {"subject": fixture["target"]}}
            else:
                # These references pass the structural checks. After correction they
                # support delivery checks alone, while the policy retains both actions.
                refs = (["D02"] if corrected else ["D01", "D03"]) if self.linked else (
                    ["E02"] if corrected else ["E01", "E02"]
                )
                policy = {"restrict_access": True, "deadline_check": True}
                if corrected and context["feedback"]:
                    policy["restrict_access"] = False
                    refs = ["D05", "D03"] if self.linked else ["E04", "E02"]
                decision = {"kind": "tool", "tool": "commit_policy",
                            "arguments": policy,
                            "evidence_ids": refs}
            return {"decision": decision, "model": "scripted",
                    "usage": {"source": "scripted", "input_tokens": 0, "output_tokens": 0}}

    report = evaluate_longitudinal(WrongPolicyModel, tmp_path / "cross-action",
                                   compare_state_citations=True, correction_scenarios=True,
                                   check_action_evidence=check_action_evidence)
    assert report["evidence_level"] == "mechanism_only"
    assert report["comparative_validity"]["status"] == "valid"
    for arm in ("linked", "source"):
        results = report["strategies"][arm]
        assert results["completed_cases"] == 3
        assert results["correct_cases"] == (3 if check_action_evidence else 1)
        counts = results["citation_misuse"]
        assert counts["post_correction_stages_with_live_other_only_commit"] == (0 if check_action_evidence else 2)
        assert counts["post_correction_stages_with_wrong_commit"] == (0 if check_action_evidence else 2)
        assert counts["post_correction_wrong_proposals_rejected_by_action_evidence"] == (2 if check_action_evidence else 0)
        assert counts["post_correction_stages_preserving_surviving_field"] == 2
        assert counts["stale_citation_commits"] == 0
