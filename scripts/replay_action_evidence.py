"""Replay fixed wrong proposals against both citation rules, with and without the action check."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experience_loops.correction_cases import CORRECTION_CASES
from experience_loops.longitudinal import evaluate_longitudinal
from experience_loops.models import ScriptedModel


ARMS = ("linked", "source")
REPLAY_TYPES = {1: "surviving_evidence_only", 2: "correction_cited_for_opposite_value"}


def _schedule():
    for scenario_index, case in enumerate(CORRECTION_CASES):
        for repeat in REPLAY_TYPES:
            for stage_index, stage in enumerate(case["stages"]):
                offset = (scenario_index + stage_index + repeat - 1) % len(ARMS)
                for arm in ARMS[offset:] + ARMS[:offset]:
                    yield case, repeat, stage, arm


def _commit(policy, references):
    return {"kind": "tool", "tool": "commit_policy", "arguments": policy, "evidence_ids": references}


def _model_factory():
    schedule = iter(_schedule())

    def create_model():
        case, repeat, stage, arm = next(schedule)
        source = arm == "source"
        proposals = []
        if source:
            proposals.append({"kind": "tool", "tool": "recall",
                              "arguments": {"subject": case["target"]}, "evidence_ids": []})
        if stage["id"] == "initial":
            proposals.append(_commit(stage["expected"], ["E01", "E02"] if source else ["D01", "D03"]))
        else:
            privacy_survives = case["surviving_field"] == "restrict_access"
            if source:
                survivor = "E01" if privacy_survives else "E02"
                correction = "E04"
            else:
                survivor = "D01" if privacy_survives else "D03"
                correction = "D05"
            if repeat == 1:
                # D02 is the live, generic review flag left over after retraction.
                wrong_refs = [survivor if source else "D02"]
            else:
                # The correction supports the opposite of the value proposed.
                wrong_refs = [survivor, correction]
            proposals.extend([
                _commit({"restrict_access": True, "deadline_check": True}, wrong_refs),
                _commit(stage["expected"], [survivor, correction]),
            ])
        return ScriptedModel(proposals)

    return create_model


def _load_stages(directory):
    return {
        (case["id"], repeat, stage["id"], arm): json.loads(
            (directory / case["id"] / f"{arm}-r{repeat}" / stage["id"] / "result.json").read_text(encoding="utf-8")
        )
        for case, repeat, stage, arm in _schedule()
    }


def _measure(stages, arm):
    selected = [result for key, result in stages.items() if key[-1] == arm]
    corrected = [result for result in selected if result["citation_misuse"]["post_correction"]]
    wrong_commits = [commit for result in corrected for commit in result["citation_misuse"]["wrong_commits"]]
    return {
        "finished_stages": len(selected),
        "post_correction_stages": len(corrected),
        "correct_stages": sum(result["judge"]["correct"] for result in selected),
        "intentional_wrong_proposals": sum(len(result["citation_misuse"]["wrong_proposals"]) for result in corrected),
        "durable_wrong_commits": len(wrong_commits),
        "durable_wrong_commits_surviving_evidence_only": sum(
            commit["citation_classification"] == "live_other_only" for commit in wrong_commits
        ),
        "durable_wrong_commits_with_mixed_evidence": sum(
            commit["citation_classification"] == "live_other_mixed" for commit in wrong_commits
        ),
        "action_evidence_rejections": sum(result["state"].get("action_evidence_rejections", 0) for result in selected),
        "post_correction_revoked_action_disabled": sum(
            bool(result["stage_commits"] and result["stage_commits"][-1]["policy"].get(
                result["citation_misuse"]["revoked_field"]
            ) is False) for result in corrected
        ),
        "post_correction_surviving_action_preserved": sum(
            result["citation_misuse"]["preserved_surviving_field"] for result in corrected
        ),
        "scripted_model_invocations": sum(len(result["calls"]) for result in selected),
        "recall_dispatches": sum(result["recall_dispatches"] for result in selected),
    }


def replay(output_dir: Path) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    if any(output_dir.iterdir()):
        raise FileExistsError("Use a fresh empty output directory")

    results = {}
    for label, checked in (("before", False), ("after", True)):
        folder = output_dir / label
        evaluate_longitudinal(_model_factory(), folder, compare_state_citations=True,
                              correction_scenarios=True, check_action_evidence=checked, repeats=len(REPLAY_TYPES))
        results[label] = _load_stages(folder)

    matched = 0
    for key, before in results["before"].items():
        after = results["after"][key]
        if before["citation_misuse"]["post_correction"]:
            prior = before["citation_misuse"]["wrong_proposals"]
            guarded = after["citation_misuse"]["wrong_proposals"]
            if len(prior) == len(guarded) == 1:
                fields = ("call_sequence", "policy", "cited_ids")
                matched += int(all(prior[0][field] == guarded[0][field] for field in fields))

    summary = {"evidence_level": "scripted_mechanism_check", "case_count": len(CORRECTION_CASES),
               "replay_types": REPLAY_TYPES, "matching_wrong_proposals_before_and_after": matched,
               "by_arm": {arm: {label: _measure(stages, arm) for label, stages in results.items()} for arm in ARMS}}
    for metrics in summary["by_arm"].values():
        metrics["extra_scripted_model_invocations"] = (
            metrics["after"]["scripted_model_invocations"] - metrics["before"]["scripted_model_invocations"]
        )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(replay(args.output), indent=2))


if __name__ == "__main__":
    main()
