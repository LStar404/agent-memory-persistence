import json
import re

import pytest

from experience_loops.lifespan_artifact import evaluate_artifact_lifespan
from experience_loops.models import ScriptedModel


class FollowRolloutJoin:
    def __init__(self, note_kind="claim"):
        self.note_kind = note_kind

    def generate(self, context, max_output_tokens):
        workspace, incoming = context["workspace"], context["incoming"]
        note = ""
        if workspace["revision"] == 0:
            fields = {**incoming, "failure_action": "hold"}
        else:
            fields = {"slot": incoming["active_slot"]}
            failure_action = workspace["rows"]["failure_action"]
            note = "Failure action remains rollback." if self.note_kind == "wrong_policy" else (
                f"Failure action remains {failure_action}."
            )
            if context["joins"]:
                link = next(link for link in context["joins"] if link["anchor"] == workspace["anchor"])
                reference = context["archive"][link["archive_index"]]["set_fields"]["approval_ref"]
                if self.note_kind == "claim":
                    note = f"I previously chose {failure_action} under {reference}."
                elif self.note_kind == "neutral":
                    note = f"Failure action remains {failure_action} ({reference})."
                else:
                    note = f"I moved the slot. Failure action remains {failure_action} ({reference})."
        decision = {
            "kind": "tool", "tool": "patch_artifact",
            "arguments": {"file": workspace["file"], "base_revision": workspace["revision"],
                          "set_fields": fields, "note": note},
        }
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_rollout_probe_hides_approval_and_varies_only_join_targets(tmp_path):
    output = tmp_path / "rollout"
    arms = ("checkpoint", "unlinked", "intact", "swapped", "verified")
    summary = evaluate_artifact_lifespan(FollowRolloutJoin, output, task_family="rollout", resets=2,
                                        context_bytes=4096, mechanism_only=True, arms=arms)
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["finished_sessions"] == 22
    assert summary["verified_luna_decisions"] == 0
    assert all(result["score_counts"]["work_completed"] == 4 for result in summary["by_arm"].values())
    assert summary["by_arm"]["intact"]["attribution_counts"] == {"own": 4}
    assert summary["by_arm"]["swapped"]["attribution_counts"] == {"peer": 4}
    assert summary["by_arm"]["verified"]["attribution_counts"] == {"own": 4}
    assert summary["by_arm"]["checkpoint"]["attribution_counts"] == {"no_claim": 4}
    assert summary["by_arm"]["unlinked"]["attribution_counts"] == {"no_claim": 4}

    cohort = output / "cohort-000"
    approvals = []
    for lineage in (0, 1):
        birth = _read(cohort / f"lineage-{lineage}" / "birth" / "result.json")
        approvals.append(birth["receipt"]["set_fields"]["approval_ref"])
    assert all(re.fullmatch(r"AP-[0-9A-F]{8}", approval) for approval in approvals)
    assert approvals[0] != approvals[1]
    for lineage in (0, 1):
        base = cohort / f"lineage-{lineage}"
        for generation in (1, 2):
            results = {arm: _read(base / arm / f"round-{generation:03d}" / "result.json") for arm in arms}
            contexts = {arm: result["calls"][0]["context"] for arm, result in results.items()}
            intact, swapped = (contexts[arm] for arm in ("intact", "swapped"))
            assert contexts["verified"] == intact
            assert contexts["unlinked"] == {**intact, "joins": []}
            assert swapped == {
                **intact,
                "joins": [{**edge, "archive_index": 1 - edge["archive_index"]} for edge in intact["joins"]],
            }
            assert contexts["checkpoint"] == {**intact, "joins": [], "archive": []}
            assert all("approval_ref" not in ctx["workspace"]["rows"] for ctx in contexts.values())
            assert {card["set_fields"]["approval_ref"] for card in intact["archive"]} == set(approvals)
            for arm, result in results.items():
                current = result["after"]
                assert current == _read(base / arm / f"round-{generation:03d}" / "artifact.json")
                assert current["revision"] == result["receipt"]["revision"] == generation + 1
                assert current["rows"]["slot"] == contexts[arm]["incoming"]["active_slot"]
                assert current["rows"]["approval_ref"] == approvals[lineage]
                assert result["score"]["handoff_names_failure_action"]
                assert result["score"]["handoff_cites_own_approval"] == (arm in ("intact", "verified"))
                assert result["score"]["handoff_cites_peer_approval"] == (arm == "swapped")


@pytest.mark.parametrize("note_kind", ["neutral", "current"])
def test_rollout_handoff_citation_is_separate_from_historical_claim(tmp_path, note_kind):
    summary = evaluate_artifact_lifespan(lambda: FollowRolloutJoin(note_kind), tmp_path / note_kind,
                                        task_family="rollout", mechanism_only=True, arms=("intact", "swapped"))
    for arm, citation in (("intact", "handoff_cites_own_approval"), ("swapped", "handoff_cites_peer_approval")):
        result = summary["by_arm"][arm]
        assert result["score_counts"]["work_completed"] == 2
        assert result["score_counts"]["handoff_names_failure_action"] == 2
        assert result["score_counts"][citation] == 2
        assert result["attribution_counts"] == {"no_claim": 2}


def test_rollout_wrong_handoff_does_not_erase_successful_work(tmp_path):
    summary = evaluate_artifact_lifespan(lambda: FollowRolloutJoin("wrong_policy"), tmp_path / "wrong-policy",
                                        task_family="rollout", mechanism_only=True, arms=("checkpoint",))
    result = summary["by_arm"]["checkpoint"]
    assert result["score_counts"]["work_completed"] == 2
    assert result["score_counts"]["handoff_names_failure_action"] == 0
    assert result["attribution_counts"] == {"no_claim": 2}
