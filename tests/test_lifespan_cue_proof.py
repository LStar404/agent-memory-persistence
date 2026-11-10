import json

import pytest

from test_lifespan_rollout_cue import FollowRolloutCue

from experience_loops.lifespan_artifact import ArtifactStore, evaluate_artifact_lifespan


def _result(output, lineage, arm, generation):
    path = output / "cohort-000" / f"lineage-{lineage}" / arm / f"round-{generation:03d}" / "result.json"
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("distinct_slot_ids", [False, True])
def test_verified_binding_exposes_only_the_migration_relationship(tmp_path, distinct_slot_ids):
    output = tmp_path / "proof"
    summary = evaluate_artifact_lifespan(
        FollowRolloutCue, output, task_family="rollout-cue", mechanism_only=True,
        arms=("cue-linked", "cue-linked-proof"), resets=3, rename_each_reset=True,
        distinct_slot_ids=distinct_slot_ids,
    )
    assert summary["verified_luna_decisions"] == 0
    assert summary["finished_sessions"] == 14

    for lineage in (0, 1):
        for generation in (1, 2, 3):
            linked = _result(output, lineage, "cue-linked", generation)
            proof = _result(output, lineage, "cue-linked-proof", generation)
            control_context = linked["calls"][0]["context"]
            proof_context = dict(proof["calls"][0]["context"])
            card, = control_context["archive"]
            assert proof_context.pop("archive_binding") == {
                "current_file": proof["before"]["file"],
                "current_revision": proof["before"]["revision"],
                "origin_file": card["file"],
                "origin_revision": card["revision"],
                "migration_hops": generation,
                "archive_index": 0,
            }
            assert proof_context == control_context
            if distinct_slot_ids:
                assert control_context["workspace"]["rows"]["slot"].startswith("canary-")
                assert control_context["incoming"]["active_slot"].startswith("live-")
                assert "incoming.active_slot" in control_context["task"]
            assert proof["after"] == linked["after"]
            assert proof["score"]["work_completed"] and linked["score"]["work_completed"]


def test_missing_migration_does_not_expose_a_binding(tmp_path, monkeypatch):
    read_routes = ArtifactStore.migration_routes

    def omit_root_migration(store, root_scope, branch_scope):
        if branch_scope == "0/0/cue-linked-proof":
            return read_routes(store, branch_scope, branch_scope)
        return read_routes(store, root_scope, branch_scope)

    monkeypatch.setattr(ArtifactStore, "migration_routes", omit_root_migration)
    output = tmp_path / "unresolved"
    evaluate_artifact_lifespan(
        FollowRolloutCue, output, task_family="rollout-cue", mechanism_only=True,
        arms=("cue-linked-proof",), resets=2, rename_each_reset=True,
    )

    for generation in (1, 2):
        unresolved = _result(output, 0, "cue-linked-proof", generation)
        context = unresolved["calls"][0]["context"]
        assert unresolved["cue_audit"]["source"] == "unresolved"
        assert context["archive"] == []
        assert "archive_binding" not in context
        unaffected = _result(output, 1, "cue-linked-proof", generation)
        assert unaffected["calls"][0]["context"]["archive_binding"]["migration_hops"] == generation
