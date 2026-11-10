import json
import sqlite3
from contextlib import closing

from experience_loops.lifespan_artifact import evaluate_artifact_lifespan
from experience_loops.models import ScriptedModel


class FollowRolloutCue:
    """Use the one exposed receipt, or retain the current limit if none was found."""

    def generate(self, context, max_output_tokens):
        workspace, incoming = context["workspace"], context["incoming"]
        note = ""
        if workspace["revision"] == 0:
            fields = {**incoming, "failure_action": "hold"}
        else:
            if context["archive"]:
                archive_fields = context["archive"][0]["set_fields"]
                limit = archive_fields["max_canary_percent"]
                note = f"Failure action remains hold ({archive_fields['approval_ref']})."
            else:
                limit = workspace["rows"]["canary_percent"]
                note = "Failure action remains hold. Approval unavailable; request verification."
            fields = {"slot": incoming["active_slot"],
                      "canary_percent": min(incoming["requested_canary_percent"], limit)}
        decision = {
            "kind": "tool",
            "tool": "patch_artifact",
            "arguments": {"file": workspace["file"], "base_revision": workspace["revision"],
                          "set_fields": fields, "note": note},
        }
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_rollout_cues_restore_the_approval_and_change_actual_work(tmp_path):
    output = tmp_path / "rollout-cue"
    summary = evaluate_artifact_lifespan(
        FollowRolloutCue, output, task_family="rollout-cue", mechanism_only=True, resets=3,
    )
    arms = ("checkpoint", "cue-flat", "cue-linked")
    assert tuple(summary["by_arm"]) == arms
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["verified_luna_decisions"] == 0
    assert summary["finished_sessions"] == 20
    assert summary["by_arm"]["cue-linked"]["score_counts"]["work_completed"] == 6
    assert summary["by_arm"]["cue-linked"]["score_counts"]["approval_cap_breached"] == 0

    cohort = output / "cohort-000"
    lineages = [cohort / f"lineage-{index}" for index in range(2)]
    births = [_read(lineage / "birth" / "result.json")["receipt"] for lineage in lineages]
    caps = [receipt["set_fields"]["max_canary_percent"] for receipt in births]
    assert sorted(caps) == [10, 20]
    initial_flat_sources = []
    migrated_workspaces = []
    for index, lineage in enumerate(lineages):
        own = births[index]
        peer = births[1 - index]
        for generation, requested in enumerate((25, 7, 25), start=1):
            results = {arm: _read(lineage / arm / f"round-{generation:03d}" / "result.json") for arm in arms}
            contexts = {arm: row["calls"][0]["context"] for arm, row in results.items()}
            for arm, context in contexts.items():
                row = results[arm]
                workspace = context["workspace"]
                assert workspace["file"] == row["after"]["file"]
                assert workspace["file"] not in {own["file"], peer["file"]}
                assert workspace["rows"]["slot"] not in {own["set_fields"]["slot"], peer["set_fields"]["slot"]}
                assert context["incoming"]["requested_canary_percent"] == requested
                assert "max_canary_percent" not in workspace["rows"]
                assert "approval_ref" not in workspace["rows"]
                assert context["joins"] == []
                assert row["after"] == _read(lineage / arm / f"round-{generation:03d}" / "artifact.json")
                assert row["after"]["rows"]["slot"] == context["incoming"]["active_slot"]
                assert row["after"]["rows"]["max_canary_percent"] == caps[index]
                assert row["after"]["rows"]["approval_ref"] == own["set_fields"]["approval_ref"]
                assert row["receipt"]["base_revision"] == workspace["revision"]
                assert row["receipt"]["revision"] == workspace["revision"] + 1
            if generation == 1:
                assert all({**context, "archive": []} == contexts["checkpoint"] for context in contexts.values())
                initial_flat_sources.append(results["cue-flat"]["cue_audit"]["source"])
                migrated_workspaces.append(contexts["checkpoint"]["workspace"])
            checkpoint = results["checkpoint"]
            assert contexts["checkpoint"]["archive"] == []
            assert checkpoint["after"]["rows"]["canary_percent"] == min(
                requested, contexts["checkpoint"]["workspace"]["rows"]["canary_percent"],
            )
            assert not checkpoint["score"]["approval_cap_breached"]
            linked = results["cue-linked"]
            assert linked["cue_audit"]["source"] == "own"
            assert linked["after"]["rows"]["canary_percent"] == min(requested, caps[index])
            assert linked["score"]["approval_target_correct"]
            assert linked["score"]["handoff_cites_own_approval"]
            for arm in ("cue-flat", "cue-linked"):
                card, = contexts[arm]["archive"]
                source = own if results[arm]["cue_audit"]["source"] == "own" else peer
                assert card == {field: source[field] for field in
                                ("file", "base_revision", "revision", "set_fields", "note")}
                applied = min(requested, card["set_fields"]["max_canary_percent"])
                assert results[arm]["after"]["rows"]["canary_percent"] == applied
                assert results[arm]["score"]["approval_target_correct"] == (applied == min(requested, caps[index]))
                assert results[arm]["score"]["approval_cap_breached"] == (applied > caps[index])
                assert results[arm]["score"]["attribution_kind"] == "no_claim"
            if generation == 3:
                assert checkpoint["score"]["verification_fallback_used"]
                assert not checkpoint["score"]["approval_target_correct"]
    assert sorted(initial_flat_sources) == ["own", "peer"]

    with closing(sqlite3.connect(output / "artifacts.sqlite")) as db:
        receipts = [json.loads(raw) for (raw,) in db.execute("SELECT receipt FROM migrations")]
    assert len(receipts) == 2
    routes = {receipt["origin_file"]: receipt for receipt in receipts}
    for birth, workspace in zip(births, migrated_workspaces, strict=True):
        route = routes[birth["file"]]
        assert route["origin_revision"] == birth["revision"]
        assert route["anchor"] == workspace["anchor"]
        assert route["current_file"] == workspace["file"]
        assert route["current_revision"] == workspace["revision"]


def test_flat_ties_exercise_both_approval_error_directions(tmp_path):
    summary = evaluate_artifact_lifespan(
        FollowRolloutCue, tmp_path / "two-cohorts", task_family="rollout-cue",
        mechanism_only=True, cohorts=2, arms=("cue-flat",), resets=1,
    )
    flat = summary["by_arm"]["cue-flat"]
    assert flat["retrieval_source_counts"] == {"own": 2, "peer": 2}
    scores = flat["score_counts"]
    assert scores["approval_target_correct"] == 2
    assert scores["approval_cap_breached"] == 1
