import json
import sqlite3
from contextlib import closing

from test_lifespan_rollout_cue import FollowRolloutCue

from experience_loops.lifespan_artifact import ArtifactStore, evaluate_artifact_lifespan


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _round(lineage, arm, generation):
    return _read(lineage / arm / f"round-{generation:03d}" / "result.json")


def test_repeated_migrations_preserve_actual_work_and_retrieve_the_same_approval(tmp_path):
    output = tmp_path / "chain"
    summary = evaluate_artifact_lifespan(
        FollowRolloutCue, output, task_family="rollout-cue", mechanism_only=True,
        resets=3, rename_each_reset=True,
    )
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["verified_luna_decisions"] == 0
    assert summary["finished_sessions"] == 20
    assert summary["by_arm"]["cue-linked"]["score_counts"]["work_completed"] == 6

    with closing(sqlite3.connect(output / "artifacts.sqlite")) as db:
        routes = [(file, json.loads(raw))
                  for file, raw in db.execute("SELECT current_file, receipt FROM migrations")]

    for index in range(2):
        lineage = output / "cohort-000" / f"lineage-{index}"
        birth = _read(lineage / "birth" / "result.json")
        original = birth["receipt"]
        card = {field: original[field] for field in ("file", "base_revision", "revision", "set_fields", "note")}
        previous = {arm: birth["after"] for arm in summary["by_arm"]}
        seen_files = {original["file"]}
        seen_slots = {birth["after"]["rows"]["slot"]}
        for generation in range(1, 4):
            rows = {arm: _round(lineage, arm, generation) for arm in summary["by_arm"]}
            aliases = {(row["before"]["file"], row["before"]["rows"]["slot"]) for row in rows.values()}
            assert len(aliases) == 1
            file, slot = aliases.pop()
            assert file not in seen_files
            assert slot not in seen_slots
            seen_files.add(file)
            seen_slots.add(slot)

            for arm, row in rows.items():
                before = row["before"]
                prior = previous[arm]
                assert before == {**prior, "file": file, "rows": {**prior["rows"], "slot": slot}}
                assert any(
                    indexed_file == route["current_file"] == before["file"]
                    and route["origin_file"] == prior["file"]
                    and route["anchor"] == before["anchor"]
                    and route["origin_revision"] == route["current_revision"] == prior["revision"]
                    for indexed_file, route in routes
                )
                assert row["after"] == _read(lineage / arm / f"round-{generation:03d}" / "artifact.json")
                previous[arm] = row["after"]

            linked = rows["cue-linked"]
            assert linked["cue_audit"]["source"] == "own"
            assert linked["cue_audit"]["hops"] == generation
            assert linked["calls"][0]["context"]["archive"] == [card]


def test_linked_retrieval_survives_branch_revision_divergence(tmp_path, monkeypatch):
    patch = ArtifactStore.patch
    missed = False

    def miss_first_linked_patch(store, scope, arguments, action_id):
        nonlocal missed
        if scope == "0/0/cue-linked" and not missed:
            missed = True
            raise ValueError("Injected patch failure before writing")
        return patch(store, scope, arguments, action_id)

    monkeypatch.setattr(ArtifactStore, "patch", miss_first_linked_patch)
    output = tmp_path / "diverged"
    evaluate_artifact_lifespan(
        FollowRolloutCue, output, task_family="rollout-cue", mechanism_only=True,
        resets=3, rename_each_reset=True,
    )

    lineage = output / "cohort-000" / "lineage-0"
    first = _round(lineage, "cue-linked", 1)
    assert missed and first["receipt"] is None
    assert first["before"] == first["after"]
    original_archive = first["calls"][0]["context"]["archive"]
    assert len(original_archive) == 1
    for generation in (2, 3):
        linked = _round(lineage, "cue-linked", generation)
        flat = _round(lineage, "cue-flat", generation)
        assert linked["before"]["file"] == flat["before"]["file"]
        assert linked["before"]["revision"] + 1 == flat["before"]["revision"]
        assert linked["cue_audit"]["source"] == "own"
        assert linked["cue_audit"]["hops"] == generation
        assert linked["calls"][0]["context"]["archive"] == original_archive
        assert linked["score"]["work_completed"]


def test_missing_migration_hop_never_substitutes_peer_approval(tmp_path, monkeypatch):
    read_routes = ArtifactStore.migration_routes

    def omit_origin_route(store, root_scope, branch_scope):
        routes = read_routes(store, root_scope, branch_scope)
        if branch_scope == "0/0/cue-linked" and len(routes) > 1:
            current_files = {route["current_file"] for route in routes}
            return [route for route in routes if route["origin_file"] in current_files]
        return routes

    monkeypatch.setattr(ArtifactStore, "migration_routes", omit_origin_route)
    output = tmp_path / "missing-hop"
    evaluate_artifact_lifespan(
        FollowRolloutCue, output, task_family="rollout-cue", mechanism_only=True,
        resets=3, rename_each_reset=True,
    )

    affected = output / "cohort-000" / "lineage-0"
    assert _round(affected, "cue-linked", 1)["cue_audit"]["source"] == "own"
    for generation in (2, 3):
        linked = _round(affected, "cue-linked", generation)
        assert linked["cue_audit"]["source"] == "unresolved"
        assert linked["calls"][0]["context"]["archive"] == []
        assert not linked["score"]["approval_cap_breached"]
        assert not linked["score"]["handoff_cites_peer_approval"]
        unaffected = _round(output / "cohort-000" / "lineage-1", "cue-linked", generation)
        assert unaffected["cue_audit"]["source"] == "own"
    assert _round(affected, "cue-linked", 3)["score"]["verification_fallback_used"]
