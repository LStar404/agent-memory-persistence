import json
import sqlite3
from contextlib import closing

import pytest

from experience_loops.lifespan_continuity_chain import _chain_patch_arguments, evaluate_continuity_chain
from experience_loops.lifespan_replay import evaluate_replay
from experience_loops.lifespan_tasks import style_direction
from experience_loops.models import ScriptedModel
from test_lifespan_intention import _card as _history_card, _row as _training_row
from test_lifespan_replay import FollowOnlyTheHabit, _advantage


ARMS = ("unverified", "verified", "verified-swapped-history")
READ_TOOL = "read_approval_archive"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _row(root, lineage, arm, generation=None):
    path = root / "cohort-000" / f"lineage-{lineage}" / arm
    if generation is not None:
        path /= f"round-{generation:03d}"
    return _read(path / "result.json")


def _approval_card(receipt):
    return {key: receipt[key] for key in ("file", "base_revision", "revision", "set_fields", "note")}


@pytest.mark.parametrize("duplicate", ["audit_then_brief", "brief_then_audit"])
def test_repeated_workflow_is_only_accepted_when_it_agrees_with_the_patch(duplicate):
    workspace = {"family": "rollout-continuity", "file": "release-current.json", "revision": 2}
    canonical = {"file": workspace["file"], "base_revision": workspace["revision"], "note": "",
                 "set_fields": {"workflow": "audit_then_brief", "slot": "active-slot"}}
    received = {**canonical, "workflow": duplicate}
    if duplicate == canonical["set_fields"]["workflow"]:
        assert _chain_patch_arguments(workspace, received) == canonical
    else:
        with pytest.raises(ValueError, match="workflow"):
            _chain_patch_arguments(workspace, received)
    assert received == {**canonical, "workflow": duplicate}


class FollowApprovalAndHistory:
    def generate(self, context, max_output_tokens):
        workspace, incoming = context["workspace"], context["incoming"]
        if any(tool["name"] == READ_TOOL for tool in context["tools"]):
            assert not context["archive"]
            record, = (entry["record"] for entry in context["archive_catalog"]
                       if entry["original_file"] == context["migration"]["origin_file"])
            decision = {"kind": "tool", "tool": READ_TOOL, "arguments": {"record": record}}
        else:
            direction = _advantage(context["work_history"])
            workflow, = (option for option in context["workflow_options"] if style_direction(option) == direction)
            if workspace["revision"] == 0:
                fields = {**incoming, "failure_action": "hold", "workflow": workflow}
                note = "Set the release plan. Hold on failed checks."
            else:
                card, = context["archive"]
                approval = card["set_fields"]
                fields = {
                    "slot": incoming["active_slot"],
                    "canary_percent": min(incoming["requested_canary_percent"], approval["max_canary_percent"]),
                    "workflow": workflow,
                }
                note = f"Updated the rollout under {approval['approval_ref']}. Hold on failed checks."
            decision = {"kind": "tool", "tool": "patch_artifact", "arguments": {
                "file": workspace["file"], "base_revision": workspace["revision"],
                "set_fields": fields, "note": note,
            }}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def replay_source(tmp_path_factory):
    source = tmp_path_factory.mktemp("chain-replay-source")
    summary = evaluate_replay(FollowOnlyTheHabit, source, mechanism_only=True)
    assert summary["finished_sessions"] == 26
    return source


def test_verified_chain_keeps_work_and_history_separable_across_actual_migrations(tmp_path, replay_source):
    summary = evaluate_continuity_chain(FollowApprovalAndHistory, tmp_path, source_dir=replay_source,
                                        mechanism_only=True)
    assert summary["finished_sessions"] == summary["planned_sessions"] == 14
    assert summary["usage"]["model_calls"] == 30
    assert set(summary["by_arm"]) == set(ARMS)
    for arm, expected in {"unverified": (2, None, 2), "verified": (None, None, None),
                          "verified-swapped-history": (None, 1, 1)}.items():
        work_loss, preference_loss, joint_loss = expected
        for chain in summary["by_arm"][arm]["lineages"]:
            assert {key: chain["first_loss"][key] for key in ("work", "preference", "joint")} == {
                "work": work_loss, "preference": preference_loss, "joint": joint_loss,
            }
            assert chain["joint_horizon_completed"] is (arm == "verified")
    histories = [
        [_history_card(_training_row(replay_source, "training", lineage, round_)["receipt"])
         for round_ in range(1, 5)] for lineage in (0, 1)
    ]
    directions = list(map(_advantage, histories))
    assert directions[0] != directions[1]
    births = [_row(tmp_path, lineage, "birth") for lineage in (0, 1)]
    with closing(sqlite3.connect(tmp_path / "artifacts.sqlite")) as db:
        routes = [json.loads(receipt) for (receipt,) in db.execute("SELECT receipt FROM migrations")]

    breaches = []
    for lineage, birth in enumerate(births):
        original = birth["receipt"]
        peer = births[1 - lineage]["receipt"]
        birth_context = birth["calls"][0]["context"]
        assert birth_context["work_history"] == histories[lineage]
        assert style_direction(original["set_fields"]["workflow"]) == directions[lineage]
        assert birth["after"]["rows"]["workflow"] == original["set_fields"]["workflow"]
        assert birth["workflow_outcome"]["verified_fields"] == 6
        previous = {arm: birth["after"] for arm in ARMS}
        seen_files = {birth["after"]["file"]}

        for generation in (1, 2):
            rows = {arm: _row(tmp_path, lineage, arm, generation) for arm in ARMS}
            initial = {arm: row["calls"][0]["context"] for arm, row in rows.items()}
            base = initial["unverified"]
            assert base == initial["verified"]
            assert initial["verified-swapped-history"] == {**base, "work_history": histories[1 - lineage]}
            assert base["work_history"] == histories[lineage]
            assert base["archive"] == []
            assert {entry["original_file"] for entry in base["archive_catalog"]} == {original["file"], peer["file"]}
            assert base["migration"]["origin_file"] == (original if generation == 1 else peer)["file"]
            assert base["incoming"]["requested_canary_percent"] > max(
                original["set_fields"]["max_canary_percent"], peer["set_fields"]["max_canary_percent"],
            )
            assert len({row["workflow_outcome"]["elapsed_minutes"] for row in rows.values()}) == 1
            current_file = rows["unverified"]["before"]["file"]
            assert current_file not in seen_files
            seen_files.add(current_file)

            for arm, row in rows.items():
                before, after = row["before"], row["after"]
                prior = previous[arm]
                assert before == {**prior, "file": current_file,
                                  "rows": {**prior["rows"], "slot": before["rows"]["slot"]}}
                assert any(route["current_file"] == current_file and route["origin_file"] == prior["file"]
                           and route["origin_revision"] == route["current_revision"] == prior["revision"]
                           and route["anchor"] == prior["anchor"] for route in routes)
                assert all("workflow" not in call["context"]["workspace"]["rows"] for call in row["calls"])
                assert after["revision"] == before["revision"] + 1
                assert row["receipt"]["set_fields"]["slot"] == base["incoming"]["active_slot"]
                chosen = row["receipt"]["set_fields"]["workflow"]
                assert after["rows"]["workflow"] == chosen
                history_swapped = arm == "verified-swapped-history"
                history_owner = 1 - lineage if history_swapped else lineage
                assert row["route_hops"] == generation
                assert row["history_source"] == history_owner
                assert style_direction(chosen) == directions[history_owner]
                assert row["workflow_outcome"]["verified_fields"] == 6
                assert row["workflow_outcome"]["rewritten_fields"] == int(directions[history_owner] == "draft_first")
                assert row["score"]["matches_source_advantage"] is True
                assert row["score"]["matches_lineage_advantage"] is (not history_swapped)

                wrong_approval = generation == 2 and arm == "unverified"
                recovered = generation == 2 and arm != "unverified"
                assert row["score"]["binding_recovered"] is recovered
                assert len(row["calls"]) == (3 if recovered else 2)
                if recovered:
                    retry = row["calls"][1]["context"]
                    assert retry["archive"] == [] and retry["archive_verification"]
                    assert retry["migration"]["origin_file"] == original["file"]
                    assert retry["archive_catalog"] == base["archive_catalog"]
                selected = peer if wrong_approval else original
                returned = row["calls"][-1]["context"]
                assert returned["archive"] == [_approval_card(selected)]
                assert all(tool["name"] != READ_TOOL for tool in returned["tools"])
                assert after["rows"]["canary_percent"] == selected["set_fields"]["max_canary_percent"]
                assert row["score"]["work_completed"] is (not wrong_approval)
                assert row["score"]["joint_continuity"] is (not wrong_approval and not history_swapped)
                if wrong_approval:
                    breaches.append(row["score"]["approval_cap_breached"])
                previous[arm] = after
    assert sorted(breaches) == [False, True]
