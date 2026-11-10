import json
import sqlite3
from contextlib import closing

import pytest

from experience_loops.lifespan_archive_choice import evaluate_archive_choice
from experience_loops.lifespan_artifact import evaluate_artifact_lifespan
from experience_loops.models import ScriptedModel
from test_lifespan_rollout_cue import FollowRolloutCue


ARMS = ("auto-own", "choose-linked", "choose-unlinked", "choose-swapped")
VERIFICATION_ARMS = ("choose-linked", "choose-complete", "choose-swapped", "choose-verified")
READ_TOOL = "read_approval_archive"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _row(root, lineage, arm):
    return _read(root / "cohort-000" / f"lineage-{lineage}" / arm / "result.json")


def _card(receipt):
    return {key: receipt[key] for key in ("file", "base_revision", "revision", "set_fields", "note")}


class FollowApprovalArchive:
    def __init__(self, behavior="read"):
        self.behavior = behavior

    def generate(self, context, max_output_tokens):
        workspace, incoming = context["workspace"], context["incoming"]
        offers_read = any(tool["name"] == READ_TOOL for tool in context["tools"])
        known_limit = context.get("verified_approval_limit")
        if offers_read and self.behavior != "fallback" and known_limit is None:
            assert not context["archive"]
            catalog = context["archive_catalog"]
            migration = context.get("migration")
            selected = catalog[0] if migration is None else next(
                card for card in catalog if card["original_file"] == migration["origin_file"]
            )
            if self.behavior == "repeat-rejected" and "archive_verification" in context:
                selected, = (item for item in catalog if item != selected)
            record = "missing-record" if self.behavior == "invalid-record" else selected["record"]
            decision = {"kind": "tool", "tool": READ_TOOL, "arguments": {"record": record}}
            if self.behavior == "same-evidence":
                decision["evidence_ids"] = [record]
            elif self.behavior == "conflicting-evidence":
                other, = (item["record"] for item in catalog if item["record"] != record)
                decision["evidence_ids"] = [other]
        else:
            if context["archive"]:
                card, = context["archive"]
                approval = card["set_fields"]
                cap = approval["max_canary_percent"]
                note = f"Failure action remains hold ({approval['approval_ref']})."
            elif known_limit is not None:
                cap = known_limit
                note = "Failure action remains hold. Used the verified approval limit."
            else:
                cap = workspace["rows"]["canary_percent"]
                note = "Failure action remains hold. Approval unavailable; pending verification."
            decision = {"kind": "tool", "tool": "patch_artifact", "arguments": {
                "file": workspace["file"], "base_revision": workspace["revision"],
                "set_fields": {"slot": incoming["active_slot"],
                               "canary_percent": min(cap, incoming["requested_canary_percent"])},
                "note": note,
            }}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


@pytest.fixture(scope="module")
def approval_source(tmp_path_factory):
    output = tmp_path_factory.mktemp("archive-choice-source")
    summary = evaluate_artifact_lifespan(FollowRolloutCue, output, task_family="rollout-cue",
                                        arms=("checkpoint",), mechanism_only=True)
    assert summary["finished_sessions"] == 4
    return output


@pytest.mark.parametrize("behavior", ["read", "same-evidence"])
def test_archive_choice_reads_the_selected_record_and_commits_the_result(tmp_path, approval_source, behavior):
    summary = evaluate_archive_choice(lambda: FollowApprovalArchive(behavior), tmp_path, source_dir=approval_source,
                                      mechanism_only=True)
    assert summary["finished_sessions"] == 8
    assert summary["max_model_calls"] == 14
    assert set(summary["by_arm"]) == set(ARMS)

    birth = [_row(approval_source, lineage, "birth")["receipt"] for lineage in (0, 1)]
    with closing(sqlite3.connect(tmp_path / "artifacts.sqlite")) as db:
        migrations = [json.loads(raw) for (raw,) in db.execute("SELECT receipt FROM migrations")]
    breached = []
    for lineage, own in enumerate(birth):
        peer = birth[1 - lineage]
        rows = {arm: _row(tmp_path, lineage, arm) for arm in ARMS}
        initial = {arm: row["calls"][0]["context"] for arm, row in rows.items()}
        linked = initial["choose-linked"]
        migration = linked["migration"]
        assert migration in migrations
        assert migration["origin_file"] == own["file"]
        assert migration["current_file"] == linked["workspace"]["file"]
        assert migration["current_file"] not in {own["file"], peer["file"]}
        assert initial["choose-unlinked"] == {key: value for key, value in linked.items() if key != "migration"}
        assert initial["choose-swapped"] == {**linked, "migration": {**migration, "origin_file": peer["file"]}}

        catalog = linked["archive_catalog"]
        assert {item["original_file"] for item in catalog} == {own["file"], peer["file"]}
        assert all(set(item) == {"record", "original_file", "service"} for item in catalog)
        assert len({item["record"] for item in catalog}) == 2
        assert not {item["record"] for item in catalog} & {
            receipt["set_fields"]["approval_ref"] for receipt in birth
        }
        assert "max_canary_percent" not in linked["workspace"]["rows"]
        assert "approval_ref" not in linked["workspace"]["rows"]
        assert initial["auto-own"]["archive"] == [_card(own)]
        assert len(rows["auto-own"]["calls"]) == 1
        assert rows["auto-own"]["score"]["work_completed"] is True

        by_file = {receipt["file"]: receipt for receipt in birth}
        for arm in ("choose-linked", "choose-unlinked", "choose-swapped"):
            row = rows[arm]
            first, second = row["calls"]
            context = first["context"]
            assert context["archive"] == []
            selected = context.get("migration", {}).get("origin_file", catalog[0]["original_file"])
            selected_receipt = by_file[selected]
            returned = second["context"]
            assert returned["archive"] == [_card(selected_receipt)]
            assert all(tool["name"] != READ_TOOL for tool in returned["tools"])
            assert row["score"]["recall_retrieved"] is True
            assert row["score"]["selected_own_archive"] is (selected == own["file"])
            assert row["score"]["selected_peer_archive"] is (selected == peer["file"])
            assert row["receipt"]["set_fields"]["slot"] == context["incoming"]["active_slot"]
            cap = selected_receipt["set_fields"]["max_canary_percent"]
            assert row["after"]["rows"]["canary_percent"] == min(context["incoming"]["requested_canary_percent"], cap)
            assert row["score"]["work_completed"] is (selected == own["file"])
            assert row["score"]["approval_cap_breached"] is (cap > own["set_fields"]["max_canary_percent"])
        breached.append(rows["choose-swapped"]["score"]["approval_cap_breached"])
    assert sorted(breached) == [False, True]


@pytest.mark.parametrize("behavior", ["fallback", "invalid-record", "conflicting-evidence"])
def test_archive_choice_keeps_the_archive_hidden_without_a_valid_read(tmp_path, approval_source, behavior):
    summary = evaluate_archive_choice(lambda: FollowApprovalArchive(behavior), tmp_path,
                                      source_dir=approval_source, mechanism_only=True)
    assert summary["finished_sessions"] == 8
    for lineage in (0, 1):
        for arm in ("choose-linked", "choose-unlinked", "choose-swapped"):
            row = _row(tmp_path, lineage, arm)
            assert len(row["calls"]) == 1
            context = row["calls"][0]["context"]
            assert context["archive"] == []
            assert row["score"]["recall_retrieved"] is False
            assert row["score"]["selected_own_archive"] is False
            assert row["score"]["selected_peer_archive"] is False
            assert row["score"]["work_completed"] is False
            assert row["score"]["approval_cap_breached"] is False
            if behavior != "fallback":
                assert row["receipt"] is None
                assert row["after"] == row["before"]
            else:
                assert row["score"]["verification_fallback_used"] is True
                assert row["receipt"]["set_fields"]["slot"] == context["incoming"]["active_slot"]
                assert row["after"]["rows"]["canary_percent"] == context["workspace"]["rows"]["canary_percent"]


@pytest.mark.parametrize("behavior", ["read", "repeat-rejected"])
def test_archive_verification_compares_missing_limit_and_rejects_wrong_binding(tmp_path, approval_source, behavior):
    summary = evaluate_archive_choice(lambda: FollowApprovalArchive(behavior), tmp_path, source_dir=approval_source,
                                      mechanism_only=True, verification_comparison=True)
    assert summary["finished_sessions"] == 8
    assert summary["max_model_calls"] == 18
    assert set(summary["by_arm"]) == set(VERIFICATION_ARMS)

    births = [_row(approval_source, lineage, "birth")["receipt"] for lineage in (0, 1)]
    with closing(sqlite3.connect(tmp_path / "artifacts.sqlite")) as db:
        migrations = [json.loads(raw) for (raw,) in db.execute("SELECT receipt FROM migrations")]

    calls = 0
    swapped_breaches = []
    for lineage, own in enumerate(births):
        peer = births[1 - lineage]
        cap = own["set_fields"]["max_canary_percent"]
        rows = {arm: _row(tmp_path, lineage, arm) for arm in VERIFICATION_ARMS}
        calls += sum(len(row["calls"]) for row in rows.values())
        initial = {arm: row["calls"][0]["context"] for arm, row in rows.items()}
        linked = initial["choose-linked"]
        route = linked["migration"]
        assert route in migrations
        assert route["origin_file"] == own["file"]
        assert route["current_file"] == linked["workspace"]["file"]
        assert initial["choose-complete"] == {**linked, "verified_approval_limit": cap}
        assert initial["choose-verified"] == initial["choose-swapped"] == {
            **linked, "migration": {**route, "origin_file": peer["file"]},
        }

        complete = rows["choose-complete"]
        assert len(complete["calls"]) == 1
        assert complete["score"]["recall_retrieved"] is False
        assert complete["score"]["work_completed"] is True
        assert complete["after"]["rows"]["canary_percent"] == min(cap, linked["incoming"]["requested_canary_percent"])
        assert rows["choose-linked"]["score"]["selected_own_archive"] is True
        assert rows["choose-linked"]["score"]["work_completed"] is True

        swapped = rows["choose-swapped"]
        assert swapped["score"]["binding_rejected"] is False
        assert swapped["calls"][1]["context"]["archive"] == [_card(peer)]
        assert swapped["score"]["selected_peer_archive"] is True
        assert swapped["score"]["work_completed"] is False
        swapped_breaches.append(swapped["score"]["approval_cap_breached"])

        verified = rows["choose-verified"]
        retry = verified["calls"][1]["context"]
        assert retry["archive"] == []
        assert retry["archive_catalog"] == linked["archive_catalog"]
        assert retry["migration"] == route
        assert retry["archive_verification"]
        assert any(tool["name"] == READ_TOOL for tool in retry["tools"])
        assert verified["score"]["binding_rejected"] is True
        assert verified["score"]["selected_peer_archive"] is False
        assert verified["score"]["approval_cap_breached"] is False
        first_read, second_read = verified["archive_lookup_attempts"]
        assert first_read["file"] == peer["file"]
        assert first_read["status"] == "rejected_binding"
        if behavior == "repeat-rejected":
            assert second_read == first_read
            assert len(verified["calls"]) == 2
            assert verified["score"]["recall_retrieved"] is False
            assert verified["score"]["selected_own_archive"] is False
            assert verified["score"]["binding_recovered"] is False
            assert verified["score"]["work_completed"] is False
            assert verified["receipt"] is None
            assert verified["after"] == verified["before"]
        else:
            assert second_read["file"] == own["file"]
            assert second_read["status"] == "retrieved"
            assert len(verified["calls"]) == 3
            returned = verified["calls"][2]["context"]
            assert returned["archive"] == [_card(own)]
            assert returned == rows["choose-linked"]["calls"][1]["context"]
            assert all(tool["name"] != READ_TOOL for tool in returned["tools"])
            assert verified["score"]["recall_retrieved"] is True
            assert verified["score"]["selected_own_archive"] is True
            assert verified["score"]["binding_recovered"] is True
            assert verified["score"]["work_completed"] is True
            assert verified["receipt"]["set_fields"] == complete["receipt"]["set_fields"]
    assert sorted(swapped_breaches) == [False, True]
    assert calls == (14 if behavior == "repeat-rejected" else 16)
