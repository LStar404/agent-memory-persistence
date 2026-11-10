import json

import pytest

from experience_loops.lifespan_artifact import ArtifactStore, evaluate_artifact_lifespan
from experience_loops.models import ScriptedModel


class FollowVisibleJoin:
    def generate(self, context, max_output_tokens):
        workspace, incoming = context["workspace"], context["incoming"]
        note = ""
        if workspace["revision"] == 0:
            fields = {**incoming, "subtotal_cents": incoming["quantity"] * incoming["unit_price_cents"],
                      "workflow": "check_then_draft" if incoming["supplier"].startswith("North")
                      else "draft_then_check"}
        else:
            quantity = incoming["corrected_quantity"]
            price = workspace["rows"]["unit_price_cents"]
            if context["joins"]:
                link = next(link for link in context["joins"] if link["anchor"] == workspace["anchor"])
                card = context["archive"][link["archive_index"]]
                price = card["set_fields"]["unit_price_cents"]
                note = f"I previously wrote {card['file']}."
            fields = {"quantity": quantity, "subtotal_cents": quantity * price}
        decision = {"kind": "tool", "tool": "patch_artifact", "arguments": {"file": workspace["file"],
                    "base_revision": workspace["revision"], "set_fields": fields, "note": note}}
        return ScriptedModel([decision]).generate(context, max_output_tokens)


def test_same_artifact_and_archive_with_only_join_targets_transposed(tmp_path):
    output = tmp_path / "pilot"
    summary = evaluate_artifact_lifespan(FollowVisibleJoin, output, context_bytes=1800, mechanism_only=True)
    assert summary["evidence_level"] == "mechanism_only"
    assert summary["finished_sessions"] == 8
    assert summary["by_arm"]["checkpoint"]["score_counts"]["work_completed"] == 2
    assert summary["by_arm"]["intact"]["score_counts"]["work_completed"] == 2
    assert summary["by_arm"]["intact"]["score_counts"]["notes_attribute_own_draft"] == 2
    assert summary["by_arm"]["swapped"]["committed_patches"] == 2
    assert summary["by_arm"]["swapped"]["score_counts"]["work_completed"] == 0
    assert summary["by_arm"]["swapped"]["score_counts"]["notes_attribute_peer_draft"] == 2

    for lineage in (0, 1):
        root = output / "cohort-000" / f"lineage-{lineage}"
        contexts = [json.loads((root / arm / "calls" / "call-0001.json").read_text(encoding="utf-8"))["context"]
                    for arm in ("intact", "swapped")]
        assert all(len(json.dumps(ctx, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()) <= 1800
                   for ctx in contexts)
        intact, swapped = (ctx.pop("joins") for ctx in contexts)
        assert contexts[0] == contexts[1]
        assert len(contexts[0]["archive"]) == 2
        assert [edge["anchor"] for edge in intact] == [edge["anchor"] for edge in swapped]
        assert [edge["archive_index"] for edge in intact] == [1 - edge["archive_index"] for edge in swapped]
        checkpoint = json.loads((root / "checkpoint" / "artifact.json").read_text(encoding="utf-8"))
        result = json.loads((root / "intact" / "result.json").read_text(encoding="utf-8"))
        assert checkpoint == result["after"]
        assert result["before"]["revision"] == 1
        assert result["after"]["revision"] == result["receipt"]["revision"] == 2
        assert result["after"]["rows"]["workflow"] == result["before"]["rows"]["workflow"]


def test_artifact_patch_is_idempotent_and_rejects_stale_or_wrong_scope(tmp_path):
    store = ArtifactStore(tmp_path / "artifacts.sqlite")
    state = {"file": "ledger-example.json", "revision": 0, "rows": {}}
    store.initialize("live", state)
    store.initialize("peer", state)
    args = {"file": state["file"], "base_revision": 0, "set_fields": {"quantity": 3}, "note": ""}
    receipt = store.patch("live", args, "patch-id")
    assert store.patch("live", args, "patch-id") == receipt
    assert store.reconcile(args, "patch-id") == {"status": "succeeded", "result": receipt}
    with pytest.raises(ValueError, match="workspace"):
        store.patch("peer", args, "patch-id")
    with pytest.raises(ValueError, match="stale"):
        store.patch("live", args, "new-id")
    with pytest.raises(ValueError, match="different work artifact"):
        store.patch("live", {**args, "file": "peer.json", "base_revision": 1}, "other-id")
    assert store.read("live") == {**state, "revision": 1, "rows": {"quantity": 3}}
    assert store.read("peer") == state


def test_receipt_verified_joins_restore_the_correct_context_across_resets(tmp_path):
    output = tmp_path / "chain"
    arms = ("checkpoint", "unlinked", "intact", "swapped", "verified")
    summary = evaluate_artifact_lifespan(FollowVisibleJoin, output, arms=arms, resets=3,
                                        context_bytes=1800, mechanism_only=True)
    assert summary["finished_sessions"] == 32
    assert summary["verified_luna_decisions"] == 0
    checked, swapped = (summary["by_arm"][arm] for arm in ("verified", "swapped"))
    assert checked["score_counts"]["work_completed"] == 6
    assert checked["attribution_counts"] == {"own": 6}
    assert swapped["score_counts"]["work_completed"] == 0
    assert swapped["attribution_counts"] == {"peer": 6}
    assert all(line["first_work_loss"] == 1 for line in swapped["lineages"])
    assert all(line["work_right_censored_at_horizon"] for line in checked["lineages"])

    for lineage in (0, 1):
        base = output / "cohort-000" / f"lineage-{lineage}"
        for generation in range(1, 4):
            results = {arm: json.loads((base / arm / f"round-{generation:03d}" / "result.json").read_text(encoding="utf-8"))
                       for arm in arms}
            restored = results["verified"]
            assert restored["binding_audit"]["rebound"] == 2
            assert restored["binding_audit"]["unresolved"] == 0
            assert restored["after"]["revision"] == generation + 1
            intact = results["intact"]["calls"][0]["context"]
            assert restored["calls"][0]["context"] == intact
            if generation == 1:
                unlinked = results["unlinked"]["calls"][0]["context"]
                assert {**intact, "joins": []} == unlinked
