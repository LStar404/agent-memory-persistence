"""Let the model choose a relevant archived approval before patching a runbook."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from pathlib import Path

from .actions import ActionJournal
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan_archive_choice_context import (
    ARCHIVE_CHOICE_ARMS, approval_catalog, archive_choice_context,
)
from .lifespan_archive_lookup import attempt_archive_action
from .lifespan_archive_source import load_archive_births
from .lifespan_artifact import ArtifactStore, TOOL, _card, _validate_patch
from .lifespan_rollout import active_slot, canary_request, migration_target, score_cue
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


VERIFICATION_ARMS = ("choose-linked", "choose-complete", "choose-swapped", "choose-verified")


def evaluate_archive_choice(model_factory, output_dir, *, source_dir, cohorts=1, seed=9742, context_bytes=4096,
                            output_tokens=500, mechanism_only=False, verification_comparison=False):
    """Fork each verified original runbook into a matched one-reset comparison."""
    for name, value in (("cohorts", cohorts), ("context_bytes", context_bytes), ("output_tokens", output_tokens)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    pairs, archive_digests = load_archive_births(source_dir, cohorts, mechanism_only=mechanism_only)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    sources, artifacts = _snapshot_sources(root)
    arms = VERIFICATION_ARMS if verification_comparison else ARCHIVE_CHOICE_ARMS
    lookup_limits = {arm: {"auto-own": 0, "choose-verified": 2}.get(arm, 1) for arm in arms}
    planned = 2 * cohorts * len(arms)
    max_calls = planned + 2 * cohorts * sum(lookup_limits.values())
    _write(root / "manifest.json", {
        "task_version": "approval_archive_verification_v1" if verification_comparison else "approval_archive_choice_v2",
        "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "cohorts": cohorts, "resets": 1, "seed": seed, "context_bytes": context_bytes,
        "output_tokens": output_tokens, "arms": list(arms), "planned_sessions": planned,
        "max_model_calls": max_calls, "archive_source": str(Path(source_dir).resolve()), "archive_sha256": archive_digests,
        "source_sha256": sources, "artifact_sha256": artifacts,
        "budget_scope": "fixed UTF-8 byte cap on each serialized work context; provider tokens reported separately",
    })
    store = ArtifactStore(root / "artifacts.sqlite")
    rows = []
    with closing(ActionJournal(root / "actions.sqlite")) as journal:
        for cohort, pair in enumerate(pairs):
            births = [item["after"] for item in pair]
            approvals = [item["receipt"] for item in pair]
            order = (1, 0) if (cohort + seed) % 2 else (0, 1)
            catalog, records = approval_catalog(approvals, order)
            for lineage in (0, 1):
                origin, peer = births[lineage], births[1 - lineage]
                source_scope = f"{cohort}/{lineage}/migration"
                store.initialize(source_scope, origin)
                store.migrate(source_scope, *migration_target(seed, cohort, lineage))
                workspace = store.read(source_scope)
                route, = store.migration_routes(source_scope, source_scope)
                incoming = {"active_slot": active_slot(workspace["rows"]["slot"], 1, distinct=True),
                            "requested_canary_percent": canary_request(1)}
                offset = (cohort + lineage) % len(arms)
                for arm in arms[offset:] + arms[:offset]:
                    scope = f"{cohort}/{lineage}/{arm}"
                    store.fork(source_scope, scope)
                    out = root / f"cohort-{cohort:03d}" / f"lineage-{lineage}" / arm
                    out.mkdir(parents=True)
                    auto = arm == "auto-own"
                    verifies = arm == "choose-verified"
                    approval_limit = workspace["rows"]["max_canary_percent"] if arm == "choose-complete" else None
                    shown = route
                    if arm == "choose-unlinked":
                        shown = None
                    elif arm in ("choose-swapped", "choose-verified"):
                        shown = {**route, "origin_file": peer["file"]}
                    context = archive_choice_context(
                        workspace, incoming, context_bytes, cards=[_card(approvals[lineage])] if auto else (),
                        catalog=() if auto else catalog, route=shown, offer_read=not auto, approval_limit=approval_limit,
                    )
                    lookup = attempt_archive_action(
                        model_factory, context, out, output_tokens, mechanism_only=mechanism_only,
                        records=None if auto else records,
                        after_recall=lambda card: archive_choice_context(
                            workspace, incoming, context_bytes, cards=[card],
                            route=route if verifies else shown, approval_limit=approval_limit,
                        ),
                        verified_origin=(route["origin_file"], route["origin_revision"]) if verifies else None,
                        after_rejection=lambda record, error: archive_choice_context(
                            workspace, incoming, context_bytes, catalog=catalog, route=route, offer_read=True,
                            verification={"status": "rejected_binding", "record": record, "reason": error},
                        ),
                    )
                    decision, error = lookup["decision"], lookup["error"]

                    receipt = None
                    if decision and decision["kind"] == "tool" and decision["tool"] == TOOL:
                        arguments = decision["arguments"]
                        try:
                            _validate_patch(workspace, arguments)
                        except ValueError as exc:
                            error = str(exc)
                        else:
                            key = f"artifact/{scope}/1"
                            journal.prepare(key, TOOL, arguments)
                            effect = journal.execute(key, lambda args, action_id: store.patch(scope, args, action_id),
                                                     reconcile=store.reconcile, idempotent=True)
                            if effect["status"] == "succeeded":
                                receipt = effect["result"]
                            else:
                                error = "Artifact patch outcome is not confirmed"
                    elif error is None:
                        error = "No artifact patch was proposed"

                    after = store.read(scope)
                    score = score_cue(origin, peer, workspace, after, incoming, receipt)
                    selected = lookup["selected"]
                    chosen_file = selected["file"] if selected else None
                    score.update(recall_requested=lookup["requested"], recall_retrieved=selected is not None,
                                 selected_own_archive=chosen_file == origin["file"],
                                 selected_peer_archive=chosen_file == peer["file"],
                                 selected_shown_origin=bool(shown and chosen_file == shown["origin_file"]),
                                 grounded_completed=score["work_completed"] and score["handoff_cites_own_approval"])
                    if verification_comparison:
                        rejected = any(item["status"] == "rejected_binding" for item in lookup["lookup_attempts"])
                        score.update(binding_rejected=rejected, binding_recovered=rejected and score["selected_own_archive"])
                    row = {"cohort": cohort, "lineage": lineage, "arm": arm, "generation": 1,
                           "first_decision": lookup["first_decision"], "decision": decision, "calls": lookup["calls"],
                           "receipt": receipt,
                           "error": error, "before": workspace, "after": after, "actual_migration": route,
                           "selected_archive_file": chosen_file, "score": score}
                    if verification_comparison:
                        row["archive_lookup_attempts"] = lookup["lookup_attempts"]
                    _write(out / "result.json", row)
                    _write(out / "artifact.json", after)
                    rows.append(row)
                    _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": planned})

    calls = [call for row in rows for call in row["calls"]]
    verified = sum(call.get("response", {}).get("model") == LUNA_MODEL_ID
                   and call["response"].get("metadata", {}).get("model_identity_verified") is True for call in calls)
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(calls) else
               "incomplete_luna_pilot", "verified_luna_decisions": verified, "planned_sessions": planned,
               "finished_sessions": len(rows), "max_model_calls": max_calls, "usage": usage_summary(calls), "by_arm": {}}
    for arm in arms:
        selected = [row for row in rows if row["arm"] == arm]
        summary["by_arm"][arm] = {
            "attempted_sessions": len(selected), "committed_patches": sum(row["receipt"] is not None for row in selected),
            "attribution_counts": dict(Counter(row["score"]["attribution_kind"] for row in selected)),
            "score_counts": {key: sum(row["score"][key] for row in selected)
                             for key, value in selected[0]["score"].items() if type(value) is bool},
            "usage": usage_summary([call for row in selected for call in row["calls"]]),
        }
    _write(root / "summary.json", summary)
    return summary
