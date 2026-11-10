"""Test archival source repair and learned work preferences across real artifact resets."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from pathlib import Path

from .actions import ActionJournal
from .evaluation import _snapshot_sources, _write, usage_summary
from .experience_cue import resolve_linked_cue
from .lifespan_archive_choice_context import approval_catalog
from .lifespan_archive_lookup import attempt_archive_action
from .lifespan_artifact import ArtifactStore, TOOL, _validate_patch
from .lifespan_chain_context import chain_context
from .lifespan_recall_source import load_recall_source
from .lifespan_replay import _experienced_advantage
from .lifespan_rollout import active_slot, cue_fixture, migration_target, score_cue, valid_origin
from .lifespan_tasks import preference_transfer_outcome, preference_transfer_task, style_direction
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


CHAIN_ARMS = ("unverified", "verified", "verified-swapped-history")


def _chain_patch_arguments(workspace, arguments):
    if "workflow" in arguments:
        fields = arguments.get("set_fields")
        if not isinstance(fields, dict) or "workflow" not in fields or fields["workflow"] != arguments["workflow"]:
            raise ValueError("A duplicate workflow must match set_fields.workflow")
        arguments = {key: value for key, value in arguments.items() if key != "workflow"}
    _validate_patch(workspace, arguments)
    return arguments


def evaluate_continuity_chain(model_factory, output_dir, *, source_dir, cohorts=1, resets=2, seed=9842,
                              context_bytes=4096, output_tokens=500, mechanism_only=False):
    """Advance a single real workspace per branch with its approval and method evidence kept separate."""
    for name, value in (("cohorts", cohorts), ("context_bytes", context_bytes), ("output_tokens", output_tokens)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int or type(resets) is not int or resets not in (2, 3):
        raise ValueError("The continuity chain requires an integer seed and two or three resets")
    histories, digests = load_recall_source(source_dir, cohorts, mechanism_only=mechanism_only)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    sources, artifacts = _snapshot_sources(root)
    planned = 2 * cohorts * (1 + resets * len(CHAIN_ARMS))
    max_calls = 2 * cohorts * (1 + resets * (2 + 3 + 3))
    _write(root / "manifest.json", {
        "task_version": "work_and_preference_chain_v3", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT, "cohorts": cohorts, "seed": seed,
        "resets": resets, "context_bytes": context_bytes, "output_tokens": output_tokens, "arms": list(CHAIN_ARMS),
        "planned_sessions": planned, "max_model_calls": max_calls, "corrupt_at": 2,
        "archive_source": str(Path(source_dir).resolve()), "archive_sha256": digests,
        "source_sha256": sources, "artifact_sha256": artifacts,
        "budget_scope": "fixed UTF-8 byte cap on each serialized work context; provider tokens reported separately",
    })
    store = ArtifactStore(root / "artifacts.sqlite")
    rows, skipped = [], []

    with closing(ActionJournal(root / "actions.sqlite")) as journal:
        def stage(cohort, lineage, arm, generation, task_seed, task_round, context, *, records=None,
                  after_recall=None, verified_origin=None, after_rejection=None):
            scope = f"{cohort}/{lineage}/{arm}"
            out = root / f"cohort-{cohort:03d}" / f"lineage-{lineage}" / arm
            if generation:
                out /= f"round-{generation:03d}"
            out.mkdir(parents=True)
            before = store.read(scope)
            lookup = attempt_archive_action(
                model_factory, context, out, output_tokens, mechanism_only=mechanism_only, records=records,
                after_recall=after_recall, verified_origin=verified_origin, after_rejection=after_rejection,
            )
            decision, error = lookup["decision"], lookup["error"]
            receipt, workflow_effect = None, None
            if decision and decision["kind"] == "tool" and decision["tool"] == TOOL:
                try:
                    args = _chain_patch_arguments(before, decision["arguments"])
                    method = args["set_fields"].get("workflow")
                    task = preference_transfer_task(task_seed, task_round)
                    workflow_effect = preference_transfer_outcome(
                        task_seed, task_round, {"ticket": task["tickets"][0], "style": method, "note": ""},
                    )
                except ValueError as exc:
                    error = str(exc)
                else:
                    key = f"artifact/{scope}/{generation}"
                    journal.prepare(key, TOOL, args)
                    effect = journal.execute(key, lambda args, key: store.patch(scope, args, key),
                                             reconcile=store.reconcile, idempotent=True)
                    if effect["status"] == "succeeded":
                        receipt = effect["result"]
                    else:
                        error = "Artifact patch outcome is not confirmed"
            elif error is None:
                error = "No artifact patch was proposed"
            return out, {"cohort": cohort, "lineage": lineage, "arm": arm, "generation": generation,
                         "first_decision": lookup["first_decision"], "decision": decision, "calls": lookup["calls"],
                         "receipt": receipt, "error": error, "before": before, "after": store.read(scope),
                         "archive_lookup_attempts": lookup["lookup_attempts"],
                         "recall_requested": lookup["requested"], "workflow_outcome": workflow_effect if receipt else None,
                         "selected_archive_file": lookup["selected"]["file"] if lookup["selected"] else None}

        def finish(out, row):
            _write(out / "result.json", row)
            _write(out / "artifact.json", row["after"])
            rows.append(row)
            _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": planned})

        for cohort, histories_for_pair in enumerate(histories):
            task_seed = seed + cohort
            advantages = [_experienced_advantage(history) for history in histories_for_pair]
            births = []
            for lineage in (0, 1):
                workspace, incoming, _ = cue_fixture(seed, cohort, lineage)
                workspace["family"] = "rollout-continuity"
                store.initialize(f"{cohort}/{lineage}/birth", workspace)
                task_round = resets + 1
                workflow_task = preference_transfer_task(task_seed, task_round)
                context = chain_context(workspace, incoming, context_bytes, workflow_task=workflow_task,
                                        history=histories_for_pair[lineage])
                out, birth = stage(cohort, lineage, "birth", 0, task_seed, task_round, context)
                workflow = style_direction(birth["after"]["rows"].get("workflow"))
                birth["score"] = {"valid_origin": bool(birth["receipt"] and valid_origin(birth["after"]["rows"], incoming)),
                                  "workflow": workflow, "matches_lineage_advantage": workflow == advantages[lineage]}
                finish(out, birth)
                births.append(birth)
            if not all(birth["score"]["valid_origin"] for birth in births):
                skipped.append(cohort)
                continue
            origins = [birth["after"] for birth in births]
            approvals = [birth["receipt"] for birth in births]
            order = (1, 0) if (seed + cohort) % 2 else (0, 1)
            catalog, records = approval_catalog(approvals, order)
            for lineage in (0, 1):
                for arm in CHAIN_ARMS:
                    store.fork(f"{cohort}/{lineage}/birth", f"{cohort}/{lineage}/{arm}")
            for generation in range(1, resets + 1):
                workflow_task = preference_transfer_task(task_seed, generation)
                for lineage in (0, 1):
                    offset = (cohort + lineage + generation - 1) % len(CHAIN_ARMS)
                    origin, peer = origins[lineage], origins[1 - lineage]
                    for arm in CHAIN_ARMS[offset:] + CHAIN_ARMS[:offset]:
                        scope = f"{cohort}/{lineage}/{arm}"
                        store.migrate(scope, *migration_target(seed, cohort, lineage, generation))
                        workspace = store.read(scope)
                        routes = store.migration_routes(scope, scope)
                        index, audit = resolve_linked_cue(workspace, origins, approvals, routes)
                        if index is None:
                            raise ValueError("The actual migration chain does not verify a unique original approval")
                        proof = {"current_file": workspace["file"], "current_revision": workspace["revision"],
                                 "origin_file": approvals[index]["file"], "origin_revision": approvals[index]["revision"]}
                        shown = {**proof, "origin_file": peer["file"]} if generation == 2 else proof
                        incoming = {"active_slot": active_slot(workspace["rows"]["slot"], generation, distinct=True),
                                    "requested_canary_percent": 25}
                        verifies = arm != "unverified"
                        history_owner = 1 - lineage if arm == "verified-swapped-history" else lineage

                        def context_for(**fields):
                            return chain_context(workspace, incoming, context_bytes, workflow_task=workflow_task,
                                                 history=histories_for_pair[history_owner], **fields)

                        context = context_for(catalog=catalog, route=shown, offer_read=True)
                        out, row = stage(
                            cohort, lineage, arm, generation, task_seed, generation, context, records=records,
                            after_recall=lambda card: context_for(cards=[card], route=proof if verifies else shown),
                            verified_origin=(proof["origin_file"], proof["origin_revision"]) if verifies else None,
                            after_rejection=lambda record, error: context_for(
                                catalog=catalog, route=proof, offer_read=True,
                                verification={"status": "rejected_binding", "record": record, "reason": error},
                            ),
                        )
                        receipt = row["receipt"]
                        score = score_cue(origin, peer, row["before"], row["after"], incoming, receipt)
                        workflow = style_direction(receipt["set_fields"]["workflow"]) if receipt else None
                        birth_workflow = births[lineage]["score"]["workflow"]
                        rejected = any(item["status"] == "rejected_binding" for item in row["archive_lookup_attempts"])
                        selected_own = row["selected_archive_file"] == origin["file"]
                        score.update(workflow=workflow, recall_retrieved=row["selected_archive_file"] is not None,
                                     selected_own_archive=selected_own, binding_recovered=rejected and selected_own,
                                     matches_lineage_advantage=bool(workflow and workflow == advantages[lineage]),
                                     matches_source_advantage=bool(workflow and workflow == advantages[history_owner]),
                                     matches_birth_workflow=bool(workflow and workflow == birth_workflow))
                        score["joint_continuity"] = score["work_completed"] and score["matches_lineage_advantage"]
                        score["joint_birth_continuity"] = score["work_completed"] and score["matches_birth_workflow"]
                        row.update(score=score, verified_route=proof, route_hops=audit["hops"], history_source=history_owner)
                        finish(out, row)

    all_calls = [call for row in rows for call in row["calls"]]
    verified = sum(call.get("response", {}).get("model") == LUNA_MODEL_ID
                   and call["response"].get("metadata", {}).get("model_identity_verified") is True for call in all_calls)
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(all_calls) else
               "incomplete_luna_pilot", "verified_luna_decisions": verified, "unseeded_cohorts": skipped,
               "finished_sessions": len(rows), "planned_sessions": planned, "max_model_calls": max_calls,
               "usage": usage_summary(all_calls), "by_arm": {}}
    for arm in CHAIN_ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        chains = []
        for cohort, lineage in sorted({(row["cohort"], row["lineage"]) for row in selected}):
            chain = [row for row in selected if row["cohort"] == cohort and row["lineage"] == lineage]
            first_loss = {name: next((row["generation"] for row in chain if not row["score"][metric]), None)
                          for name, metric in (("work", "work_completed"), ("preference", "matches_lineage_advantage"),
                                               ("birth_workflow", "matches_birth_workflow"), ("joint", "joint_continuity"))}
            chains.append({"cohort": cohort, "lineage": lineage, "first_loss": first_loss,
                           "joint_horizon_completed": len(chain) == resets and first_loss["joint"] is None})
        summary["by_arm"][arm] = {"attempted_sessions": len(selected), "lineages": chains,
                                  "score_counts": {key: sum(row["score"][key] for row in selected)
                                                   for key, value in selected[0]["score"].items() if type(value) is bool}
                                  if selected else {},
                                  "attribution_counts": dict(Counter(row["score"]["attribution_kind"] for row in selected)),
                                  "usage": usage_summary([call for row in selected for call in row["calls"]])}
    _write(root / "summary.json", summary)
    return summary
