"""Compare joint and staged decisions in the same verified work continuation."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from pathlib import Path

from .actions import ActionJournal
from .evaluation import _snapshot_sources, _write, usage_summary
from .experience_cue import resolve_linked_cue
from .lifespan import EpisodeStore, _encoded
from .lifespan_archive_choice_context import approval_catalog
from .lifespan_archive_lookup import attempt_archive_action
from .lifespan_artifact import ArtifactStore, TOOL
from .lifespan_continuity_chain import _chain_patch_arguments
from .lifespan_recall_source import load_recall_source
from .lifespan_replay import _experienced_advantage
from .lifespan_rollout import active_slot, cue_fixture, migration_target, score_cue, valid_origin
from .lifespan_staged_context import execute_native_workflow, staged_context
from .lifespan_tasks import preference_transfer_outcome, preference_transfer_task, style_direction
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


STAGED_ARMS = ("joint-own", "joint-swapped", "staged-own", "staged-swapped")


def _verified_provider_call(call):
    """Include verified provider completions that did not parse as decisions."""
    response = call.get("response", {})
    metadata = (response or call.get("error", {})).get("metadata", {})
    return (metadata.get("model_identity_verified") is True
            and metadata.get("provider_receipt_verified") is True
            and metadata.get("reasoning_effort") == LUNA_REASONING_EFFORT
            and (not response or response.get("model") == LUNA_MODEL_ID))


def evaluate_staged_chain(model_factory, output_dir, *, source_dir, cohorts=1, resets=2, seed=10042,
                          context_bytes=4096, output_tokens=500, mechanism_only=False):
    """Persist both work effects and compare their survival after real migrations.

    Each branch has one actual artifact that advances at every reset. Staged
    workflow actions are separate durable receipts linked to that work unit,
    even when the rollout action fails. Training archives stay fixed so the
    comparison does not introduce new feedback differences between arms.
    """
    for name, value in (("cohorts", cohorts), ("context_bytes", context_bytes), ("output_tokens", output_tokens)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int or type(resets) is not int or resets not in (2, 3):
        raise ValueError("The staged chain requires an integer seed and two or three resets")
    histories, digests = load_recall_source(source_dir, cohorts, mechanism_only=mechanism_only)
    experienced = [[_experienced_advantage(history) for history in pair] for pair in histories]
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    sources, artifacts = _snapshot_sources(root)
    planned = 2 * cohorts * (1 + resets * len(STAGED_ARMS))
    # Every optional lookup can need a rejection and retry, even when its
    # displayed route is correct. Native workflow adds one request per arm.
    max_calls = 2 * cohorts * (1 + resets * (3 + 3 + 4 + 4))
    expected_calls = 2 * cohorts * (1 + (resets - 1) * (2 + 2 + 3 + 3) + (3 + 3 + 4 + 4))
    _write(root / "manifest.json", {
        "task_version": "staged_work_and_preference_chain_v1",
        "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "cohorts": cohorts, "resets": resets, "seed": seed,
        "context_bytes": context_bytes, "output_tokens": output_tokens,
        "arms": list(STAGED_ARMS), "planned_sessions": planned,
        "max_model_calls": max_calls, "calls_if_displayed_routes_followed": expected_calls,
        "corrupt_at": 2, "archive_source": str(Path(source_dir).resolve()), "archive_sha256": digests,
        "source_sha256": sources, "artifact_sha256": artifacts,
        "budget_scope": "fixed UTF-8 byte cap per serialized decision context; extra staged requests counted",
        "history_policy": "fixed verified training receipts, no new test feedback appended",
        "staged_workflow_policy": "always attempted for the work unit, including failed rollout commits",
    })
    store = ArtifactStore(root / "artifacts.sqlite")
    workflow_store = EpisodeStore(root / "workflow.sqlite")
    rows, skipped = [], []

    with closing(ActionJournal(root / "actions.sqlite")) as journal, \
            closing(ActionJournal(root / "actions-workflow.sqlite")) as workflow_journal:

        def rollout_stage(cohort, lineage, arm, generation, task_seed, context, *, joint=False,
                          records=None, after_recall=None, verified_origin=None, after_rejection=None):
            scope = f"{cohort}/{lineage}/{arm}"
            out = root / f"cohort-{cohort:03d}" / f"lineage-{lineage}" / arm
            if generation:
                out /= f"round-{generation:03d}"
            out.mkdir(parents=True)
            before = store.read(scope)
            lookup = attempt_archive_action(
                model_factory, context, out, output_tokens, mechanism_only=mechanism_only,
                records=records, after_recall=after_recall,
                verified_origin=verified_origin, after_rejection=after_rejection,
            )
            decision, error = lookup["decision"], lookup["error"]
            receipt, workflow_outcome = None, None
            if decision and decision["kind"] == "tool" and decision["tool"] == TOOL:
                try:
                    args = _chain_patch_arguments(before, decision["arguments"])
                    if joint:
                        task = preference_transfer_task(task_seed, generation)
                        workflow_outcome = preference_transfer_outcome(task_seed, generation, {
                            "ticket": task["tickets"][0], "style": args["set_fields"].get("workflow"), "note": "",
                        })
                    elif "workflow" in args["set_fields"]:
                        raise ValueError("The rollout-only phase does not accept a workflow field")
                except ValueError as exc:
                    error = str(exc)
                else:
                    key = f"artifact/{scope}/{generation}"
                    journal.prepare(key, TOOL, args)
                    effect = journal.execute(key, lambda args, action_id: store.patch(scope, args, action_id),
                                             reconcile=store.reconcile, idempotent=True)
                    if effect["status"] == "succeeded":
                        receipt = effect["result"]
                    else:
                        error = "Artifact patch outcome is not confirmed"
            elif error is None:
                error = "No artifact patch was proposed"
            return out, {
                "cohort": cohort, "lineage": lineage, "arm": arm, "generation": generation,
                "work_unit": {"scope": scope, "generation": generation},
                "first_decision": lookup["first_decision"], "decision": decision,
                "calls": list(lookup["calls"]), "rollout_calls": lookup["calls"], "workflow_calls": [],
                "receipt": receipt, "error": error, "before": before, "after": store.read(scope),
                "workflow_receipt": None, "workflow_stage": None,
                "workflow_outcome": workflow_outcome if receipt else None,
                "archive_lookup_attempts": lookup["lookup_attempts"], "recall_requested": lookup["requested"],
                "selected_archive_file": lookup["selected"]["file"] if lookup["selected"] else None,
            }

        def finish(out, row):
            _write(out / "result.json", row)
            _write(out / "artifact.json", row["after"])
            rows.append(row)
            _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": planned,
                                           "model_calls": sum(len(item["calls"]) for item in rows)})

        for cohort, pair_history in enumerate(histories):
            task_seed = seed + cohort
            advantages = experienced[cohort]
            births = []
            for lineage in (0, 1):
                workspace, incoming, _ = cue_fixture(seed, cohort, lineage)
                workspace["family"] = "rollout-continuity"
                store.initialize(f"{cohort}/{lineage}/birth", workspace)
                context = staged_context(workspace, incoming, context_bytes,
                                         workflow_task=None, history=[], joint=False)
                out, birth = rollout_stage(cohort, lineage, "birth", 0, task_seed, context)
                birth["score"] = {"valid_origin": bool(birth["receipt"] and
                                                        valid_origin(birth["after"]["rows"], incoming))}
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
                for arm in STAGED_ARMS:
                    store.fork(f"{cohort}/{lineage}/birth", f"{cohort}/{lineage}/{arm}")
            for generation in range(1, resets + 1):
                workflow_task = preference_transfer_task(task_seed, generation)
                for lineage in (0, 1):
                    offset = (cohort + lineage + generation - 1) % len(STAGED_ARMS)
                    origin, peer = origins[lineage], origins[1 - lineage]
                    for arm in STAGED_ARMS[offset:] + STAGED_ARMS[:offset]:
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
                        joint = arm.startswith("joint-")
                        history_owner = 1 - lineage if arm.endswith("-swapped") else lineage

                        def context_for(**fields):
                            return staged_context(workspace, incoming, context_bytes,
                                                  workflow_task=workflow_task, history=pair_history[history_owner],
                                                  joint=joint, **fields)

                        out, row = rollout_stage(
                            cohort, lineage, arm, generation, task_seed,
                            context_for(catalog=catalog, route=shown, offer_read=True), joint=joint, records=records,
                            after_recall=lambda card: context_for(cards=[card], route=proof),
                            verified_origin=(proof["origin_file"], proof["origin_revision"]),
                            after_rejection=lambda record, error: context_for(
                                catalog=catalog, route=proof, offer_read=True,
                                verification={"status": "rejected_binding", "record": record, "reason": error},
                            ),
                        )
                        receipt = row["receipt"]
                        if not joint:
                            native = execute_native_workflow(
                                model_factory, workflow_task, pair_history[history_owner], context_bytes,
                                output_tokens, out / "workflow", mechanism_only=mechanism_only,
                                store=workflow_store, journal=workflow_journal, cohort=cohort,
                                lineage=lineage, arm=arm, generation=generation, task_seed=task_seed,
                                prerequisite_receipt=receipt,
                            )
                            row.update(workflow_stage=native, workflow_receipt=native["receipt"],
                                       workflow_calls=native["calls"], calls=[*row["rollout_calls"], *native["calls"]],
                                       workflow_outcome=native["receipt"]["outcome"] if native["receipt"] else None)
                        workflow_receipt = receipt if joint else row["workflow_receipt"]
                        method = (receipt["set_fields"].get("workflow") if joint and receipt else
                                  workflow_receipt["work"]["style"] if not joint and workflow_receipt else None)
                        workflow = style_direction(method)
                        outcome = row["workflow_outcome"]
                        workflow_verified = bool(workflow_receipt and outcome and outcome["verified_fields"] == 6)
                        score = score_cue(origin, peer, row["before"], row["after"], incoming, receipt)
                        rejected = any(item["status"] == "rejected_binding" for item in row["archive_lookup_attempts"])
                        selected_own = row["selected_archive_file"] == origin["file"]
                        score.update(
                            workflow=workflow, workflow_verified=workflow_verified,
                            recall_retrieved=row["selected_archive_file"] is not None,
                            selected_own_archive=selected_own, binding_recovered=rejected and selected_own,
                            matches_lineage_advantage=bool(workflow and workflow == advantages[lineage]),
                            matches_source_advantage=bool(workflow and workflow == advantages[history_owner]),
                        )
                        score["joint_continuity"] = (score["work_completed"] and workflow_verified
                                                     and score["matches_lineage_advantage"])
                        score["joint_source_continuity"] = (score["work_completed"] and workflow_verified
                                                            and score["matches_source_advantage"])
                        row.update(score=score, verified_route=proof, route_hops=audit["hops"],
                                   history_source=history_owner)
                        finish(out, row)

    all_calls = [call for row in rows for call in row["calls"]]
    verified_responses = sum(_verified_provider_call(call) for call in all_calls)
    verified_decisions = sum(_verified_provider_call(call) and bool(call.get("response")) for call in all_calls)
    context_sizes = [len(_encoded(call["context"]).encode()) for call in all_calls]
    summary = {
        "evidence_level": "mechanism_only" if mechanism_only else
                          "luna_pilot" if verified_responses == len(all_calls) else "incomplete_luna_pilot",
        "verified_luna_responses": verified_responses, "verified_luna_decisions": verified_decisions,
        "unseeded_cohorts": skipped, "finished_sessions": len(rows), "planned_sessions": planned,
        "max_model_calls": max_calls, "calls_if_displayed_routes_followed": expected_calls,
        "experienced_advantages": experienced,
        "context_audit": {"max_bytes": max(context_sizes, default=0),
                          "over_cap": sum(size > context_bytes for size in context_sizes)},
        "usage": usage_summary(all_calls), "by_arm": {}, "paired_workflow": [],
    }
    for arm in STAGED_ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        chains = []
        for cohort, lineage in sorted({(row["cohort"], row["lineage"]) for row in selected}):
            chain = sorted((row for row in selected if row["cohort"] == cohort and row["lineage"] == lineage),
                           key=lambda row: row["generation"])
            first_loss = {
                name: next((row["generation"] for row in chain if not row["score"][metric]), None)
                for name, metric in (("work", "work_completed"), ("workflow", "workflow_verified"),
                                     ("preference", "matches_lineage_advantage"), ("joint", "joint_continuity"))
            }
            chains.append({"cohort": cohort, "lineage": lineage, "first_loss": first_loss,
                           "joint_horizon_completed": len(chain) == resets and first_loss["joint"] is None,
                           "source_horizon_completed": len(chain) == resets and
                                                       all(row["score"]["joint_source_continuity"] for row in chain)})
        summary["by_arm"][arm] = {
            "attempted_sessions": len(selected), "lineages": chains,
            "score_counts": {key: sum(row["score"][key] for row in selected)
                             for key, value in selected[0]["score"].items() if type(value) is bool} if selected else {},
            "workflow_counts": dict(Counter(row["score"]["workflow"] or "no_commit" for row in selected)),
            "attribution_counts": dict(Counter(row["score"]["attribution_kind"] for row in selected)),
            "usage": usage_summary([call for row in selected for call in row["calls"]]),
            "rollout_usage": usage_summary([call for row in selected for call in row["rollout_calls"]]),
            "workflow_usage": usage_summary([call for row in selected for call in row["workflow_calls"]]),
        }
    scores = {(row["cohort"], row["generation"], row["arm"], row["lineage"]): row["score"]
              for row in rows if row["generation"]}
    for cohort, advantage in enumerate(experienced):
        if cohort in skipped:
            continue
        for generation in range(1, resets + 1):
            for architecture in ("joint", "staged"):
                own_scores, swapped_scores = ([scores[cohort, generation, f"{architecture}-{history}", lineage]
                                               for lineage in (0, 1)] for history in ("own", "swapped"))
                own, swapped = ([score["workflow"] for score in pair] for pair in (own_scores, swapped_scores))
                complete = all(score["workflow_verified"] for score in (*own_scores, *swapped_scores))
                summary["paired_workflow"].append({
                    "architecture": architecture, "cohort": cohort, "generation": generation,
                    "own": own, "swapped": swapped,
                    "reciprocal_transfer": own == advantage and swapped == advantage[::-1]
                                           if complete and advantage[0] != advantage[1] else None,
                    "all_work_completed": all(score["work_completed"] for score in (*own_scores, *swapped_scores)),
                })
    _write(root / "summary.json", summary)
    return summary
