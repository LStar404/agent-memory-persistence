"""Isolate rollout context and joint submission in preference transfer."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from pathlib import Path

from .actions import ActionJournal
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt
from .lifespan_archive_source import load_archive_births
from .lifespan_artifact import ArtifactStore, TOOL
from .lifespan_continuity_chain import _chain_patch_arguments
from .lifespan_coupling_context import COUPLING_ARMS, coupling_context
from .lifespan_recall_source import load_recall_source
from .lifespan_replay import _experienced_advantage
from .lifespan_rollout import CONTINUITY_FAMILY, active_slot, migration_target, score_cue
from .lifespan_tasks import preference_transfer_outcome, preference_transfer_task, style_direction
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


def _matched_choices(rows, advantages, resets):
    choices = {(row["cohort"], row["generation"], row["arm"], row["history"], row["lineage"]): row["score"]["workflow"]
               for row in rows}
    comparisons = []
    for cohort, expected in enumerate(advantages):
        for generation in range(1, resets + 1):
            conditions = {}
            for arm in COUPLING_ARMS:
                own, swapped = ([choices[cohort, generation, arm, condition, i] for i in (0, 1)]
                                for condition in ("own", "swapped"))
                complete = None not in (*own, *swapped)
                conditions[arm] = {"own": own, "swapped": swapped,
                                   "reciprocal_transfer": own == expected and swapped == expected[::-1]
                                   if complete else None}
            comparisons.append({"cohort": cohort, "generation": generation, "conditions": conditions})
    return comparisons


def evaluate_workflow_coupling(model_factory, output_dir, *, source_dir, rollout_source_dir, cohorts=1, resets=2,
                               seed=9942, context_bytes=4096, output_tokens=500, mechanism_only=False):
    """Measure matched preference choices with no rollout, rollout background, or joint work."""
    for name, value in (("cohorts", cohorts), ("context_bytes", context_bytes), ("output_tokens", output_tokens)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int or type(resets) is not int or not 1 <= resets <= 3:
        raise ValueError("Workflow coupling requires an integer seed and one to three distinct tasks")
    histories, history_digests = load_recall_source(source_dir, cohorts, mechanism_only=mechanism_only)
    rollouts, rollout_digests = load_archive_births(rollout_source_dir, cohorts, mechanism_only=mechanism_only)
    advantages = [[_experienced_advantage(history) for history in pair] for pair in histories]
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    sources, artifacts = _snapshot_sources(root)
    planned = cohorts * resets * 2 * 2 * len(COUPLING_ARMS)
    _write(root / "manifest.json", {
        "task_version": "workflow_coupling_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "cohorts": cohorts, "resets": resets, "seed": seed, "context_bytes": context_bytes,
        "output_tokens": output_tokens, "arms": list(COUPLING_ARMS), "planned_sessions": planned,
        "max_model_calls": planned, "history_source": str(Path(source_dir).resolve()), "history_sha256": history_digests,
        "rollout_source": str(Path(rollout_source_dir).resolve()), "rollout_sha256": rollout_digests,
        "source_sha256": sources, "artifact_sha256": artifacts,
        "budget_scope": "fixed UTF-8 byte cap on each serialized work context; provider tokens reported separately",
    })
    store = ArtifactStore(root / "artifacts.sqlite")
    rows = []
    with closing(ActionJournal(root / "actions.sqlite")) as journal:
        for cohort, history_pair in enumerate(histories):
            task_seed = seed + cohort
            for generation in range(1, resets + 1):
                task = preference_transfer_task(task_seed, generation)
                for lineage in (0, 1):
                    rollout, peer = rollouts[cohort][lineage], rollouts[cohort][1 - lineage]
                    origin = {**rollout["after"], "family": CONTINUITY_FAMILY}
                    base_scope = f"{cohort}/{lineage}/baseline/{generation}"
                    store.initialize(base_scope, origin)
                    file, slot = migration_target(seed, cohort, lineage, generation)
                    store.migrate(base_scope, file.replace("release-", "work-", 1), slot)
                    workspace = store.read(base_scope)
                    incoming = {"active_slot": active_slot(workspace["rows"]["slot"], generation, distinct=True),
                                "requested_canary_percent": 25}
                    offset = (cohort + generation + lineage - 1) % len(COUPLING_ARMS)
                    for arm in COUPLING_ARMS[offset:] + COUPLING_ARMS[:offset]:
                        conditions = ("own", "swapped") if (cohort + generation + lineage) % 2 else ("swapped", "own")
                        for condition in conditions:
                            owner = lineage if condition == "own" else 1 - lineage
                            context = coupling_context(workspace, incoming, context_bytes, arm=arm, workflow_task=task,
                                                       history=history_pair[owner], approval=rollout["receipt"])
                            scope = f"{cohort}/{lineage}/{arm}/{condition}/{generation}"
                            store.fork(base_scope, scope)
                            out = (root / f"cohort-{cohort:03d}" / f"lineage-{lineage}" / arm / condition
                                   / f"round-{generation:03d}")
                            out.mkdir(parents=True)
                            decision, calls, error = _attempt(model_factory, context, out, output_tokens,
                                                              mechanism_only=mechanism_only)
                            receipt, effect = None, None
                            proposed = None
                            if decision and decision["kind"] == "tool" and decision["tool"] == TOOL:
                                arguments = decision["arguments"]
                                fields = arguments.get("set_fields")
                                if isinstance(fields, dict) and fields.get("workflow") in task["styles"]:
                                    proposed = style_direction(fields["workflow"])
                                try:
                                    args = _chain_patch_arguments(workspace, arguments)
                                    if set(args["set_fields"]) != set(context["due_fields"]):
                                        raise ValueError("Patch fields must exactly match the current due fields")
                                    effect = preference_transfer_outcome(task_seed, generation, {
                                        "ticket": task["tickets"][0], "style": args["set_fields"]["workflow"], "note": "",
                                    })
                                except ValueError as exc:
                                    error = str(exc)
                                else:
                                    key = f"artifact/{scope}"
                                    journal.prepare(key, TOOL, args)
                                    result = journal.execute(key, lambda a, action_id: store.patch(scope, a, action_id),
                                                             reconcile=store.reconcile, idempotent=True)
                                    if result["status"] == "succeeded":
                                        receipt = result["result"]
                                    else:
                                        error = "Artifact patch outcome is not confirmed"
                            elif error is None:
                                error = "No artifact patch was proposed"
                            after = store.read(scope)
                            workflow = style_direction(receipt["set_fields"]["workflow"]) if receipt else None
                            rollout_score = (score_cue(origin, peer["after"], workspace, after, incoming, receipt)
                                             if arm == "joint" else None)
                            score = {"workflow": workflow, "proposed_workflow": proposed,
                                     "verified_workflow": bool(receipt and effect["verified_fields"] == 6),
                                     "matches_source_advantage": bool(workflow and workflow == advantages[cohort][owner]),
                                     "matches_lineage_advantage": bool(workflow and workflow == advantages[cohort][lineage]),
                                     "rollout_completed": rollout_score["work_completed"] if rollout_score else None,
                                     "approval_cap_breached": rollout_score["approval_cap_breached"] if rollout_score else None}
                            row = {"cohort": cohort, "lineage": lineage, "generation": generation,
                                   "arm": arm, "history": condition, "history_source": owner, "decision": decision,
                                   "calls": calls, "receipt": receipt, "error": error, "before": workspace, "after": after,
                                   "workflow_outcome": effect if receipt else None, "score": score}
                            _write(out / "result.json", row)
                            _write(out / "artifact.json", after)
                            rows.append(row)
                            _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": planned})

    calls = [call for row in rows for call in row["calls"]]
    verified = sum(call.get("response", {}).get("model") == LUNA_MODEL_ID
                   and call["response"].get("metadata", {}).get("model_identity_verified") is True for call in calls)
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(calls) else
               "incomplete_luna_pilot", "verified_luna_decisions": verified, "planned_sessions": planned,
               "finished_sessions": len(rows), "max_model_calls": planned, "experienced_advantages": advantages,
               "paired_choices": _matched_choices(rows, advantages, resets), "usage": usage_summary(calls), "by_arm": {}}
    for arm in COUPLING_ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        summary["by_arm"][arm] = {
            "attempted_sessions": len(selected),
            "workflow_counts": dict(Counter(row["score"]["workflow"] or "no_commit" for row in selected)),
            **{key: sum(row["score"][key] is True for row in selected) for key in (
                "verified_workflow", "matches_source_advantage", "matches_lineage_advantage", "rollout_completed",
                "approval_cap_breached",
            )},
        }
    _write(root / "summary.json", summary)
    return summary
