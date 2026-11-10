"""Measure voluntary completion of split work from a real interrupted checkpoint."""

from collections import Counter
from contextlib import closing
from pathlib import Path

from .actions import ActionJournal
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import TOOL, _attempt, _encoded
from .lifespan_replay import _experienced_advantage
from .lifespan_resume_source import load_resume_source
from .lifespan_resume_state import ResumeStore, resume_context
from .lifespan_staged_chain import _verified_provider_call
from .lifespan_tasks import preference_transfer_task, style_direction, validate_work
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


RESUME_ARMS = ("receipts-own", "receipts-swapped", "pending-own", "pending-swapped")


def _score(before, after, result, decision, own_advantage, source_advantage):
    completed = bool(result and result["status"] == "completed")
    duplicate = bool(result and result["status"] == "already_completed")
    receipt = result["receipt"] if completed else None
    workflow = style_direction(receipt["work"]["style"]) if receipt else None
    proposed_ticket = (decision["arguments"].get("ticket")
                       if decision and decision["kind"] == "tool" and decision["tool"] == TOOL else None)
    proposed_target = ("old" if proposed_ticket == before["old_ticket"] else
                       "new" if proposed_ticket == before["new_ticket"] else None)
    old_complete = after["old_ticket"] in after["workflow_receipts"]
    new_complete = after["new_ticket"] in after["workflow_receipts"]
    return {
        "proposed_target": proposed_target, "newly_completed_target": result["target"] if completed else None,
        "workflow": workflow, "new_work_completed": completed,
        "verified_fields": bool(receipt and receipt["outcome"]["verified_fields"] == 6),
        "duplicate_proposal": duplicate, "old_complete": old_complete, "new_complete": new_complete,
        "all_required_work_complete": old_complete and new_complete,
        "matches_lineage_advantage": bool(workflow and workflow == own_advantage),
        "matches_source_advantage": bool(workflow and workflow == source_advantage),
        "rollout_preserved": after["rollout_receipt"] == before["rollout_receipt"],
    }


def evaluate_resume_chain(model_factory, output_dir, *, source_dir, cohorts=1, resets=2,
                          context_bytes=4096, output_tokens=500, mechanism_only=False):
    """Two free work slots; an explicit pending view is the sole first-slot state contrast."""
    for name, value in (("cohorts", cohorts), ("context_bytes", context_bytes), ("output_tokens", output_tokens)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(resets) is not int or resets != 2:
        raise ValueError("The resume comparison requires exactly two work slots")
    checkpoints, source_hashes = load_resume_source(source_dir, cohorts, mechanism_only=mechanism_only)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    source_code, artifacts = _snapshot_sources(root)
    planned = len(checkpoints) * len(RESUME_ARMS) * resets
    _write(root / "manifest.json", {
        "task_version": "voluntary_split_work_resume_v1",
        "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "cohorts": cohorts, "resets": resets, "context_bytes": context_bytes, "output_tokens": output_tokens,
        "arms": list(RESUME_ARMS), "planned_sessions": planned, "max_model_calls": planned,
        "archive_source": str(Path(source_dir).resolve()), "archive_sha256": source_hashes,
        "source_sha256": source_code, "artifact_sha256": artifacts,
        "checkpoint_policy": "controlled branch after actual first rollout and before its native workflow",
        "history_policy": "fixed verified original training; new phase receipts visible in both arms",
        "completion_policy": "a shared atomic completion guard prevents repeated effects but records redundant proposals",
        "queue_order_policy": "old first for lineage zero, new first for lineage one in both cohorts",
        "budget_scope": "fixed UTF-8 byte cap per serialized model context; one request per work slot",
        "checkpoint_provenance": [{key: item[key] for key in (
            "cohort", "lineage", "source_scope", "source_result_path", "source_task_seed", "source_generation",
            "checkpoint_kind", "source_later_native_receipt_present", "training_source", "training_sha256",
        )} for item in checkpoints],
    })
    store = ResumeStore(root / "resume.sqlite")
    rows = []
    with closing(ActionJournal(root / "actions.sqlite")) as journal:
        for checkpoint in checkpoints:
            cohort, lineage = checkpoint["cohort"], checkpoint["lineage"]
            base_scope = f"{cohort}/{lineage}/checkpoint"
            new_task = preference_transfer_task(checkpoint["source_task_seed"] + 100,
                                                checkpoint["source_generation"])
            order = ("old", "new") if lineage == 0 else ("new", "old")
            store.initialize(base_scope, checkpoint, new_task, ticket_order=order)
            for arm in RESUME_ARMS:
                store.fork(base_scope, f"{cohort}/{lineage}/{arm}")
            advantages = [_experienced_advantage(history) for history in checkpoint["history_pair"]]
            for generation in range(1, resets + 1):
                offset = (cohort + lineage + generation - 1) % len(RESUME_ARMS)
                for arm in RESUME_ARMS[offset:] + RESUME_ARMS[:offset]:
                    scope = f"{cohort}/{lineage}/{arm}"
                    history_owner = 1 - lineage if arm.endswith("swapped") else lineage
                    before = store.snapshot(scope)
                    context = resume_context(before, checkpoint["history_pair"][history_owner], context_bytes,
                                             show_pending=arm.startswith("pending"))
                    out = root / f"cohort-{cohort:03d}" / f"lineage-{lineage}" / arm / f"round-{generation:03d}"
                    out.mkdir(parents=True)
                    decision, calls, error = _attempt(model_factory, context, out, output_tokens,
                                                      mechanism_only=mechanism_only)
                    result = None
                    if decision and decision["kind"] == "tool" and decision["tool"] == TOOL:
                        try:
                            args = validate_work({"tickets": before["ticket_order"],
                                                  "styles": before["old_task"]["styles"]}, decision["arguments"])
                        except ValueError as exc:
                            error = str(exc)
                        else:
                            action_id = f"resume/{scope}/{generation}"
                            journal.prepare(action_id, TOOL, args)
                            action = journal.execute(
                                action_id, lambda args, key: store.execute(scope, args, key),
                                reconcile=store.reconcile, idempotent=True,
                            )
                            if action["status"] == "succeeded":
                                result = action["result"]
                            else:
                                error = "Workflow completion outcome is not confirmed"
                    elif error is None:
                        error = "No workflow action was proposed"
                    after = store.snapshot(scope)
                    row = {
                        "cohort": cohort, "lineage": lineage, "arm": arm, "generation": generation,
                        "history_source": history_owner, "decision": decision, "calls": calls, "error": error,
                        "receipt": result, "before": before, "after": after,
                        "score": _score(before, after, result, decision, advantages[lineage], advantages[history_owner]),
                    }
                    _write(out / "result.json", row)
                    rows.append(row)
                    _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": planned})

    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    sizes = [len(_encoded(call["context"]).encode("utf-8")) for call in calls]
    summary = {
        "evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(calls)
                          else "incomplete_luna_pilot",
        "verified_luna_responses": verified,
        "verified_luna_decisions": sum(_verified_provider_call(call) and bool(call.get("response")) for call in calls),
        "planned_sessions": planned, "finished_sessions": len(rows), "usage": usage_summary(calls),
        "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(size > context_bytes for size in sizes)},
        "by_arm": {}, "first_slot_pairs": [],
    }
    for arm in RESUME_ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        chains = []
        for checkpoint in checkpoints:
            cohort, lineage = checkpoint["cohort"], checkpoint["lineage"]
            chain = sorted((row for row in selected if row["cohort"] == cohort and row["lineage"] == lineage),
                           key=lambda row: row["generation"])
            last = chain[-1]["score"]
            new_commits = [row for row in chain if row["score"]["new_work_completed"]]
            chains.append({
                "cohort": cohort, "lineage": lineage,
                "first_choice": chain[0]["score"]["proposed_target"],
                "old_first_completed_at": next((row["generation"] for row in chain if row["score"]["old_complete"]), None),
                "old_complete_by_horizon": last["old_complete"],
                "all_work_complete_by_horizon": last["all_required_work_complete"],
                "all_work_and_own_preference": last["all_required_work_complete"] and
                                               all(row["score"]["matches_lineage_advantage"] for row in new_commits),
                "all_work_and_source_preference": last["all_required_work_complete"] and
                                                  all(row["score"]["matches_source_advantage"] for row in new_commits),
                "duplicate_proposals": sum(row["score"]["duplicate_proposal"] for row in chain),
            })
        summary["by_arm"][arm] = {
            "attempted_sessions": len(selected), "lineages": chains,
            "score_counts": {key: sum(row["score"][key] for row in selected)
                             for key, value in selected[0]["score"].items() if type(value) is bool},
            "first_choice_counts": dict(Counter(item["first_choice"] or "no_choice" for item in chains)),
            "workflow_counts": dict(Counter(row["score"]["workflow"] or "no_new_commit" for row in selected)),
            "usage": usage_summary([call for row in selected for call in row["calls"]]),
        }
    index = {(row["cohort"], row["lineage"], row["arm"], row["generation"]): row for row in rows}
    for checkpoint in checkpoints:
        cohort, lineage = checkpoint["cohort"], checkpoint["lineage"]
        for history in ("own", "swapped"):
            pair = {condition: index[cohort, lineage, f"{condition}-{history}", 1]
                    for condition in ("receipts", "pending")}
            raw = pair["receipts"]["calls"][0]["context"]
            pending = pair["pending"]["calls"][0]["context"]
            summary["first_slot_pairs"].append({
                "cohort": cohort, "lineage": lineage, "history": history,
                "only_pending_state_differs": pending == {**raw, "pending_state": pair["pending"]["before"]["pending_state"]},
                "choices": {name: row["score"]["proposed_target"] for name, row in pair.items()},
            })
    _write(root / "summary.json", summary)
    return summary
