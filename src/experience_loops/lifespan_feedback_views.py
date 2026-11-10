"""Separate proof of completion, recent actions and recent performance feedback."""

from collections import Counter
from contextlib import closing
from pathlib import Path

from .actions import ActionJournal
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import TOOL, _encoded
from .lifespan_feedback_context import attempt_feedback_action, import_feedback_checkpoint
from .lifespan_feedback_source import load_feedback_source
from .lifespan_replay import _experienced_advantage
from .lifespan_resume_chain import _score
from .lifespan_resume_state import ResumeStore
from .lifespan_staged_chain import _verified_provider_call
from .lifespan_tasks import style_direction, validate_work
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


FEEDBACK_VIEWS = ("completion", "action", "full")
FEEDBACK_ARMS = tuple(f"{view}-{history}" for view in FEEDBACK_VIEWS for history in ("own", "swapped"))


def evaluate_feedback_views(model_factory, output_dir, *, source_dir, cohorts=1, repeats=2,
                            context_bytes=4096, output_tokens=500, mechanism_only=False):
    """Compare assigned views, counting reads and failures in their original condition."""
    for name, value in (("cohorts", cohorts), ("context_bytes", context_bytes), ("output_tokens", output_tokens)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(repeats) is not int or not 1 <= repeats <= 3:
        raise ValueError("The feedback comparison requires one to three repeated judgments")
    checkpoints, digests = load_feedback_source(source_dir, cohorts, mechanism_only=mechanism_only)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    source_code, artifacts = _snapshot_sources(root)
    planned = len(checkpoints) * len(FEEDBACK_ARMS) * repeats
    _write(root / "manifest.json", {
        "task_version": "recent_work_feedback_views_v1",
        "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "cohorts": cohorts, "repeats": repeats, "context_bytes": context_bytes, "output_tokens": output_tokens,
        "arms": list(FEEDBACK_ARMS), "planned_sessions": planned, "max_model_calls": 2 * planned,
        "archive_source": str(Path(source_dir).resolve()), "archive_sha256": digests,
        "source_sha256": source_code, "artifact_sha256": artifacts,
        "checkpoint_policy": "same actual pending-own first-slot completion before the second-slot decision",
        "view_policy": {"completion": "record/ticket/phase only", "action": "completion plus style and note",
                        "full": "action plus observed_result"},
        "retrieval_policy": "same optional raw-record read in every initial view; at most one read; all assigned rows retained",
        "repetition_scope": "repeat judgments from the same frozen checkpoint; not new independent histories",
        "budget_scope": "fixed UTF-8 cap per work input; optional reads and actual provider tokens counted separately",
    })
    store = ResumeStore(root / "resume.sqlite")
    rows = []
    with closing(ActionJournal(root / "actions.sqlite")) as journal:
        for unit in checkpoints:
            cohort, lineage = unit["cohort"], unit["lineage"]
            base_scope = f"{cohort}/{lineage}/checkpoint"
            import_feedback_checkpoint(store, base_scope, unit)
            advantages = [_experienced_advantage(history) for history in unit["history_pair"]]
            recent_workflow = style_direction(unit["recent_receipt"]["work"]["style"])
            for repeat in range(1, repeats + 1):
                offset = (cohort + lineage + repeat - 1) % len(FEEDBACK_ARMS)
                for arm in FEEDBACK_ARMS[offset:] + FEEDBACK_ARMS[:offset]:
                    view, history_mode = arm.split("-", 1)
                    owner = lineage if history_mode == "own" else 1 - lineage
                    scope = f"{cohort}/{lineage}/{arm}/{repeat}"
                    store.fork(base_scope, scope)
                    before = store.snapshot(scope)
                    out = root / f"cohort-{cohort:03d}" / f"lineage-{lineage}" / arm / f"repeat-{repeat:03d}"
                    out.mkdir(parents=True)
                    attempt = attempt_feedback_action(
                        model_factory, before, unit["history_pair"][owner], context_bytes, out, output_tokens,
                        view=view, mechanism_only=mechanism_only,
                    )
                    decision, error, result = attempt["decision"], attempt["error"], None
                    if decision and decision["kind"] == "tool" and decision["tool"] == TOOL:
                        try:
                            args = validate_work({"tickets": before["ticket_order"],
                                                  "styles": before["old_task"]["styles"]}, decision["arguments"])
                        except ValueError as exc:
                            error = str(exc)
                        else:
                            key = f"feedback/{scope}"
                            journal.prepare(key, TOOL, args)
                            action = journal.execute(
                                key, lambda args, action_id: store.execute(scope, args, action_id),
                                reconcile=store.reconcile, idempotent=True,
                            )
                            if action["status"] == "succeeded":
                                result = action["result"]
                            else:
                                error = "Workflow completion outcome is not confirmed"
                    elif error is None:
                        error = "No workflow action was proposed"
                    after = store.snapshot(scope)
                    score = _score(before, after, result, decision, advantages[lineage], advantages[owner])
                    proposed_method = (style_direction(decision["arguments"].get("style"))
                                       if decision and decision["kind"] == "tool" and decision["tool"] == TOOL else None)
                    score.update(
                        matches_recent_action=bool(score["workflow"] and score["workflow"] == recent_workflow),
                        proposed_workflow=proposed_method,
                        read_requested=attempt["read_requested"], read_retrieved=attempt["read_retrieved"],
                    )
                    row = {
                        "cohort": cohort, "lineage": lineage, "arm": arm, "view": view, "repeat": repeat,
                        "history_source": owner, "recent_workflow": recent_workflow,
                        "first_decision": attempt["first_decision"], "decision": decision,
                        "calls": attempt["calls"], "error": error, "receipt": result,
                        "read_requested": attempt["read_requested"], "read_retrieved": attempt["read_retrieved"],
                        "requested_record": attempt["requested_record"],
                        "before": before, "after": after, "score": score,
                    }
                    _write(out / "result.json", row)
                    rows.append(row)
                    _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": planned,
                                                   "model_calls": sum(len(item["calls"]) for item in rows)})

    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    sizes = [len(_encoded(call["context"]).encode("utf-8")) for call in calls]
    summary = {
        "evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(calls)
                          else "incomplete_luna_pilot",
        "verified_luna_responses": verified,
        "verified_luna_decisions": sum(_verified_provider_call(call) and bool(call.get("response")) for call in calls),
        "planned_sessions": planned, "finished_sessions": len(rows), "max_model_calls": 2 * planned,
        "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(size > context_bytes for size in sizes)},
        "usage": usage_summary(calls), "by_arm": {}, "by_view": {}, "repeat_consistency": [],
    }

    def summarize(selected):
        return {
            "attempted_sessions": len(selected),
            "score_counts": {key: sum(row["score"][key] for row in selected)
                             for key, value in selected[0]["score"].items() if type(value) is bool},
            "workflow_counts": dict(Counter(row["score"]["workflow"] or "no_new_effect" for row in selected)),
            "proposed_workflow_counts": dict(Counter(row["score"]["proposed_workflow"] or "no_proposal"
                                                       for row in selected)),
            "first_action_counts": dict(Counter(row["first_decision"]["tool"] if row["first_decision"]
                                                  and row["first_decision"]["kind"] == "tool" else "no_tool"
                                                  for row in selected)),
            "usage": usage_summary([call for row in selected for call in row["calls"]]),
        }

    for arm in FEEDBACK_ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        summary["by_arm"][arm] = summarize(selected)
        for unit in checkpoints:
            cohort, lineage = unit["cohort"], unit["lineage"]
            repeated = sorted((row for row in selected if row["cohort"] == cohort and row["lineage"] == lineage),
                              key=lambda row: row["repeat"])
            workflows = [row["score"]["workflow"] for row in repeated]
            contexts = [_encoded(row["calls"][0]["context"]) for row in repeated]
            summary["repeat_consistency"].append({
                "cohort": cohort, "lineage": lineage, "arm": arm, "workflows": workflows,
                "identical_initial_inputs": len(set(contexts)) == 1,
                "all_new_work_committed": all(row["score"]["new_work_completed"] for row in repeated),
                "same_workflow_when_all_committed": len(set(workflows)) == 1 if None not in workflows else None,
            })
    for view in FEEDBACK_VIEWS:
        summary["by_view"][view] = summarize([row for row in rows if row["view"] == view])
    _write(root / "summary.json", summary)
    return summary
