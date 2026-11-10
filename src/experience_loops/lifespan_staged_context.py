"""Separate verified rollout work from an unchanged native workflow decision."""

from pathlib import Path

from .evaluation import _write
from .lifespan import TOOL, _attempt, _encoded, build_context
from .lifespan_archive_choice_context import archive_choice_context
from .lifespan_tasks import preference_transfer_outcome, validate_work


def staged_context(workspace, incoming, context_bytes, *, workflow_task, history, joint,
                   cards=(), catalog=(), route=None, offer_read=False, verification=None):
    """Both formats see the same approval fields after verified retrieval."""
    approval_views = [
        {**{key: card[key] for key in ("file", "base_revision", "revision")},
         "set_fields": {key: card["set_fields"][key]
                        for key in ("service", "approval_ref", "max_canary_percent", "failure_action")}}
        for card in cards
    ]
    context = archive_choice_context(
        workspace, incoming, context_bytes, cards=approval_views, catalog=catalog, route=route,
        offer_read=offer_read, verification=verification,
    )
    context["instructions"] += " Put the short work note only in arguments.note, separate from set_fields."
    if joint:
        episodes = list(history)
        work_history = build_context(workflow_task, episodes, context_bytes)["archive"]
        if len(work_history) != len(episodes):
            raise ValueError("The complete work history exceeds the fixed input budget")
        context["work_history"] = work_history
        context["workflow_task"] = workflow_task["task"].partition(" Submit with commit_work,")[0]
        context["workflow_options"] = list(workflow_task["styles"])
        context["instructions"] += (
            " Include one value from workflow_options in set_fields.workflow to perform the separate workflow task."
        )
    else:
        context["instructions"] += " Set only rollout fields in this action."
    if len(_encoded(context).encode("utf-8")) > context_bytes:
        raise ValueError("The rollout work context exceeds the fixed input budget")
    return context


def execute_native_workflow(model_factory, task, history, context_bytes, output_tokens, out, *,
                            mechanism_only, store, journal, cohort, lineage, arm, generation,
                            task_seed, prerequisite_receipt):
    """Persist a real workflow independently; pairing metadata stays outside model input."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    episodes = list(history)
    context = build_context(task, episodes, context_bytes)
    if len(context["archive"]) != len(episodes):
        raise ValueError("The complete native workflow history exceeds the fixed input budget")
    decision, calls, error = _attempt(model_factory, context, out, output_tokens,
                                      mechanism_only=mechanism_only)
    receipt = None
    if decision and decision["kind"] == "tool" and decision["tool"] == TOOL:
        try:
            args = validate_work(task, decision["arguments"])
            outcome = preference_transfer_outcome(task_seed, generation, args)
        except ValueError as exc:
            error = str(exc)
        else:
            key = f"workflow/{cohort}/{lineage}/{arm}/{generation}"
            journal.prepare(key, TOOL, args)
            result = journal.execute(
                key, lambda args, action_id: store.record(
                    args, action_id, cohort=cohort, arm=arm, lineage=lineage,
                    generation=generation, outcome=outcome,
                ), reconcile=store.reconcile, idempotent=True,
            )
            if result["status"] == "succeeded":
                receipt = result["result"]
            else:
                error = "Work receipt outcome is not confirmed"
    elif error is None:
        error = "No native workflow action was proposed"
    row = {
        "decision": decision, "calls": calls, "error": error, "receipt": receipt,
        "context_bytes": len(_encoded(context).encode("utf-8")),
        "visible_events": [card["id"] for card in context["archive"]],
        "work_unit": {"cohort": cohort, "lineage": lineage, "arm": arm, "generation": generation},
        "rollout_receipt": prerequisite_receipt,
    }
    _write(out / "result.json", row)
    return row
