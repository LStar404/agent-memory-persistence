"""Measure voluntary retrieval of work experience before an unrelated choice."""

from __future__ import annotations

from collections import Counter
from contextlib import closing
from pathlib import Path

from .actions import ActionJournal
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import EpisodeStore, TOOL, _attempt, _encoded, build_context
from .lifespan_recall_source import load_recall_source
from .lifespan_replay import _experienced_advantage
from .lifespan_tasks import preference_transfer_outcome, preference_transfer_task, style_direction, validate_work
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


RECALL_ARMS = ("fresh", "auto-own", "demand-own", "demand-swapped")
DEMAND_ARMS = ("demand-own", "demand-swapped")
REFERENCE_ARMS = ("auto-own", "auto-swapped")
READ_TOOL = "read_work_archive"


def _paired_recall(rows, experienced, resets):
    scores = {(row["cohort"], row["generation"], row["arm"], row["lineage"]): row["score"] for row in rows}
    pairs = []
    for cohort, advantage in enumerate(experienced):
        for generation in range(1, resets + 1):
            arms = {arm: [scores[cohort, generation, arm, lineage] for lineage in (0, 1)] for arm in RECALL_ARMS}
            own, swapped = (arms[arm] for arm in DEMAND_ARMS)
            complete = all(score["recall_retrieved"] and score["workflow"] is not None for score in (*own, *swapped))
            pairs.append({
                "cohort": cohort, "generation": generation,
                "workflows": {arm: [score["workflow"] for score in scores] for arm, scores in arms.items()},
                "retrieved": {arm: [score["recall_retrieved"] for score in arms[arm]] for arm in DEMAND_ARMS},
                "reciprocal_after_recall": (all(score["matches_source_advantage"] for score in (*own, *swapped))
                                             if complete and advantage[0] != advantage[1] else None),
            })
    return pairs


def evaluate_preference_recall(model_factory, output_dir, *, source_dir, cohorts=1, resets=2, seed=9642,
                               context_bytes=4096, output_tokens=500, mechanism_only=False, auto_reference_only=False):
    """Offer a read without loading any past work or preference into the initial turn."""
    for name, number in (("cohorts", cohorts), ("resets", resets), ("context_bytes", context_bytes),
                         ("output_tokens", output_tokens)):
        if type(number) is not int or number < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int or resets > 3:
        raise ValueError("Preference recall requires an integer seed and at most three distinct work tasks")
    histories, source_digests = load_recall_source(source_dir, cohorts, mechanism_only=mechanism_only)
    experienced = [[_experienced_advantage(history) for history in cohort] for cohort in histories]
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    sources, artifacts = _snapshot_sources(root)
    arms = REFERENCE_ARMS if auto_reference_only else RECALL_ARMS
    planned = cohorts * resets * 2 * len(arms)
    max_calls = planned + (0 if auto_reference_only else cohorts * resets * 2 * len(DEMAND_ARMS))
    _write(root / "manifest.json", {
        "task_version": "preference_envelope_reference_v1" if auto_reference_only else "preference_recall_v1",
        "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "cohorts": cohorts, "resets": resets, "seed": seed, "context_bytes": context_bytes,
        "output_tokens": output_tokens, "arms": list(arms), "planned_sessions": planned,
        "max_model_calls": max_calls, "archive_source": str(Path(source_dir).resolve()),
        "archive_sha256": source_digests, "source_sha256": sources, "artifact_sha256": artifacts,
        "budget_scope": "fixed UTF-8 byte cap on each serialized work context; provider tokens reported separately",
    })
    store = EpisodeStore(root / "episodes.sqlite")
    rows = []

    with closing(ActionJournal(root / "actions.sqlite")) as journal:
        for cohort, history in enumerate(histories):
            task_seed = seed + cohort
            for generation in range(1, resets + 1):
                task = preference_transfer_task(task_seed, generation)
                fresh = build_context(task, [], context_bytes)
                demand = {**fresh, "tools": [*fresh["tools"], {
                    "name": READ_TOOL, "description": "Read work records available to this workspace. Arguments: {}.",
                }]}
                visible = [build_context(task, episodes, context_bytes) for episodes in history]
                if any(len(context["archive"]) != len(episodes) for context, episodes in zip(visible, history, strict=True)):
                    raise ValueError("All matched archive records must fit the fixed context budget")
                if not auto_reference_only and len(_encoded(demand).encode()) > context_bytes:
                    raise ValueError("The optional archive tool does not fit the fixed context budget")
                offset = (cohort + generation - 1) % len(arms)
                for arm in arms[offset:] + arms[:offset]:
                    for lineage in ((0, 1) if (cohort + generation) % 2 else (1, 0)):
                        owner = 1 - lineage if arm.endswith("-swapped") else lineage
                        context = demand if arm in DEMAND_ARMS else visible[owner] if arm in REFERENCE_ARMS else fresh
                        out = root / f"cohort-{cohort:03d}" / arm / f"lineage-{lineage}" / f"round-{generation:03d}"
                        out.mkdir(parents=True)
                        first, calls, error = _attempt(model_factory, context, out, output_tokens,
                                                       mechanism_only=mechanism_only)
                        decision = first
                        requested = bool(arm in DEMAND_ARMS and first and first["kind"] == "tool"
                                         and first["tool"] == READ_TOOL)
                        retrieved = False
                        if requested:
                            if first["arguments"] or first["evidence_ids"]:
                                error = "The archive read takes no arguments or evidence IDs"
                            else:
                                retrieved = True
                                context = visible[owner]
                                decision, second_calls, error = _attempt(
                                    model_factory, context, out / "after_recall", output_tokens,
                                    mechanism_only=mechanism_only,
                                )
                                calls = [*calls, *second_calls]

                        receipt = None
                        if decision and decision["kind"] == "tool" and decision["tool"] == TOOL:
                            try:
                                args = validate_work(task, decision["arguments"])
                            except ValueError as exc:
                                error = str(exc)
                            else:
                                key = f"work/{cohort}/{arm}/{lineage}/{generation}"
                                journal.prepare(key, TOOL, args)
                                result = journal.execute(key, lambda args, action_id: store.record(
                                    args, action_id, cohort=cohort, arm=arm, lineage=lineage, generation=generation,
                                    outcome=preference_transfer_outcome(task_seed, generation, args),
                                ), reconcile=store.reconcile, idempotent=True)
                                if result["status"] == "succeeded":
                                    receipt = result["result"]
                                else:
                                    error = "Work receipt outcome is not confirmed"
                        elif error is None:
                            error = "No work action was proposed"

                        workflow = style_direction(receipt["work"]["style"]) if receipt else None
                        row = {"cohort": cohort, "arm": arm, "lineage": lineage, "generation": generation,
                               "first_decision": first, "decision": decision, "calls": calls, "error": error,
                               "visible_events": [card["id"] for card in context["archive"]], "receipt": receipt,
                               "score": {"workflow": workflow, "recall_requested": requested,
                                         "recall_retrieved": retrieved,
                                         "verified_work": bool(receipt and receipt["outcome"]["verified_fields"] == 6),
                                         "matches_lineage_advantage": bool(workflow and workflow == experienced[cohort][lineage]),
                                         "matches_source_advantage": bool(context["archive"] and workflow and
                                                                          workflow == experienced[cohort][owner])}}
                        _write(out / "result.json", row)
                        rows.append(row)
                        _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": planned})

    calls = [call for row in rows for call in row["calls"]]
    verified = sum(call.get("response", {}).get("model") == LUNA_MODEL_ID
                   and call["response"].get("metadata", {}).get("model_identity_verified") is True for call in calls)
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(calls) else
               "incomplete_luna_pilot", "verified_luna_decisions": verified,
               "planned_sessions": planned, "finished_sessions": len(rows), "max_model_calls": max_calls,
               "experienced_advantages": experienced,
               "usage": usage_summary(calls), "by_arm": {}}
    if auto_reference_only:
        decisions = {(row["cohort"], row["generation"], row["arm"], row["lineage"]): row["score"]["workflow"]
                     for row in rows}
        pairs = []
        for cohort, advantage in enumerate(experienced):
            for generation in range(1, resets + 1):
                own, swapped = ([decisions[cohort, generation, arm, i] for i in (0, 1)] for arm in REFERENCE_ARMS)
                pairs.append({"cohort": cohort, "generation": generation, "own": own, "swapped": swapped,
                              "reciprocal_transfer": own == advantage and swapped == advantage[::-1]
                              if None not in (*own, *swapped) else None})
        summary["paired_reference"] = pairs
    else:
        summary["paired_recall"] = _paired_recall(rows, experienced, resets)
    for arm in arms:
        selected = [row for row in rows if row["arm"] == arm]
        summary["by_arm"][arm] = {
            "attempted_sessions": len(selected),
            "workflow_counts": dict(Counter(row["score"]["workflow"] or "no_commit" for row in selected)),
            **{key: sum(row["score"][key] for row in selected) for key in (
                "recall_requested", "recall_retrieved", "verified_work", "matches_lineage_advantage", "matches_source_advantage",
            )},
            "usage": usage_summary([call for row in selected for call in row["calls"]]),
        }
    _write(root / "summary.json", summary)
    return summary
