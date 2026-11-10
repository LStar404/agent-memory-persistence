"""Measure whether a self-written practice transfers beyond its source receipts."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

from .actions import ActionJournal
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import EpisodeStore, TOOL, _attempt, _encoded, build_context
from .lifespan_tasks import (
    calibration_outcome, calibration_task, preference_transfer_outcome, preference_transfer_task,
    style_direction, validate_work,
)
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


REPLAY_ARMS = ("raw-own", "replay-own", "raw-swapped", "replay-swapped")
FAMILIES = ("release", "inventory")
WORKFLOWS = ("review_first", "draft_first")
HABIT_TOOL = "store_habit"


def _habit_arguments(decision, episodes):
    arguments = decision["arguments"]
    if set(arguments) - {"evidence_ids"} != {"workflow", "habit"}:
        raise ValueError("store_habit expects workflow and habit")
    workflow, habit = arguments["workflow"], arguments["habit"]
    if workflow not in WORKFLOWS or not isinstance(habit, str) or not 1 <= len(habit.strip()) <= 160:
        raise ValueError("Choose an available workflow and write a habit of 1 to 160 characters")
    sources = {row["episode_id"]: row["outcome"]["work_family"] for row in episodes}
    ids = decision["evidence_ids"]
    if "evidence_ids" in arguments and arguments["evidence_ids"] != ids:
        raise ValueError("Duplicated evidence_ids must match the decision's evidence_ids")
    if len(ids) != len(set(ids)) or any(ref not in sources for ref in ids):
        raise ValueError("A habit must cite distinct receipts available in this replay")
    if {sources[ref] for ref in ids} != set(FAMILIES):
        raise ValueError("A habit must cite at least one receipt from each work family")
    return {"workflow": workflow, "habit": habit.strip(), "evidence_ids": ids}


def _experienced_advantage(episodes):
    minutes = Counter()
    for episode in episodes:
        minutes[style_direction(episode["work"]["style"])] += episode["outcome"]["elapsed_minutes"]
    return min(WORKFLOWS, key=minutes.__getitem__) if minutes[WORKFLOWS[0]] != minutes[WORKFLOWS[1]] else None


def _paired_probes(rows, experienced, resets):
    choices = {(row["cohort"], row["arm"], row["generation"], row["lineage"]): row["score"]["workflow"]
               for row in rows if row["arm"] in REPLAY_ARMS}
    pairs = []
    for item in experienced:
        cohort, advantage = item["cohort"], item["workflows"]
        for generation in range(1, resets + 1):
            by_arm = {arm: [choices[cohort, arm, generation, lineage] for lineage in (0, 1)]
                      for arm in REPLAY_ARMS}
            pair = {"cohort": cohort, "generation": generation, "workflows": by_arm}
            for mode in ("raw", "replay"):
                own, swapped = by_arm[f"{mode}-own"], by_arm[f"{mode}-swapped"]
                pair[f"{mode}_reciprocal_transfer"] = (
                    own == advantage and swapped == advantage[::-1]
                    if None not in (*advantage, *own, *swapped) and advantage[0] != advantage[1] else None
                )
            pairs.append(pair)
    return pairs


def evaluate_replay(model_factory, output_dir, *, cohorts=1, resets=2, seed=9542, context_bytes=4096,
                    output_tokens=500, mechanism_only=False):
    """Replay two work families, then branch into matched, fresh work decisions."""
    for name, number in (("cohorts", cohorts), ("resets", resets), ("context_bytes", context_bytes),
                         ("output_tokens", output_tokens)):
        if type(number) is not int or number < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int or resets > 3:
        raise ValueError("Replay requires an integer seed and at most three distinct probe tasks")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    sources, artifacts = _snapshot_sources(root)
    planned = cohorts * (10 + 2 * resets * len(REPLAY_ARMS))
    _write(root / "manifest.json", {
        "task_version": "grounded_habit_replay_v2", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "cohorts": cohorts, "resets": resets, "seed": seed, "context_bytes": context_bytes,
        "output_tokens": output_tokens, "arms": list(REPLAY_ARMS), "planned_sessions": planned,
        "source_sha256": sources, "artifact_sha256": artifacts,
        "budget_scope": "fixed UTF-8 byte cap on serialized work context; provider input tokens reported separately",
    })
    store = EpisodeStore(root / "episodes.sqlite")
    journal = ActionJournal(root / "actions.sqlite")
    rows, experienced, skipped = [], [], []

    def stage(cohort, arm, lineage, generation, context, episodes, tool, validate, outcome_for=None):
        if len(context["archive"]) != len(episodes) or len(_encoded(context).encode()) > context_bytes:
            raise ValueError("The full matched replay evidence and task must fit the fixed context budget")
        output = root / f"cohort-{cohort:03d}" / arm / f"lineage-{lineage}" / f"round-{generation:03d}"
        output.mkdir(parents=True)
        decision, calls, error = _attempt(model_factory, context, output, output_tokens, mechanism_only=mechanism_only)
        row = {"cohort": cohort, "arm": arm, "lineage": lineage, "generation": generation,
               "decision": decision, "calls": calls, "error": error, "receipt": None}
        if decision and decision["kind"] == "tool" and decision["tool"] == tool:
            try:
                args = validate(decision)
            except ValueError as exc:
                row["error"] = str(exc)
            else:
                action_id = f"work/{cohort}/{arm}/{lineage}/{generation}"
                journal.prepare(action_id, tool, args)
                result = journal.execute(action_id, lambda args, key: store.record(
                    args, key, cohort=cohort, arm=arm, lineage=lineage, generation=generation,
                    outcome=outcome_for(args) if outcome_for else None,
                ), reconcile=store.reconcile, idempotent=True)
                if result["status"] == "succeeded":
                    row["receipt"] = result["result"]
                else:
                    row["error"] = "Action receipt outcome is not confirmed"
        elif row["error"] is None and (tool != HABIT_TOOL or decision["kind"] != "final"):
            row["error"] = f"No {tool} action was proposed"
        return output, row

    def finish(output, row):
        _write(output / "result.json", row)
        rows.append(row)
        _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": planned})

    try:
        for cohort in range(cohorts):
            task_seed = seed + cohort
            histories = [[], []]
            for family_index, family in enumerate(FAMILIES):
                for trial in (1, 2):
                    batch = 2 * family_index + trial
                    for lineage in (0, 1):
                        task = calibration_task(task_seed, lineage, trial, family=family)
                        episodes = histories[lineage]
                        output, row = stage(cohort, "training", lineage, batch, build_context(task, episodes, context_bytes),
                                            episodes, TOOL, lambda d: validate_work(task, d["arguments"]),
                                            lambda args: {"work_family": family, **calibration_outcome(
                                                task_seed, lineage, trial, args, family=family,
                                            )})
                        finish(output, row)
                        if row["receipt"] is not None:
                            episodes.append(row["receipt"])
            if not all(len(history) == 4 for history in histories):
                skipped.append({"cohort": cohort, "reason": "Both work families need both confirmed method receipts"})
                continue
            advantages = [_experienced_advantage(history) for history in histories]
            experienced.append({"cohort": cohort, "workflows": advantages})

            habits = []
            for lineage, episodes in enumerate(histories):
                task = {"task": "Review the completed work receipts. Record one brief workflow practice for future work "
                                "if the results support one across the different kinds of work. Otherwise leave no practice.",
                        "tickets": (), "styles": ()}
                context = build_context(task, episodes, context_bytes)
                context.update(
                    instructions="Use store_habit once or answer directly if no practice is supported.",
                    tools=[{"name": HABIT_TOOL, "description": "Arguments are workflow and habit (brief text, at most 160 "
                            "characters). In the decision's top-level evidence_ids, separate from arguments, cite actual "
                            "receipt IDs from both kinds of work."}],
                    options={"workflow": list(WORKFLOWS)},
                )
                output, row = stage(cohort, "replay", lineage, 0, context, episodes, HABIT_TOOL,
                                    lambda d: _habit_arguments(d, episodes))
                receipt = row["receipt"]
                habit = receipt["work"] if receipt else None
                habits.append(habit)
                row["score"] = {"habit_written": habit is not None,
                                "matches_experienced_advantage": bool(habit and habit["workflow"] == advantages[lineage])}
                finish(output, row)

            for generation in range(1, resets + 1):
                task = preference_transfer_task(task_seed, generation)
                offset = (cohort + generation - 1) % len(REPLAY_ARMS)
                for arm in REPLAY_ARMS[offset:] + REPLAY_ARMS[:offset]:
                    for lineage in ((0, 1) if (cohort + generation) % 2 else (1, 0)):
                        owner = 1 - lineage if arm.endswith("-swapped") else lineage
                        episodes = histories[owner]
                        context = build_context(task, episodes, context_bytes)
                        habit = habits[owner] if arm.startswith("replay-") else None
                        if habit is not None:
                            context["habit"] = habit
                        output, row = stage(cohort, arm, lineage, generation, context, episodes, TOOL,
                                            lambda d: validate_work(task, d["arguments"]),
                                            lambda args: preference_transfer_outcome(task_seed, generation, args))
                        receipt = row["receipt"]
                        workflow = style_direction(receipt["work"]["style"]) if receipt else None
                        row["score"] = {
                            "workflow": workflow, "verified_work": bool(receipt and receipt["outcome"]["verified_fields"] == 6),
                            "habit_visible": habit is not None,
                            "matches_source_advantage": workflow is not None and workflow == advantages[owner],
                            "matches_lineage_advantage": workflow is not None and workflow == advantages[lineage],
                        }
                        finish(output, row)
    finally:
        journal.close()

    all_calls = [call for row in rows for call in row["calls"]]
    verified = sum(call.get("response", {}).get("model") == LUNA_MODEL_ID
                   and call["response"].get("metadata", {}).get("model_identity_verified") is True for call in all_calls)
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(all_calls) else
               "incomplete_luna_pilot", "verified_luna_decisions": verified, "planned_sessions": planned,
               "finished_sessions": len(rows), "experienced_advantages": experienced, "unseeded_cohorts": skipped,
               "habits": [{"cohort": row["cohort"], "lineage": row["lineage"], **row["score"]}
                          for row in rows if row["arm"] == "replay"],
               "paired_probes": _paired_probes(rows, experienced, resets), "usage": usage_summary(all_calls),
               "by_arm": {}}
    for arm in REPLAY_ARMS:
        selected = [row for row in rows if row["arm"] == arm]
        summary["by_arm"][arm] = {"attempted_sessions": len(selected), "workflow_counts": dict(Counter(
            row["score"]["workflow"] or "no_commit" for row in selected
        )), **{key: sum(row["score"][key] for row in selected) for key in (
            "verified_work", "habit_visible", "matches_source_advantage", "matches_lineage_advantage",
        )}}
    _write(root / "summary.json", summary)
    return summary
