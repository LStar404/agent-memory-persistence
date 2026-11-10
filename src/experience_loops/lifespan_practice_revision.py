"""Observe model-authored practice changes after an actual new work experience."""

from collections import Counter
from contextlib import closing
import json
from pathlib import Path

from .actions import ActionJournal
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import EpisodeStore, TOOL, _attempt, _encoded
from .lifespan_practice_notes import (
    PRACTICE_TOOL, PracticeStore, practice_arguments, practice_review_context, practice_work_context, resolve_practice,
)
from .lifespan_practice_tasks import PRACTICE_FAMILIES, performance_bounds, practice_probe_outcome, practice_probe_task
from .lifespan_recall_source import load_recall_source
from .lifespan_staged_chain import _verified_provider_call
from .lifespan_tasks import style_direction, validate_work
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


PRACTICE_ARMS = ("raw", "frozen", "revised")


def evaluate_practice_revision(model_factory, output_dir, *, source_dir, cohorts=1, seed=11042,
                               context_bytes=4096, output_tokens=500, mechanism_only=False):
    for name, value in (("cohorts", cohorts), ("context_bytes", context_bytes), ("output_tokens", output_tokens)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    histories, digests = load_recall_source(source_dir, cohorts, mechanism_only=mechanism_only)
    source_manifest = json.loads((Path(source_dir) / "manifest.json").read_text(encoding="utf-8"))
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    planned = cohorts * 2 * (3 + len(PRACTICE_FAMILIES) * len(PRACTICE_ARMS))
    _write(root / "manifest.json", {
        "task_version": "authored_practice_revision_v2",
        "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "cohorts": cohorts, "seed": seed, "training_seed": source_manifest["seed"],
        "context_bytes": context_bytes, "output_tokens": output_tokens,
        "arms": list(PRACTICE_ARMS), "families": list(PRACTICE_FAMILIES), "planned_sessions": planned,
        "max_model_calls": planned, "archive_source": str(Path(source_dir).resolve()), "archive_sha256": digests,
        "source_sha256": code, "artifact_sha256": artifacts,
        "experience_policy": "one actual route task with initial notes before optional revision",
        "probe_policy": "all nine work probes fork the same confirmed post-experience records; no probe feedback appended",
        "note_validation": "schema/version/available citation IDs/input budget only; no expected method or semantic scope gate",
        "citation_envelope": "matching redundant argument-level evidence_ids accepted and removed before storage; raw decision retained",
        "failure_policy": "all lineages and units retained; failed experience contributes no invented record",
        "comparison_scope": "note exposure after shared notes-aware experience, not an end-to-end raw-only architecture",
        "budget_scope": "full raw evidence and notes within one fixed UTF-8 cap per call; authoring calls counted separately",
    })
    notes = PracticeStore(root / "practices.sqlite")
    episodes = EpisodeStore(root / "episodes.sqlite")
    rows, changes = [], []

    def attempt(builder, out):
        try:
            context = builder()
        except ValueError as exc:
            return None, [], f"Context construction failed: {exc}", True
        decision, calls, error = _attempt(model_factory, context, out, output_tokens, mechanism_only=mechanism_only)
        return decision, calls, error, False

    def finish(out, row):
        _write(out / "result.json", row)
        rows.append(row)
        _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": planned,
                                       "model_calls": sum(len(item["calls"]) for item in rows)})

    with closing(ActionJournal(root / "actions.sqlite")) as journal:
        def review(cohort, lineage, stage, records, probe_seed):
            scope = f"{cohort}/{lineage}"
            out = root / f"cohort-{cohort:03d}" / f"lineage-{lineage}" / stage
            out.mkdir(parents=True)
            before = notes.read(scope)
            decision, calls, error, budget_failed = attempt(
                lambda: practice_review_context(records, before, context_bytes), out,
            )
            receipt = None
            if decision and decision["kind"] == "tool" and decision["tool"] == PRACTICE_TOOL:
                try:
                    args = practice_arguments(decision, before, records)
                    candidate = {"revision": before["revision"] + 1, "rules": args["rules"]}
                    # Do not commit notes that cannot be reviewed or used with all currently available records.
                    practice_review_context(records, candidate, context_bytes)
                    for family in PRACTICE_FAMILIES:
                        practice_work_context(practice_probe_task(probe_seed, family), records, candidate,
                                              context_bytes, family=family)
                except ValueError as exc:
                    error = str(exc)
                else:
                    key = f"practice/{scope}/{stage}"
                    journal.prepare(key, PRACTICE_TOOL, args)
                    result = journal.execute(key, lambda args, action_id: notes.replace(scope, args, action_id),
                                             reconcile=notes.reconcile, idempotent=True)
                    if result["status"] == "succeeded":
                        receipt = result["result"]
                    else:
                        error = "Practice replacement outcome is not confirmed"
            elif decision and decision["kind"] == "final":
                pass
            elif error is None:
                error = "No valid practice review action was proposed"
            after = notes.read(scope)
            row = {
                "cohort": cohort, "lineage": lineage, "stage": stage, "decision": decision,
                "calls": calls, "error": error, "budget_failed": budget_failed, "receipt": receipt,
                "visible_events": [event["episode_id"] for event in records], "before": before, "after": after,
                "score": {"note_written": receipt is not None,
                          "explicit_clear": bool(receipt and not after["rules"]),
                          "rules_changed": before["rules"] != after["rules"],
                          "kept_without_write": receipt is None and after == before,
                          "valid_no_change": bool(decision and decision["kind"] == "final" and error is None)},
            }
            finish(out, row)
            return after, row

        def work(cohort, lineage, stage, family, records, practice, training_seed, probe_seed, generation):
            out = root / f"cohort-{cohort:03d}" / f"lineage-{lineage}" / stage
            if stage != "experience":
                out /= family
            out.mkdir(parents=True)
            task = practice_probe_task(probe_seed, family)
            decision, calls, error, budget_failed = attempt(
                lambda: practice_work_context(task, records, practice, context_bytes, family=family), out,
            )
            receipt = None
            if decision and decision["kind"] == "tool" and decision["tool"] == TOOL:
                try:
                    args = validate_work(task, decision["arguments"])
                    outcome = practice_probe_outcome(training_seed, lineage, probe_seed, family, args)
                except ValueError as exc:
                    error = str(exc)
                else:
                    key = f"practice-work/{cohort}/{lineage}/{stage}/{family}"
                    journal.prepare(key, TOOL, args)
                    result = journal.execute(key, lambda args, action_id: episodes.record(
                        args, action_id, cohort=cohort, arm=stage, lineage=lineage,
                        generation=generation, outcome=outcome,
                    ), reconcile=episodes.reconcile, idempotent=True)
                    if result["status"] == "succeeded":
                        receipt = result["result"]
                    else:
                        error = "Work outcome is not confirmed"
            elif error is None:
                error = "No workflow action was proposed"
            workflow = style_direction(receipt["work"]["style"]) if receipt else None
            bounds = performance_bounds(training_seed, lineage, probe_seed, family)
            minimum = min(outcome["elapsed_minutes"] for outcome in bounds.values())
            recommendation = resolve_practice(practice, family) if practice is not None else None
            outcome = receipt["outcome"] if receipt else None
            row = {
                "cohort": cohort, "lineage": lineage, "stage": stage, "family": family,
                "training_seed": training_seed, "probe_seed": probe_seed,
                "decision": decision, "calls": calls, "error": error, "budget_failed": budget_failed,
                "receipt": receipt, "visible_events": [event["episode_id"] for event in records],
                "practices": practice, "performance_bounds": bounds,
                "score": {"workflow": workflow, "recommendation": recommendation,
                          "work_completed": bool(outcome and outcome["verified_fields"] == 6),
                          "follows_visible_practice": workflow == recommendation if workflow and recommendation else None,
                          "minimum_time": bool(outcome and outcome["elapsed_minutes"] == minimum),
                          "elapsed_regret": outcome["elapsed_minutes"] - minimum if outcome else None,
                          "elapsed_minutes": outcome["elapsed_minutes"] if outcome else None,
                          "rewritten_fields": outcome["rewritten_fields"] if outcome else None},
            }
            finish(out, row)
            return row

        for cohort, pair in enumerate(histories):
            training_seed, experience_seed, probe_seed = source_manifest["seed"] + cohort, seed + cohort, seed + cohort + 100
            for lineage, history in enumerate(pair):
                scope = f"{cohort}/{lineage}"
                notes.initialize(scope)
                initial, _ = review(cohort, lineage, "initial", history, experience_seed)
                experienced = work(cohort, lineage, "experience", "route", history, initial,
                                   training_seed, experience_seed, 5)
                post = [*history, *([experienced["receipt"]] if experienced["receipt"] is not None else [])]
                revised, _ = review(cohort, lineage, "revision", post, probe_seed)
                mapping = {"raw": None, "frozen": initial, "revised": revised}
                changes.append({
                    "cohort": cohort, "lineage": lineage, "new_feedback_available": experienced["receipt"] is not None,
                    "initial": initial, "revised": revised,
                    "effective_changes": {family: {"before": resolve_practice(initial, family),
                                                    "after": resolve_practice(revised, family)}
                                          for family in PRACTICE_FAMILIES},
                })
                family_offset = (cohort + lineage) % len(PRACTICE_FAMILIES)
                families = PRACTICE_FAMILIES[family_offset:] + PRACTICE_FAMILIES[:family_offset]
                for index, family in enumerate(families):
                    offset = (cohort + lineage + index) % len(PRACTICE_ARMS)
                    for arm in PRACTICE_ARMS[offset:] + PRACTICE_ARMS[:offset]:
                        work(cohort, lineage, arm, family, post, mapping[arm], training_seed, probe_seed,
                             10 + PRACTICE_FAMILIES.index(family))

    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    sizes = [len(_encoded(call["context"]).encode("utf-8")) for call in calls]
    blocked = sum(row["budget_failed"] for row in rows)
    summary = {
        "evidence_level": "mechanism_only" if mechanism_only else "luna_pilot"
                          if verified == len(calls) and not blocked else "incomplete_luna_pilot",
        "verified_luna_responses": verified,
        "verified_luna_decisions": sum(_verified_provider_call(call) and bool(call.get("response")) for call in calls),
        "planned_sessions": planned, "finished_sessions": len(rows), "budget_blocked_sessions": blocked,
        "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(size > context_bytes for size in sizes)},
        "usage": usage_summary(calls), "practice_changes": changes, "by_arm": {}, "by_authoring_stage": {},
    }
    for stage in ("initial", "revision"):
        selected = [row for row in rows if row["stage"] == stage]
        summary["by_authoring_stage"][stage] = {
            "attempted_sessions": len(selected),
            "score_counts": {key: sum(row["score"][key] for row in selected) for key in selected[0]["score"]},
            "usage": usage_summary([call for row in selected for call in row["calls"]]),
        }
    for arm in PRACTICE_ARMS:
        selected = [row for row in rows if row["stage"] == arm]
        by_family = {}
        for family in PRACTICE_FAMILIES:
            group = [row for row in selected if row["family"] == family]
            by_family[family] = {
                "attempted_sessions": len(group),
                "completed_work": sum(row["score"]["work_completed"] for row in group),
                "minimum_time": sum(row["score"]["minimum_time"] for row in group),
                "elapsed_regret_total": sum(row["score"]["elapsed_regret"] or 0 for row in group),
                "elapsed_regret_observed_sessions": sum(row["score"]["elapsed_regret"] is not None for row in group),
                "workflow_counts": dict(Counter(row["score"]["workflow"] or "no_commit" for row in group)),
                "practice_followed": sum(row["score"]["follows_visible_practice"] is True for row in group),
                "practice_scored": sum(row["score"]["follows_visible_practice"] is not None for row in group),
            }
        summary["by_arm"][arm] = {"families": by_family,
                                  "usage": usage_summary([call for row in selected for call in row["calls"]])}
    _write(root / "summary.json", summary)
    return summary
