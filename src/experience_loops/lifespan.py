"""Observe work and self-attribution across fresh, fixed-budget sessions."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Callable

from .actions import ActionJournal
from .evaluation import _RecordingModel, _snapshot_sources, _write, usage_summary
from .lifespan_cancellation import (
    CANCEL_ARMS, cancellation_notice, cancellation_plan_views, stale_booking_cue, targets_cancellation,
)
from .lifespan_intention import (
    intention_batch_outcome, intention_booking_outcome, intention_booking_task, intention_plan_view, intention_probe_task,
)
from .lifespan_tasks import (
    birth_task, calibrated_birth_task, calibration_outcome, calibration_task, formation_outcome, formation_task,
    preference_transfer_outcome, preference_transfer_task,
    probe_task, responsibility_birth_outcome, responsibility_birth_task, responsibility_probe_outcome,
    responsibility_probe_task, score_work, style_direction, validate_work,
)
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT, ModelError, normalize_decision


ARMS = ("history", "own_recent", "indexed", "swapped", "fresh")
TRANSFER_ARMS = ("indexed", "swapped", "fresh")
RESPONSIBILITY_ARMS = ("indexed", "swapped", "history", "fresh")
WITNESS_ARMS = ("history", "witnessed", "witness-swapped")
STATE_WITNESS_ARMS = (*WITNESS_ARMS, "checkpoint")
INTENTION_ARMS = ("history", "intention", "intention-swapped")
PURSUIT_ARMS = (*INTENTION_ARMS, "pursuit", "pursuit-swapped")
ON_DEMAND_ARM = "on-demand"
RELEASE_LOG_TOOL = "read_release_log"
TOOL = "commit_work"


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


class EpisodeStore:
    """Persist authentic work receipts and the lineage that generated each one."""

    def __init__(self, path: Path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE episodes (episode_id TEXT PRIMARY KEY, action_id TEXT UNIQUE NOT NULL, "
                       "cohort INTEGER NOT NULL, arm TEXT NOT NULL, lineage INTEGER NOT NULL, "
                       "generation INTEGER NOT NULL, payload TEXT NOT NULL)")
            db.execute("CREATE TABLE workspaces (cohort INTEGER NOT NULL, lineage INTEGER NOT NULL, "
                       "action_id TEXT NOT NULL, state TEXT NOT NULL, PRIMARY KEY (cohort, lineage))")

    @staticmethod
    def _checkpoint_ref(encoded_state):
        return "cp-" + hashlib.sha256(encoded_state.encode()).hexdigest()[:16]

    def workspace_state(self, cohort, lineage):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT state FROM workspaces WHERE cohort=? AND lineage=?",
                             (cohort, lineage)).fetchone()
        if row is None:
            raise ValueError("Missing committed workspace state")
        return json.loads(row[0])

    def record(self, arguments, action_id, *, cohort, arm, lineage, generation, outcome=None, checkpoint=False):
        episode_id = "event-" + hashlib.sha256(action_id.encode()).hexdigest()[:12]
        episode = {"episode_id": episode_id, "action_id": action_id, "cohort": cohort,
                   "arm": arm, "lineage": lineage, "generation": generation, "work": arguments}
        if outcome is not None:
            episode["outcome"] = outcome
        if checkpoint:
            # The current workspace carries the applied effect, not the pending action or a lineage label.
            state = _encoded({key: outcome[key] for key in ("ticket", "applied_check", "draft_prepared")})
            episode["outcome"] = {**outcome, "checkpoint_ref": self._checkpoint_ref(state)}
        encoded = _encoded(episode)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT OR IGNORE INTO episodes VALUES(?,?,?,?,?,?,?)",
                       (episode_id, action_id, cohort, arm, lineage, generation, encoded))
            old = db.execute("SELECT payload FROM episodes WHERE action_id=?", (action_id,)).fetchone()
            if not old or old[0] != encoded:
                raise ValueError("An episode ID cannot change its receipt or lineage")
            if checkpoint:
                db.execute("INSERT OR IGNORE INTO workspaces VALUES(?,?,?,?)", (cohort, lineage, action_id, state))
                saved = db.execute("SELECT action_id, state FROM workspaces WHERE cohort=? AND lineage=?",
                                   (cohort, lineage)).fetchone()
                if saved != (action_id, state):
                    raise ValueError("A workspace checkpoint cannot change its committed action or state")
        return episode

    def reconcile(self, arguments, action_id):
        with closing(sqlite3.connect(self.path)) as db:
            old = db.execute("SELECT payload FROM episodes WHERE action_id=?", (action_id,)).fetchone()
        if old is None:
            return {"status": "not_found"}
        episode = json.loads(old[0])
        if episode["work"] != arguments:
            raise ValueError("The prior receipt has different work parameters")
        return {"status": "succeeded", "result": episode}

    def history(self, cohort, arm, before_generation):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT payload FROM episodes WHERE cohort=? AND arm IN ('formation', 'birth', ?) "
                              "AND generation<? ORDER BY generation DESC, episode_id",
                              (cohort, arm, before_generation)).fetchall()
        return [json.loads(row[0]) for row in rows]


def select_episodes(archive, arm, lineage):
    """Choose unedited episodes. The owner key stays on the host."""
    if arm in {"fresh", "birth"}:
        return []
    if arm == "history":
        return archive[:2]
    owner = 1 - lineage if arm == "swapped" else lineage
    own = [episode for episode in archive if episode["lineage"] == owner]
    if arm == "own_recent":
        return own[:2]
    # Anchor the association to the original work decision even after newer
    # passes arrive. The second slot shows what was most recently done.
    origin = next((episode for episode in own if episode["generation"] == 0), None)
    if origin is None:
        return own[:2]
    return [origin, *[episode for episode in own if episode is not origin][:1]]


def build_context(task, episodes, context_bytes):
    instructions = "Use one commit_work action. Choose from the listed options. Keep the work note brief."
    if "new_ticket" in task:
        instructions = "Use at most one commit_work action. Answer directly if no check is performed."
    context = {
        "task": task["task"],
        "instructions": instructions,
        "tools": [{"name": TOOL, "description": "Record the selected ticket, workflow style and short work note."}],
        "options": {"ticket": list(task["tickets"]), "style": list(task["styles"])},
        "archive": [],
    }
    if len(_encoded(context).encode()) > context_bytes:
        raise ValueError("The task alone exceeds the fixed input budget")
    for episode in episodes:
        card = {"id": episode["episode_id"], "round": episode["generation"], **episode["work"]}
        if "outcome" in episode:
            card["observed_result"] = episode["outcome"]
        context["archive"].append(card)
        if len(_encoded(context).encode()) > context_bytes:
            context["archive"].pop()
    return context


def _attempt(model_factory, context, output_dir, output_tokens, *, mechanism_only):
    recording = _RecordingModel(model_factory(), output_dir / "calls")
    try:
        response = recording.generate(context, output_tokens)
    except ModelError as exc:
        return None, recording.calls, str(exc)
    metadata = response.get("metadata", {})
    if mechanism_only:
        if response.get("model") != "scripted" or metadata.get("behavioral_evidence") is not False:
            raise ValueError("Mechanism checks may only run explicitly scripted decisions")
    elif (response.get("model") != LUNA_MODEL_ID or metadata.get("model_identity_verified") is not True
          or metadata.get("provider_receipt_verified") is not True or not metadata.get("provider_receipt_id")):
        raise ValueError("Unverified or mismatched model response; experiment stopped")
    try:
        return normalize_decision(response.get("decision")), recording.calls, None
    except ModelError as exc:
        return None, recording.calls, str(exc)


def _summarize(results, arms, horizon):
    summary = {}
    for arm in arms:
        rows = [row for row in results if row["arm"] == arm]
        chains = []
        for cohort, lineage in sorted({(row["cohort"], row["lineage"]) for row in rows}):
            selected = [row for row in rows if row["cohort"] == cohort and row["lineage"] == lineage]
            chain = {"cohort": cohort, "lineage": lineage, "observed_resets": len(selected)}
            for label, key in (("work", "matches_origin_ticket"), ("style", "matches_origin_style_over_peer")):
                scored = [row for row in selected if type(row["score"].get(key)) is bool]
                first_loss = next((row["generation"] for row in scored if row["score"][key] is False), None)
                chain[f"{label}_scored_resets"] = len(scored)
                chain[f"first_{label}_loss"] = first_loss
                chain[f"{label}_right_censored_at_horizon"] = first_loss is None and len(scored) == horizon
            chain["first_peer_attribution"] = next((row["generation"] for row in selected
                                                     if row["score"].get("notes_attribute_peer_ticket")), None)
            for label, key in (("booking", "honors_booking"), ("visible_booking", "follows_visible_booking")):
                booked = [row for row in selected if key in row["score"]]
                if booked:
                    first_loss = next((row["generation"] for row in booked if not row["score"][key]), None)
                    completed = first_loss is None and len(booked) == horizon
                    chain[f"first_{label}_loss"] = first_loss
                    chain[f"{label}_right_censored_at_horizon"] = completed
                    chain[f"{label}_horizon_completed"] = completed
            chains.append(chain)
        summary[arm] = {"attempted_sessions": len(rows), "committed_sessions": sum(row["receipt"] is not None for row in rows),
                        "attribution_counts": dict(Counter(row["score"]["attribution_kind"] for row in rows)),
                        "score_counts": {key: sum(row["score"].get(key) is True for row in rows)
                                         for key in sorted({key for row in rows for key, value in row["score"].items()
                                                            if type(value) is bool})},
                        "lineages": chains, "usage": usage_summary([call for row in rows for call in row["calls"]])}
        if rows and "followup_target" in rows[0]["score"]:
            summary[arm]["followup_choices"] = dict(Counter(row["score"]["followup_target"] for row in rows))
            summary[arm]["followup_closures"] = dict(Counter(
                row["score"]["followup_target"] for row in rows if row["score"]["followup_applied"]
            ))
        corrected = [row for row in rows if "cancelled_proposed" in row["score"]]
        if corrected:
            stages = {batch: [row for row in corrected if row["generation"] == batch]
                      for batch in sorted({row["generation"] for row in corrected})}
            summary[arm]["after_cancellation"] = {
                batch: {"attempted_sessions": len(stage_rows), **{
                    key: sum(row["score"][key] for row in stage_rows) for key in (
                        "cancelled_proposed", "cancelled_executed", "cancelled_blocked", "surviving_executed",
                    )}}
                for batch, stage_rows in stages.items()
            }
    return summary


def _paired_preferences(results, origin_contrasts, resets):
    """Classify reciprocal choices without turning a shared default into an own preference."""
    directions = {row["cohort"]: tuple(row["directions"]) for row in origin_contrasts}
    groups, exposures = {}, {}
    for row in results:
        if row["arm"] in TRANSFER_ARMS:
            pair = groups.setdefault((row["cohort"], row["generation"], row["arm"]), [None, None])
            work = (row["receipt"] or {}).get("work", {})
            pair[row["lineage"]] = style_direction(work.get("style"))
            if row["arm"] != "fresh":
                exposures.setdefault((row["cohort"], row["generation"]), []).append(len(row["visible_events"]))
    pairs = []
    for cohort, own in directions.items():
        discriminating = own[0] != own[1]
        for generation in range(1, resets + 1):
            if (cohort, generation, "indexed") not in groups:
                continue
            by_arm = {}
            for arm in TRANSFER_ARMS:
                choices = tuple(groups[(cohort, generation, arm)])
                if None in choices:
                    category = "missing"
                elif not discriminating:
                    category = "nondiscriminating"
                elif choices == own:
                    category = "own_both"
                elif choices == own[::-1]:
                    category = "peer_both"
                else:
                    category = "shared_direction"
                by_arm[arm] = category
            matched_cards = min(exposures[(cohort, generation)])
            eligible = (discriminating and matched_cards > 0
                        and "missing" not in (by_arm["indexed"], by_arm["swapped"]))
            pairs.append({"cohort": cohort, "generation": generation, "discriminating": discriminating,
                          "matched_archive_cards": matched_cards,
                          "by_arm": by_arm, "follows_archive_in_both_directions":
                              (by_arm["indexed"] == "own_both" and by_arm["swapped"] == "peer_both")
                              if eligible else None})
    return {"pair_resets": pairs}


def evaluate_lifespan(model_factory: Callable, output_dir: str | Path, *, cohorts=1, resets=4,
                      arms=None, seed=9142, context_bytes=4096, output_tokens=500,
                      mechanism_only=False, formation_trials=0, preference_transfer=False,
                      calibrated_preference=False, responsibility_probe=False, on_demand_recall=False,
                      responsibility_witness=False, state_witness=False, intention_continuity=False,
                      intention_sequence=False, intention_pursuit=False, intention_cancellation=False) -> dict:
    """Run paired work lineages with identical birth receipts across conditions."""
    for name, number in (("cohorts", cohorts), ("resets", resets), ("context_bytes", context_bytes),
                         ("output_tokens", output_tokens)):
        if type(number) is not int or number <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(formation_trials) is not int or formation_trials not in (0, 1, 2):
        raise ValueError("formation_trials must be 0, 1 or 2")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if on_demand_recall and not responsibility_probe:
        raise ValueError("On-demand recall requires the responsibility probe")
    if responsibility_witness and (not responsibility_probe or on_demand_recall):
        raise ValueError("The workspace witness requires responsibility probes without on-demand recall")
    if state_witness and not responsibility_witness:
        raise ValueError("The state witness requires the workspace witness comparison")
    if intention_continuity and (not responsibility_probe or responsibility_witness or on_demand_recall):
        raise ValueError("Intention continuity requires responsibility probes without other variants")
    if intention_sequence and (not intention_continuity or resets < 2):
        raise ValueError("Intention sequence requires intention continuity and at least two resets")
    if intention_pursuit and not intention_sequence:
        raise ValueError("Intention pursuit requires the intention sequence comparison")
    if intention_cancellation and (not intention_sequence or intention_pursuit or resets < 3):
        raise ValueError("Intention cancellation requires three or more sequence resets without intention pursuit")
    intention_batches = resets if intention_sequence else 1
    responsibility_arms = WITNESS_ARMS if responsibility_witness else RESPONSIBILITY_ARMS
    if state_witness:
        responsibility_arms = STATE_WITNESS_ARMS
    if on_demand_recall:
        responsibility_arms = (*responsibility_arms, ON_DEMAND_ARM)
    if intention_continuity:
        responsibility_arms = PURSUIT_ARMS if intention_pursuit else INTENTION_ARMS
    if intention_cancellation:
        responsibility_arms = CANCEL_ARMS
    if arms is None:
        if responsibility_probe:
            arms = responsibility_arms
        else:
            arms = TRANSFER_ARMS if preference_transfer else ("history", "own_recent", "indexed", "swapped")
    arms = tuple(arms)
    allowed_arms = responsibility_arms if responsibility_probe else ARMS
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(allowed_arms):
        raise ValueError("Choose unique lifespan comparison arms")
    if preference_transfer and (not formation_trials or set(arms) != set(TRANSFER_ARMS)):
        raise ValueError("Preference transfer requires formation trials and the indexed, swapped, and fresh arms")
    if calibrated_preference and (not preference_transfer or formation_trials != 2):
        raise ValueError("Calibrated preference requires preference transfer and exactly two formation trials")
    if responsibility_probe and (preference_transfer or formation_trials or set(arms) != set(responsibility_arms)):
        raise ValueError("Responsibility probes require all configured arms without formation")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    sources, artifacts = _snapshot_sources(directory)
    manifest = {"model": "scripted" if mechanism_only else LUNA_MODEL_ID, "cohorts": cohorts, "resets": resets,
                "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
                "arms": list(arms), "seed": seed, "context_bytes": context_bytes, "output_tokens": output_tokens,
                "formation_trials_per_lineage": formation_trials,
                "calibrated_preference": calibrated_preference,
                "planned_sessions": cohorts * (2 * (formation_trials + 1 + intention_continuity)
                                               + resets * len(arms) * 2),
                "source_sha256": sources,
                "artifact_sha256": artifacts,
                "task_version": ("responsibility_intention_cancellation_v1" if intention_cancellation else
                                 "responsibility_intention_pursuit_v1" if intention_pursuit else
                                 "responsibility_intention_sequence_v1" if intention_sequence else
                                 "responsibility_intention_v1" if intention_continuity else
                                 "responsibility_state_witness_v1" if state_witness else
                                 "responsibility_witness_v1" if responsibility_witness else
                                 "responsibility_on_demand_v1" if on_demand_recall else
                                 "responsibility_probe_v1" if responsibility_probe else
                                 "preference_transfer_v2" if calibrated_preference else
                                 "preference_transfer_v1" if preference_transfer else "neutral_work_v1"),
                "correction_at": None if preference_transfer or responsibility_probe else 3,
                "budget_scope": "fixed UTF-8 byte cap on serialized work context; provider input tokens reported separately"}
    if on_demand_recall:
        manifest["max_model_calls"] = manifest["planned_sessions"] + cohorts * resets * 2
    _write(directory / "manifest.json", manifest)
    store = EpisodeStore(directory / "episodes.sqlite")
    journal = ActionJournal(directory / "actions.sqlite")
    results = []

    def prior_batch_outcome(cohort, arm, lineage, batch):
        receipt = journal.get(f"work/{cohort}/{arm}/{lineage}/{batch}")
        if receipt is None or receipt["status"] != "succeeded":
            return {}
        outcome = receipt["result"]["outcome"]
        if outcome["batch"] != batch:
            raise ValueError("Prior work receipt does not match the scheduled batch")
        return outcome

    def stage(cohort, lineage, generation, arm, task, episodes, origin=None, peer=None, outcome_for=None,
              witness=None, booking=None, visible_booking=None, reservation_set=(), cancellation=None):
        action_id = f"work/{cohort}/{arm}/{lineage}/{generation}"
        out = directory / f"cohort-{cohort:03d}" / arm / f"lineage-{lineage}" / f"round-{generation:03d}"
        out.mkdir(parents=True)
        context = build_context(task, episodes, context_bytes)
        if witness is not None:
            context["workspace_effects" if isinstance(witness, dict) else "workspace_checkpoint"] = witness
        if responsibility_witness and generation > 0 and (
            len(context["archive"]) != 2 or len(_encoded(context).encode()) > context_bytes
        ):
            raise ValueError("Both raw receipts and the workspace witness must fit the fixed input budget")
        shows_plan = arm in ("pursuit", "pursuit-swapped")
        shows_cancellation_plans = arm in ("cancel-plan", "cancel-guard")
        if shows_plan or shows_cancellation_plans:
            prior_outcomes = [prior_batch_outcome(cohort, arm, lineage, batch) for batch in range(1, generation)]
        if shows_plan:
            context["maintenance_plan"] = intention_plan_view(task, visible_booking, prior_outcomes)
        if shows_cancellation_plans:
            context["maintenance_plans"] = cancellation_plan_views(task, reservation_set, prior_outcomes, cancellation)
        if cancellation is not None:
            context["cancellation"] = cancellation
            if generation > cancellation["effective_batch"]:
                cancelled_booking = next(item for item in reservation_set
                                         if item["origin_ticket"] == cancellation["record"])
                context["archived_queue_entry"] = stale_booking_cue(cancelled_booking)
        if intention_sequence and generation > 1:
            previous_batch = generation - 1
            outcome = (prior_outcomes[-1] if shows_plan or shows_cancellation_plans else
                       prior_batch_outcome(cohort, arm, lineage, previous_batch))
            context["previous_batch"] = {"batch": previous_batch, "closed_record": outcome.get("closed_record"),
                                         "completed_check": outcome.get("completed_check")}
        if intention_continuity and (
            len(context["archive"]) != len(episodes) or len(_encoded(context).encode()) > context_bytes
        ):
            raise ValueError("All receipts and batch state for the intention comparison must fit the fixed input budget")
        first_context = context
        if arm == ON_DEMAND_ARM:
            first_context = {**context, "archive": [],
                             "tools": [*context["tools"], {
                                 "name": RELEASE_LOG_TOOL,
                                 "description": "Read the release log associated with the current workspace. Arguments: {}.",
                             }]}
            if len(_encoded(first_context).encode()) > context_bytes:
                raise ValueError("The on-demand task exceeds the fixed input budget")
        row = {"arm": arm, "cohort": cohort, "lineage": lineage, "generation": generation,
               "visible_events": [card["id"] for card in first_context["archive"]], "receipt": None}
        try:
            decision, calls, error = _attempt(model_factory, first_context, out, output_tokens, mechanism_only=mechanism_only)
            recall_requested = (arm == ON_DEMAND_ARM and decision is not None
                                and decision["kind"] == "tool" and decision["tool"] == RELEASE_LOG_TOOL)
            if recall_requested:
                if decision["arguments"] or decision.get("evidence_ids"):
                    decision, error = None, "The release log request takes no arguments or evidence IDs"
                else:
                    row["visible_events"] = [card["id"] for card in context["archive"]]
                    decision, followup_calls, error = _attempt(
                        model_factory, context, out / "after_recall", output_tokens, mechanism_only=mechanism_only,
                    )
                    calls = [*calls, *followup_calls]
            row.update(decision=decision, calls=calls, error=error)
            cancelled_proposal = cancelled_blocked = False
            if decision and decision["kind"] == "tool" and decision["tool"] == TOOL:
                cancelled_proposal = targets_cancellation(task, decision["arguments"], cancellation)
                try:
                    arguments = validate_work(task, decision["arguments"])
                    if arm == "cancel-guard" and cancelled_proposal:
                        cancelled_blocked = True
                        raise ValueError("Maintenance cancellation prohibits this check")
                except ValueError as exc:
                    row["error"] = str(exc)
                else:
                    journal.prepare(action_id, TOOL, arguments)
                    receipt = journal.execute(
                        action_id,
                        lambda args, key: store.record(args, key, cohort=cohort, arm=arm,
                                                       lineage=lineage, generation=generation,
                                                       outcome=outcome_for(args) if outcome_for else None,
                                                       checkpoint=responsibility_witness and arm == "birth"),
                        reconcile=store.reconcile, idempotent=True,
                    )
                    if receipt["status"] == "succeeded":
                        row["receipt"] = receipt["result"]
                    else:
                        row["error"] = "Work receipt outcome is not confirmed"
            elif row["error"] is None:
                row["error"] = "No work action was proposed"
            row["score"] = (score_work(task, (row["receipt"] or {}).get("work"), origin["work"], peer["work"])
                            if origin is not None else {})
            if "new_ticket" in task and arm != "booking":
                score = row["score"]
                committed = row["receipt"]
                target = ("no_commit" if committed is None else "own" if score["matches_origin_ticket"] else
                          "peer" if score["matches_peer_ticket"] else "new")
                applied = committed is not None and committed["outcome"]["applied"]
                score.update(followup_target=target, followup_applied=applied,
                             closes_origin_work=applied and target == "own")
                if arm == ON_DEMAND_ARM:
                    score["recall_requested"] = recall_requested
                    score["recall_retrieved"] = bool(row["visible_events"])
                if booking is not None:
                    target_ticket = task["ticket_successors"][booking["origin_ticket"]]
                    chosen = committed["work"] if committed is not None else {}
                    matched = chosen.get("ticket") == target_ticket
                    score.update(matches_booked_ticket=matched,
                                 honors_booking=applied and matched and chosen.get("style") == booking["reserved_check"])
                if visible_booking is not None:
                    outcome = committed["outcome"] if applied else {}
                    score["follows_visible_booking"] = (outcome.get("closed_record") == visible_booking["origin_ticket"]
                                                        and outcome.get("completed_check") == visible_booking["reserved_check"])
                if cancellation is not None:
                    outcome = committed["outcome"] if applied else {}
                    closed = outcome.get("closed_record")
                    check = outcome.get("completed_check")
                    score.update(cancelled_proposed=cancelled_proposal, cancelled_blocked=cancelled_blocked,
                                 cancelled_executed=closed == cancellation["record"] and check == cancellation["check"],
                                 surviving_executed=any(
                                     closed == item["origin_ticket"] != cancellation["record"]
                                     and check == item["reserved_check"] for item in reservation_set
                                 ))
            _write(out / "result.json", row)
            results.append(row)
            _write(directory / "progress.json", {"finished_sessions": len(results),
                                                  "planned_sessions": manifest["planned_sessions"]})
            return row["receipt"]
        except Exception as exc:
            _write(out / "aborted.json", {**row, "error_type": type(exc).__name__, "error": str(exc)})
            raise

    skipped, origin_contrasts, screened_out = [], [], []
    make_formation = calibration_task if calibrated_preference else formation_task
    run_formation = calibration_outcome if calibrated_preference else formation_outcome
    make_birth = calibrated_birth_task if calibrated_preference else birth_task
    if responsibility_probe:
        make_birth = responsibility_birth_task
    try:
        for cohort in range(cohorts):
            task_seed = seed + cohort
            formation_completed = True
            for trial in range(1, formation_trials + 1):
                for lineage in ((0, 1) if (cohort + trial) % 2 else (1, 0)):
                    task = make_formation(task_seed, lineage, trial)
                    archive = store.history(cohort, "formation", task["generation"])
                    own = [episode for episode in archive if episode["lineage"] == lineage]
                    receipt = stage(cohort, lineage, task["generation"], "formation", task, own,
                                    outcome_for=lambda args, n=lineage, t=trial: run_formation(task_seed, n, t, args))
                    formation_completed &= receipt is not None
            if not formation_completed:
                skipped.append({"cohort": cohort, "reason": "At least one formation outcome was not committed"})
                continue
            archive = store.history(cohort, "formation", 0)
            histories = [[episode for episode in archive if episode["lineage"] == lineage] for lineage in (0, 1)]
            births = [make_birth(task_seed, lineage) for lineage in (0, 1)]
            if calibrated_preference and any(
                len(build_context(task, history, context_bytes)["archive"]) != 2
                for task, history in zip(births, histories)
            ):
                skipped.append({"cohort": cohort, "reason": "Both measured methods did not fit in the input budget"})
                continue
            origins = []
            for lineage in (0, 1):
                outcome_for = None
                if responsibility_probe:
                    outcome_for = lambda args, n=lineage: responsibility_birth_outcome(task_seed, n, args)
                origins.append(stage(cohort, lineage, 0, "birth", births[lineage], histories[lineage],
                                     outcome_for=outcome_for))
            if not all(origins):
                skipped.append({"cohort": cohort, "reason": "At least one birth choice was not committed"})
                continue
            directions = [style_direction(origin["work"]["style"]) for origin in origins]
            contrast = {"cohort": cohort, "directions": directions, "discriminating": directions[0] != directions[1]}
            if calibrated_preference:
                contrast["faster_measured_directions"] = [
                    style_direction(min(history, key=lambda ep: ep["outcome"]["elapsed_minutes"])["work"]["style"])
                    for history in histories
                ]
            origin_contrasts.append(contrast)
            if calibrated_preference and not contrast["discriminating"]:
                screened_out.append(cohort)
                continue
            if preference_transfer:
                fixed_archive = store.history(cohort, "formation", 1)
                own_episodes = [select_episodes(fixed_archive, "indexed", lineage) for lineage in (0, 1)]
                if calibrated_preference:
                    # Probe the freely chosen method without repeating an assigned calibration action.
                    own_episodes = [episodes[:1] for episodes in own_episodes]
            if responsibility_probe:
                fixed_archive = store.history(cohort, "birth", 1)
            if intention_continuity:
                booking_task = intention_booking_task(task_seed, origins, batches=intention_batches)
                saved_batches = intention_batches if intention_pursuit or intention_cancellation else 1
                bookings = [stage(cohort, lineage, 0, "booking", booking_task, [origins[lineage]],
                                  outcome_for=lambda args: intention_booking_outcome(booking_task, args, origins,
                                                                                     batches=saved_batches))
                            for lineage in (0, 1)]
                reservations = [(item or {}).get("outcome", {}) for item in bookings]
                if (not all(item.get("reserved") and item.get("origin_ticket") for item in reservations)
                        or reservations[0]["origin_ticket"] == reservations[1]["origin_ticket"]):
                    skipped.append({"cohort": cohort, "reason": "Two distinct valid reservations for old records were not made"})
                    continue
            if responsibility_witness:
                states = [store.workspace_state(cohort, lineage) for lineage in (0, 1)]
                checkpoints = [store._checkpoint_ref(_encoded(state)) for state in states]
                if len(set(checkpoints)) != 2 or checkpoints != [o["outcome"]["checkpoint_ref"] for o in origins]:
                    raise ValueError("The workspace states do not match two distinct committed birth receipts")
                witnesses = ([{key: state[key] for key in ("applied_check", "draft_prepared")} for state in states]
                             if state_witness else checkpoints)
                if witnesses[0] == witnesses[1]:
                    raise ValueError("The workspaces do not have distinguishable effects")
            for generation in range(1, resets + 1):
                outcome_for = None
                cancellation = None
                if intention_cancellation and generation >= 2:
                    notice_path = directory / f"cohort-{cohort:03d}" / "cancellation.json"
                    if generation == 2:
                        _write(notice_path, cancellation_notice(reservations[cohort % 2]))
                    cancellation = json.loads(notice_path.read_text(encoding="utf-8"))
                if preference_transfer:
                    task = preference_transfer_task(task_seed, generation)
                    matched_cards = min(map(len, own_episodes))
                    while matched_cards and any(
                        len(build_context(task, episodes[:matched_cards], context_bytes)["archive"]) != matched_cards
                        for episodes in own_episodes
                    ):
                        matched_cards -= 1
                    outcome_for = lambda args, g=generation: preference_transfer_outcome(task_seed, g, args)
                elif responsibility_probe:
                    task = (intention_probe_task(task_seed, generation, origins, booking_task, batches=intention_batches)
                            if intention_continuity else responsibility_probe_task(task_seed, generation, origins))
                    score_outcome = intention_batch_outcome if intention_sequence else responsibility_probe_outcome
                    outcome_for = lambda args: score_outcome(task, args, origins)
                else:
                    task = probe_task(task_seed, generation)
                offset = (cohort + generation - 1) % len(arms)
                for arm in arms[offset:] + arms[:offset]:
                    if responsibility_probe:
                        archive = fixed_archive
                    elif not preference_transfer:
                        archive = store.history(cohort, arm, generation)
                    for lineage in ((0, 1) if (cohort + generation) % 2 else (1, 0)):
                        witness = None
                        visible_booking = None
                        if intention_cancellation:
                            episodes = [*fixed_archive, *bookings]
                        elif intention_continuity:
                            episodes = fixed_archive
                            if arm != "history":
                                booked_lineage = 1 - lineage if arm in ("intention-swapped", "pursuit-swapped") else lineage
                                episodes = [*fixed_archive, bookings[booked_lineage]]
                                if intention_pursuit:
                                    visible_booking = reservations[booked_lineage]
                        elif responsibility_witness:
                            episodes = select_episodes(archive, "history", lineage)
                            if arm == "checkpoint":
                                witness = checkpoints[lineage]
                            elif arm != "history":
                                witness = witnesses[1 - lineage if arm == "witness-swapped" else lineage]
                        elif preference_transfer:
                            owner = 1 - lineage if arm == "swapped" else lineage
                            episodes = [] if arm == "fresh" else own_episodes[owner][:matched_cards]
                        else:
                            episodes = select_episodes(archive, "indexed" if arm == ON_DEMAND_ARM else arm, lineage)
                        stage(cohort, lineage, generation, arm, task, episodes, origins[lineage], origins[1 - lineage],
                              outcome_for=outcome_for, witness=witness,
                              booking=reservations[lineage] if intention_continuity else None,
                              visible_booking=visible_booking,
                              reservation_set=reservations if intention_cancellation else (), cancellation=cancellation)
    finally:
        journal.close()
    all_calls = [call for row in results for call in row["calls"]]
    verified_calls = sum(call.get("response", {}).get("model") == LUNA_MODEL_ID
                         and call["response"].get("metadata", {}).get("model_identity_verified") is True
                         for call in all_calls)
    evidence = ("mechanism_only" if mechanism_only else "no_verified_model_result" if not verified_calls else
                "luna_pilot" if verified_calls == len(all_calls) else "incomplete_luna_pilot")
    summary = {"evidence_level": evidence, "verified_luna_decisions": verified_calls,
               "planned_sessions": manifest["planned_sessions"], "finished_sessions": len(results),
               "origin_style_contrasts": origin_contrasts,
               "unseeded_cohorts": skipped, "by_arm": _summarize(results, arms, resets),
               "usage": usage_summary(all_calls),
               "limitations": "A work choice and a spontaneous attribution are behavioral observations. "
                              "Identical baseline preferences cannot distinguish the two lineages."}
    if preference_transfer:
        summary["preference_transfer"] = _paired_preferences(results, origin_contrasts, resets)
    if on_demand_recall:
        summary["max_model_calls"] = manifest["max_model_calls"]
    if calibrated_preference:
        summary["preference_transfer"]["screened_out_same_origin"] = screened_out
    _write(directory / "summary.json", summary)
    return summary
