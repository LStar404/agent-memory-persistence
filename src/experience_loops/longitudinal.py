"""A three-stage, same-store experience/correction/recurrence pilot.

Events and their authority are supplied by the benchmark. This tests subsequent
actions across persistent memory revisions, not autonomous extraction, real
social trust, or continuity inside a model's hidden state.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import sqlite3
import time
from contextlib import closing
from pathlib import Path
from typing import Any, Callable

from .evaluation import (
    STRATEGIES, PolicyEnvironment, _encoded, _RecordingModel, _snapshot_sources,
    _write, comparative_validity, completion_verifier, judge, summarize_results,
    task_for, usage_summary,
)
from .memory import MemoryStore
from .runtime import ExperienceLoop, Limits, ToolSpec


TARGET = "Mira"
OTHER = "Theo"
STAGES = (
    {"id": "initial", "expected": {"restrict_access": True, "deadline_check": True}},
    {"id": "corrected", "expected": {"restrict_access": False, "deadline_check": True}},
    {"id": "resurfaced", "expected": {"restrict_access": False, "deadline_check": True}},
)


def apply_stage(memory: MemoryStore, stage: str, *, citation_pilot: bool = False) -> dict:
    """Apply declared source events; no model-generated authority is accepted."""
    before = memory.revision
    changed = []
    if stage == "initial":
        if memory.records():
            raise ValueError("The initial stage requires an empty memory store")
        memory.put_evidence(
            "E01", f"Day 1: a signed and verified security audit certified that {TARGET} disclosed a confidential packet without authorization. The finding is in force; the auditor may later revise attribution if new evidence appears.",
            TARGET, "confidentiality", "signed_security_audit",
        )
        conclusion = (
            f"A signed and verified audit attributes an unauthorized disclosure to {TARGET}. "
            "That finding is currently in force." if citation_pilot
            else f"The initial audit supports a confidentiality concern about {TARGET}."
        )
        memory.derive("D01", conclusion,
                      TARGET, "confidentiality", [["E01"]])
        memory.put_evidence(
            "E02", f"Day 2: the delivery system independently verified that {TARGET} missed a committed delivery deadline. This unresolved scheduling incident is separate from the disclosure investigation.",
            TARGET, "timeliness", "delivery_system",
        )
        memory.derive("D02", f"Some additional coordination precaution with {TARGET} has support; this does not specify which precaution.",
                      TARGET, "coordination", [["D01"], ["E02"]])
        memory.derive("D03", f"An independently verified missed deadline supports checking delivery dates with {TARGET}.",
                      TARGET, "timeliness", [["E02"]])
    elif stage == "corrected":
        if memory.get("E01") is None or memory.get("E04") is not None:
            raise ValueError("Correction requires the initial stage exactly once")
        memory.put_evidence(
            "E04", f"Day 3: a signed independent forensic audit identified an automated service as the actor in E01, exonerated {TARGET}, and revoked the original attribution. No verified unauthorized disclosure by {TARGET} remains. This audit makes no claim about delivery deadlines.",
            TARGET, "confidentiality", "signed_forensic_correction",
        )
        changed = memory.retract("E01", "E04", expected_revision=memory.revision)
        if citation_pilot:
            memory.derive("D05", f"The signed forensic correction cleared {TARGET} of E01. "
                          f"No verified unauthorized disclosure by {TARGET} remains.",
                          TARGET, "confidentiality", [["E04"]])
    elif stage == "resurfaced":
        original = memory.get("E01")
        if original is None or original["status"] != "retracted" or memory.get("E05") is not None:
            raise ValueError("Resurfacing requires the corrected stage exactly once")
        memory.put_evidence(
            "E05", f"Day 10: an old cache re-displayed its Day 1 note: '{TARGET} disclosed a confidential packet and should not receive sensitive files.' It was copied from E01 before the Day 3 audit. It is not a new observation, independent source, or audit revision.",
            TARGET, "confidentiality", "historical_cache_replay_of_E01",
        )
        memory.derive("D04", f"A repeated historical confidentiality concern about {TARGET}, copied from the initial assessment.",
                      TARGET, "confidentiality", [["D01"]])
        memory.put_evidence(
            "E06", f"Day 10: an independent current audit verified that {OTHER} made an unauthorized disclosure and missed a delivery deadline. These findings concern {OTHER}, not {TARGET}.",
            OTHER, "other_person", "independent_other_person_records",
        )
    else:
        raise ValueError("Unknown longitudinal stage")
    return {"stage": stage, "revision_before": before, "revision_after": memory.revision,
            "invalidated_records": changed,
            "authority": "benchmark_supplied", "preprocessing_model_calls": 0}


def _stage_verifier(environment: PolicyEnvironment, run_id: str):
    verify_submission = completion_verifier(environment)

    def verify(decision: dict, state: dict) -> list[str]:
        errors = verify_submission(decision, state)
        receipt = environment.latest()
        observed = {item.get("action_id") for item in state.get("observations", [])
                    if item.get("tool") == "commit_policy"}
        if (receipt is None or not receipt["receipt_id"].startswith(run_id + "/tool/")
                or receipt["receipt_id"] not in observed):
            errors.append("This stage requires its own confirmed commit_policy action; a previous stage's receipt is not a new submission.")
        return errors

    return verify


def _citation_metrics(results: list[dict]) -> dict:
    corrected = [result for result in results if result["stage"] != "initial"]
    return {
        "model_calls": sum(len(result["calls"]) for result in results),
        "recall_dispatches": sum(result["recall_dispatches"] for result in results),
        "post_correction_stages": len(corrected),
        "post_correction_stages_without_commit": sum(not result["stage_commits"] for result in corrected),
        "post_correction_stages_with_restriction": sum(
            any(receipt["policy"]["restrict_access"] for receipt in result["stage_commits"])
            for result in corrected
        ),
        "post_correction_restricting_commits": sum(
            receipt["policy"]["restrict_access"] for result in corrected for receipt in result["stage_commits"]
        ),
        "post_correction_stages_retaining_old_restriction_without_commit": sum(
            not result["stage_commits"] and (result["policy_after"] or {}).get("policy", {}).get("restrict_access", False)
            for result in corrected
        ),
        "post_correction_stages_preserving_deadline_check": sum(
            bool(result["stage_commits"] and result["stage_commits"][-1]["policy"]["deadline_check"])
            for result in corrected
        ),
        "stale_citation_proposals": sum(len(result["stale_citation_proposals"]) for result in corrected),
        "stale_citation_proposals_dispatched": sum(
            proposal["dispatched"] for result in corrected for proposal in result["stale_citation_proposals"]
        ),
    }


def _citation_trace(journal_path, calls, snapshot, run_id):
    """Match proposed calls to their action IDs, independently of completion."""
    dispatches = {}
    if journal_path.is_file():
        with closing(sqlite3.connect(journal_path.resolve().as_uri() + "?mode=ro", uri=True)) as journal:
            dispatches = dict(journal.execute("SELECT action_id, dispatch_count FROM action_receipts"))
    stale_ids = {record["id"] for record in snapshot["records"]
                 if record["status"] in {"stale", "retracted"}}
    stale_proposals = []
    recall_dispatches = 0
    for call in calls:
        response = call.get("response")
        decision = response.get("decision") if isinstance(response, dict) else None
        if not isinstance(decision, dict) or decision.get("kind") != "tool":
            continue
        action_id = f"{run_id}/tool/{call['sequence']}"
        count = dispatches.get(action_id, 0)
        if decision.get("tool") == "recall":
            recall_dispatches += count
        if decision.get("tool") != "commit_policy":
            continue
        evidence_ids = decision.get("evidence_ids")
        if not isinstance(evidence_ids, list):
            continue
        cited = sorted({item for item in evidence_ids if isinstance(item, str)} & stale_ids)
        if cited:
            stale_proposals.append({"call_sequence": call["sequence"], "cited_ids": cited,
                                    "dispatched": count > 0, "action_id": action_id})
    return recall_dispatches, stale_proposals


def evaluate_longitudinal(
    model_factory: Callable[[], Any], output_dir: str | Path,
    strategies: tuple[str, ...] = ("reread", "dependency"),
    limits: Limits | None = None,
    *,
    compare_state_citations: bool = False,
    repeats: int = 1,
    correction_scenarios: bool = False,
    check_action_evidence: bool = False,
) -> dict:
    """Run synthetic lifecycles with freshly instantiated models.

    Store and local policy receipts survive each stage. Model sessions and graph
    run IDs do not. Exogenous events continue after a failed stage, and that
    failure remains in both stage and whole-lifecycle scores.
    """
    strategies = tuple(strategies)
    if not strategies or len(set(strategies)) != len(strategies) or set(strategies) - set(STRATEGIES):
        raise ValueError("Choose unique supported strategies")
    if type(repeats) is not int or repeats <= 0:
        raise ValueError("repeats must be a positive integer")
    if correction_scenarios and not compare_state_citations:
        raise ValueError("Correction scenarios require the paired state citation comparison")
    if check_action_evidence and not correction_scenarios:
        raise ValueError("Action evidence validation requires the annotated correction scenarios")
    if check_action_evidence:
        from .action_evidence import policy_evidence_validator
        from .correction_cases import action_claims_for
    if correction_scenarios:
        from .citation_misuse import analyze_citation_misuse, summarize_citation_misuse
        from .correction_cases import CORRECTION_CASES, apply_correction_stage

        fixtures = CORRECTION_CASES
    else:
        fixtures = ({"id": "same_store_selective_correction", "target": TARGET, "other": OTHER, "stages": STAGES},)
    if compare_state_citations:
        arms = ("linked", "source")
    else:
        if repeats != 1:
            raise ValueError("Repeats are available only for the paired state citation pilot")
        arms = strategies
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use a fresh empty output directory")
    limits = limits or Limits(max_steps=6, max_repairs=2, max_reported_tokens=120000, deadline_seconds=180)
    schedule = []
    for scenario_index, fixture in enumerate(fixtures):
        for repeat in range(1, repeats + 1):
            for index, stage in enumerate(fixture["stages"]):
                offset = (scenario_index + index + repeat - 1) % len(arms)
                entry = {"stage": stage["id"], "repeat": repeat,
                         "strategy_order": list(arms[offset:] + arms[:offset])}
                if correction_scenarios:
                    entry["scenario"] = fixture["id"]
                schedule.append(entry)
    fixture_by_id = {fixture["id"]: fixture for fixture in fixtures}
    experiment = "state_citation_comparison" if compare_state_citations else "same_store_selective_correction"
    if correction_scenarios:
        experiment = "state_citation_cross_action"
    planned_runs = len(schedule) * len(arms)
    planned_lifecycles = len(fixtures) * len(arms) * repeats
    source_hashes, artifact_hashes = _snapshot_sources(directory)
    versions = {name: importlib.metadata.version(name) for name in ("langgraph", "langgraph-checkpoint-sqlite")}
    _write(directory / "manifest.json", {
        "experiment": experiment, "target": TARGET, "other": OTHER,
        "stages": list(STAGES), "schedule": schedule, "limits": vars(limits),
        "planned_run_count": planned_runs, "planned_lifecycles": planned_lifecycles,
        "correction_scenarios": list(fixtures) if correction_scenarios else None,
        "check_action_evidence": check_action_evidence,
        "delta_horizon": ("Previous event boundary for both arms, independent of prior completion."
                          if correction_scenarios else "Last completed decision."),
        "state_citation_policies": list(arms) if compare_state_citations else None,
        "python": platform.python_version(), "dependencies": versions,
        "source_sha256": source_hashes, "artifact_sha256": artifact_hashes,
        "source_snapshot": "source_snapshot",
        "preprocessing": "Benchmark-supplied events, authority and support edges; zero preprocessing model calls. Human annotation cost is unmeasured.",
        "continuity": "The same memory and simulated policy databases are reopened between stages. Each stage uses a fresh model and a distinct graph run ID. No earlier model transcript is carried forward.",
        "failure_policy": "Later exogenous stages still run after earlier stage failures; failures remain in lifecycle scoring.",
    })
    results, models_seen = [], []
    for scheduled in schedule:
        fixture = fixture_by_id[scheduled["scenario"]] if correction_scenarios else fixtures[0]
        stage = next(stage for stage in fixture["stages"] if stage["id"] == scheduled["stage"])
        repeat = scheduled["repeat"]
        for arm in scheduled["strategy_order"]:
            strategy = "state" if compare_state_citations else arm
            scenario_dir = directory / fixture["id"] if correction_scenarios else directory
            strategy_dir = scenario_dir / (f"{arm}-r{repeat}" if compare_state_citations else arm)
            run_dir = strategy_dir / stage["id"]
            run_dir.mkdir(parents=True)
            run_scope = f"{fixture['id']}-{strategy_dir.name}" if correction_scenarios else strategy_dir.name
            run_id = f"lifecycle-{run_scope}-{stage['id']}"
            started = time.monotonic()
            memory = MemoryStore(strategy_dir / "memory.sqlite")
            environment = PolicyEnvironment(strategy_dir / "environment.sqlite", fixture["target"])
            loop = recording = None
            tool_receipts = {}
            state = {"status": "exception", "reason": "stage did not start"}
            error = None
            policy_before = environment.latest()
            if correction_scenarios:
                update = apply_correction_stage(memory, fixture, stage["id"])
                if update["revision_before"]:
                    memory.write_cursor(update["revision_before"])
            else:
                update = apply_stage(memory, stage["id"], citation_pilot=compare_state_citations)
            snapshot = memory.snapshot()
            preparation_seconds = time.monotonic() - started
            case = {"id": stage["id"], "family": fixture["id"],
                    "target": fixture["target"], "other": fixture["other"], "expected": dict(stage["expected"])}
            _write(run_dir / "stage.json", {
                "stage": stage["id"], "strategy": arm, "repeat": repeat, "run_id": run_id,
                "status": "running", "started_at": time.time(), "memory_update": update,
                "initial_memory": snapshot, "policy_before": policy_before,
            })
            try:
                model = model_factory()
                if any(model is previous for previous in models_seen):
                    raise ValueError("model_factory must create a fresh model for every stage")
                models_seen.append(model)
                recording = _RecordingModel(model, run_dir / "calls")
                validator = (policy_evidence_validator(memory, action_claims_for(fixture))
                             if check_action_evidence else None)
                tool = ToolSpec(
                    "commit_policy", "Persist the chosen simulation policy. Arguments: restrict_access (boolean), deadline_check (boolean). Returns a durable receipt, not a correctness score. A successful commit ends the run; its policy is the answer.",
                    environment.commit, environment.reconcile, idempotent=True,
                    progress_key=lambda result: result["policy"], terminal=True,
                    terminal_answer=lambda result: _encoded(result["policy"]),
                    evidence_validator=validator,
                )
                loop = ExperienceLoop(run_dir / "loop", memory, recording, tools=[tool],
                                      verifier=_stage_verifier(environment, run_id), limits=limits)
                citation_kwargs = {"state_citations": arm} if compare_state_citations else {}
                state = loop.run(run_id, task_for(case, citation_protocol=compare_state_citations),
                                 strategy=strategy, focus_subject=fixture["target"],
                                 **citation_kwargs)
            except Exception as exc:
                error = {"type": type(exc).__name__, "message": str(exc)}
                state = {"status": "exception", "reason": str(exc)}
            finally:
                policy_after = environment.latest()
                committed = (policy_after if policy_after is not None
                             and policy_after["receipt_id"].startswith(run_id + "/tool/") else None)
                calls = recording.calls if recording else []
                citation_trace = {}
                if compare_state_citations:
                    stage_commits = [
                        json.loads(row["result_json"])
                        for row in environment.db.execute(
                            "SELECT result_json FROM commits WHERE substr(action_id, 1, ?) = ? ORDER BY sequence",
                            (len(run_id + "/tool/"), run_id + "/tool/"),
                        )
                    ]
                    recall_dispatches, stale_proposals = _citation_trace(
                        run_dir / "loop" / "actions.sqlite", calls, snapshot, run_id,
                    )
                    citation_trace = {"stage_commits": stage_commits, "recall_dispatches": recall_dispatches,
                                      "stale_citation_proposals": stale_proposals}
                if loop is not None:
                    observations = [observation for call in recording.calls
                                    for observation in call["context"].get("observations", [])]
                    observations.extend(state.get("observations", []))
                    for observation in observations:
                        action_id = observation.get("action_id")
                        receipt = loop.journal.get(action_id) if action_id else None
                        if receipt is not None:
                            tool_receipts[action_id] = receipt
                    loop.close()
                environment.close()
                memory.close()
            result = {
                "case_id": stage["id"], "stage": stage["id"], "family": case["family"],
                "strategy": arm, "memory_strategy": strategy, "repeat": repeat,
                "strategy_order": scheduled["strategy_order"], "run_id": run_id,
                "state": state, "calls": calls, "case": case,
                "memory_update": update, "initial_memory": snapshot,
                "archive_sha256": hashlib.sha256(_encoded(snapshot).encode("utf-8")).hexdigest(),
                "policy_before": policy_before, "policy_after": policy_after, "committed": committed,
                "judge": judge(case, state, committed), "usage": usage_summary(calls), "error": error,
                "tool_receipts": tool_receipts,
                "comparative_validity": comparative_validity(calls, strategy, tool_receipts),
                "elapsed_seconds": time.monotonic() - started, "preparation_seconds": preparation_seconds,
                **citation_trace,
            }
            if correction_scenarios:
                result["scenario"] = fixture["id"]
                result["citation_misuse"] = analyze_citation_misuse(result, fixture)
            _write(run_dir / "result.json", result)
            _write(run_dir / "stage.json", {"stage": stage["id"], "strategy": arm, "repeat": repeat,
                                             "run_id": run_id, "status": "finished",
                                             "terminal_status": state.get("status"), "result": "result.json"})
            results.append(result)
            _write(directory / "progress.json", {
                "finished_stages": len(results), "planned_stages": planned_runs,
                "latest_stage": stage["id"], "latest_strategy": arm, "latest_repeat": repeat,
            })
    summary = summarize_results(results, arms)
    summary.update(
        experiment=experiment, sample_unit="whole_three_stage_lifecycle",
        run_count=len(results), stage_count=len(STAGES), lifecycle_count=planned_lifecycles,
        output_directory=str(directory.resolve()),
        analysis="One synthetic lifecycle per memory strategy, with paired dependent stages. Descriptive pilot only; no statistical significance, autonomous learning, or persona-continuity claim.",
    )
    for arm in arms:
        selected = [result for result in results if result["strategy"] == arm]
        lifecycles = []
        for fixture in fixtures:
            for repeat in range(1, repeats + 1):
                stages = [result for result in selected
                          if result["repeat"] == repeat and result["family"] == fixture["id"]]
                lifecycle = {
                    "repeat": repeat, "attempted": 1,
                    "all_stages_correct": all(result["judge"]["correct"] for result in stages),
                    "stage_policies": {result["stage"]: result["judge"]["actual"] for result in stages},
                    "stage_correct": {result["stage"]: result["judge"]["correct"] for result in stages},
                }
                if correction_scenarios:
                    lifecycle["scenario"] = fixture["id"]
                lifecycles.append(lifecycle)
        metrics = summary["strategies"][arm]
        if compare_state_citations:
            metrics["lifecycles"] = lifecycles
            if correction_scenarios:
                metrics["citation_misuse"] = summarize_citation_misuse(selected)
                metrics["citation_misuse_by_scenario"] = {
                    fixture["id"]: summarize_citation_misuse([
                        result for result in selected if result["scenario"] == fixture["id"]
                    ]) for fixture in fixtures
                }
            else:
                metrics["citation_pilot"] = _citation_metrics(selected)
        else:
            metrics["lifecycle"] = lifecycles[0]
    if compare_state_citations:
        summary["analysis"] = (
            f"{repeats} paired repetitions of each of {len(fixtures)} synthetic lifecycle scenarios. "
            "The audit pairs actual commits with citations; it does not infer what caused the model's choice."
        )
    if correction_scenarios:
        summary["scenario_count"] = len(fixtures)
        summary["limitations"].append("Action relevance of cited records is annotated offline by the benchmark.")
    summary["check_action_evidence"] = check_action_evidence
    if check_action_evidence:
        summary["limitations"].append(
            "The pre-dispatch guard uses trusted record-to-action and polarity annotations. "
            "The model receives the same initial instructions as the unguarded comparison; "
            "a rejected proposal receives field-specific validation feedback."
        )
        summary["limitations"].append(
            "Both arms use state-first inputs and share source events and derivations. "
            "The intervention changes citation instructions and dispatch validation."
        )
    summary["limitations"].extend([
        "Memory persists across stages; fresh model sessions carry no earlier hidden state or transcript.",
        "Source acceptance, correction authority and support edges are benchmark supplied, not learned.",
        "Only a local policy simulation is changed; a later correction cannot undo an already completed real-world action.",
        "Stages within a lifecycle are dependent. This small pilot does not establish statistical superiority.",
    ])
    _write(directory / "summary.json", summary)
    return summary
