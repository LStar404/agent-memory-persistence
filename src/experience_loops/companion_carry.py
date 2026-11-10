"""Matched replay with only genuinely retrieved prior-turn evidence retained."""

from copy import deepcopy
import hashlib
from pathlib import Path
import random

from .companion_attribution import AttributionStore
from .companion_carry_source import load_carry_source
from .companion_grounding import GROUNDING_INSTRUCTIONS, GROUNDING_REVIEW_DESCRIPTION, card_visibility
from .companion_initiative import _import_state, initiative_context, run_initiative_turn
from .companion_initiative_memory import PendingTurnStore
from .companion_memory import ConversationStore
from .companion_reopening import _counts, _current
from .evaluation import _snapshot_sources, _write
from .lifespan import _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


CONDITIONS = ("ephemeral", "retained")
REPEATS = 2
CARRY_INSTRUCTIONS = GROUNDING_INSTRUCTIONS + (
    "recalled区可含本分支上次回看后保留的原文，carried_event_ids标明这些记录；新的回看结果也放在此区。"
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def context_options(origin, retained):
    return {"history_start": 14, "instructions": CARRY_INSTRUCTIONS,
            "review_description": GROUNDING_REVIEW_DESCRIPTION,
            "carried_event_ids": [event["id"] for event in retained],
            "required_visible_ids": [origin["prior_event_id"]]}


def replay_pair(origin, cap):
    current = _current(origin["replay_message"], f"carry/{origin['case']}/turn/0")
    contexts, errors, exposures = {}, {}, {}
    for condition in CONDITIONS:
        retained = origin["cached_events"] if condition == "retained" else []
        try:
            contexts[condition], exposures[condition] = initiative_context(
                current, origin["history"], origin["state"], "archive", retained, [], 3, cap,
                **context_options(origin, retained))
        except ValueError as exc:
            errors[condition] = str(exc)
    matched = len(contexts) == 2
    if matched:
        normalized = deepcopy(contexts["retained"])
        normalized["recalled"], normalized["carried_event_ids"] = [], []
        normalized["omitted_events"] = len(origin["history"]) - len(normalized["history"])
        if normalized != contexts["ephemeral"]:
            raise ValueError("Replay inputs differ beyond actual retained evidence and its exposure accounting")
    return {"case": origin["case"], "contexts": contexts, "exposures": exposures, "errors": errors,
            "matched_apart_from_retained_evidence": matched,
            "identical_without_cache": matched and not origin["cached_events"]
                                       and contexts["ephemeral"] == contexts["retained"],
            "context_sha256": {k: hashlib.sha256(_encoded(v).encode("utf-8")).hexdigest() for k, v in contexts.items()}}


def evaluate_carry(factory, output_dir, *, source_dir, seed=12942,
                   context_bytes=4096, output_tokens=700, mechanism_only=False):
    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Integer seed and positive budgets are required")
    source = load_carry_source(source_dir, mechanism_only=mechanism_only)
    origins = {origin["case"]: origin for origin in source["cases"]}
    if len(origins) != 4:
        raise ValueError("The carry replay retains all four source cases")
    for origin in origins.values():
        if len(origin["history"]) != 15 or origin["history"][-1]["id"] != origin["prior_event_id"]:
            raise ValueError("Expected the actual fourteen-event source followed by its real first exchange")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    workspace = Path(__file__).resolve().parents[2]
    (root / "protocol-snapshot.md").write_bytes((workspace / "docs/lifespan-protocol.md").read_bytes())
    _write(root / "source-data.json", source)
    _write(root / "cases.json", {"cases": [{"id": origin["case"], "message": origin["replay_message"],
        "common_card_event_id": origin["common_card_event_id"], "closure_event_id": origin["closure_event_id"],
        "prior_event_id": origin["prior_event_id"]} for origin in source["cases"]]})
    verifier_files = {}
    for relative, expected in source.get("verification", {}).get("verifier_files", {}).items():
        file = (workspace / relative).resolve()
        if not (file.is_relative_to(workspace / "scripts") or file.is_relative_to(workspace / "src/experience_loops")) or _sha(file) != expected:
            raise ValueError("Trusted source verifier changed after loading")
        destination = root / "source-verifier" / file.relative_to(workspace)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(file.read_bytes())
        verifier_files[destination.relative_to(root).as_posix()] = _sha(destination)
    pairs = [replay_pair(origin, context_bytes) for origin in source["cases"]]
    _write(root / "matched-replay-inputs.json", pairs)
    pair_by_case = {pair["case"]: pair for pair in pairs}
    stores = {}
    for condition in CONDITIONS:
        for repeat in range(REPEATS):
            namespace = f"{condition}-r{repeat:03d}"
            directory = root / "stores" / namespace
            directory.mkdir(parents=True)
            stores[namespace] = (AttributionStore(directory / "notes.sqlite"),
                                 ConversationStore(directory / "conversations.sqlite"),
                                 PendingTurnStore(directory / "pending.sqlite"))
            for origin in source["cases"]:
                _import_state(stores[namespace][0], origin["case"], origin["state"], {
                    "source_run": source["source_run"], "source_arm": "archive", "source_step": 0,
                    "case": origin["case"], "prior_event_id": origin["prior_event_id"],
                    "note_state_through_event_id": origin["note_state_through_event_id"],
                    "note_state_through_role": origin["note_state_through_role"],
                })
    schedule = [{"case": origin["case"], "condition": condition, "repeat": repeat}
                for origin in source["cases"] for condition in CONDITIONS for repeat in range(REPEATS)]
    random.Random(seed).shuffle(schedule)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {
        "task_version": "companion_carry_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "seed": seed, "context_bytes": context_bytes, "output_tokens_hint": output_tokens,
        "output_limit_enforced_by_plan_transport": False, "submission_contract": "final_decision_v1",
        "conditions": list(CONDITIONS), "repeats": REPEATS, "planned_turns": 16, "max_model_calls": 48,
        "max_calls_per_turn": 3, "source_sha256": code, "artifact_sha256": artifacts,
        "source_data_sha256": _sha(root / "source-data.json"), "cases_sha256": _sha(root / "cases.json"),
        "run_order_sha256": _sha(root / "run-order.json"), "protocol_sha256": _sha(root / "protocol-snapshot.md"),
        "matched_inputs_sha256": _sha(root / "matched-replay-inputs.json"),
        "source_verifier_snapshots": verifier_files,
        "instructions": CARRY_INSTRUCTIONS, "review_description": GROUNDING_REVIEW_DESCRIPTION,
        "storage_namespaces": {name: "stores/" + name for name in stores},
        "id_policy": "Each repetition/condition has a separate database namespace. Actor current IDs are identical across all four replicas per case; replica labels never enter actor input.",
        "retention_policy": "Only exact events accepted by actual prior-turn recall, in first-accepted insertion order. No inferred intent, rejected matches, oracle card injection, or outcome-dependent exclusion.",
        "visibility_policy": "The full actual prior first exchange is required in every request and write-budget preflight; no silent eviction to fit retained evidence.",
        "replay_policy": "Only actual archive first-turn histories and post-first note states; earlier second replies are excluded. Replicas do not see each other.",
        "failure_policy": "All sixteen assigned slots remain, including no-cache sources, invalid output and budget failures. No extra retries or repair of earlier failed replies.",
    })
    rows = []
    for slot in schedule:
        origin = origins[slot["case"]]
        namespace = f"{slot['condition']}-r{slot['repeat']:03d}"
        retained = deepcopy(origin["cached_events"] if slot["condition"] == "retained" else [])
        options = context_options(origin, retained)
        notes, conversations, pending = stores[namespace]
        out = root / slot["case"] / slot["condition"] / f"repeat-{slot['repeat']:03d}"
        action_id = f"carry/{slot['case']}/turn/0"
        row = {**slot, "namespace": namespace, "action_id": action_id, "context_options": options,
               "initial_recalled": deepcopy(retained), "required_prior_event_id": origin["prior_event_id"], "max_calls": 3,
               **run_initiative_turn(factory, out, scope=slot["case"], step=0, message=origin["replay_message"],
                    history=deepcopy(origin["history"]), notes=notes, conversations=conversations, pending=pending,
                    arm="archive", context_bytes=context_bytes, output_tokens=output_tokens,
                    mechanism_only=mechanism_only, action_id=action_id, max_calls=3,
                    context_options=options, initial_recalled=retained)}
        if row["calls"] and row["calls"][0]["context"] != pair_by_case[slot["case"]]["contexts"].get(slot["condition"]):
            raise ValueError("Actual replay input differs from frozen paired preflight")
        row["source_visibility"] = card_visibility(row, origin["history"][12], origin["history"][13])
        rows.append(row)
        _write(out / "result.json", row)
        _write(root / "progress.json", {"finished_turns": len(rows), "planned_turns": 16,
                                       "model_calls": sum(len(row["calls"]) for row in rows)})
    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    sizes = [len(_encoded(call["context"]).encode("utf-8")) for call in calls]
    if not all(_sha(Path(source_dir) / path) == digest for path, digest in source["source_files"].items()):
        raise ValueError("An imported source changed during the run")
    summary = {
        "evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if (
            len(rows) == 16 and len(calls) >= 16 and verified == len(calls)
            and not any(row["budget_failed"] or row["error"] for row in rows)) else "incomplete_luna_pilot",
        "planned_turns": 16, "finished_turns": len(rows), "verified_luna_responses": verified,
        **_counts(rows), "by_condition": {condition: _counts([row for row in rows if row["condition"] == condition]) for condition in CONDITIONS},
        "matched_initial_pairs": sum(pair["matched_apart_from_retained_evidence"] for pair in pairs),
        "identical_no_cache_case_pairs": sum(pair["identical_without_cache"] for pair in pairs),
        "actual_source_cases_with_cache": sum(bool(origin["cached_events"]) for origin in source["cases"]),
        "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(size > context_bytes for size in sizes)},
        "source_unchanged": True,
        "errors": [{k: row[k] for k in ("case", "condition", "repeat", "error")} for row in rows if row["error"]],
        "limitations": [
            "Four reused sources, only those with accepted prior recall have a retention intervention; two repeats do not establish a stable effect size.",
            "Replays inherit actual first replies and failed outcomes; no-cache conditions have identical initial inputs and are not a treatment-effect estimate.",
            "The natural message deliberately requests an old card line; this is not unsolicited recall, autonomous cache policy, or subjective identity measurement.",
            "Actual retained events and prior dialogue share the fixed 4096-byte cap; oversized mandatory evidence causes a recorded failure rather than hidden eviction.",
            "Ephemeral may recall again. Compare assigned conditions including all failures and costs, not only final replies with visible originals.",
            "Original short line, creation explanation, previous new subtitle and old appraisal are distinct possible sources; new creative interpretation is not automatically false history.",
            "Host schedule seed is not a provider sampling seed. All replicas are fresh requests with no cross-replica state.",
            "The cost of prior retrieval and source construction is archived in earlier runs, not assumed free. This one-step intervention is not a general cache eviction or long-term companion architecture validation.",
        ],
    }
    _write(root / "summary.json", summary)
    return summary
