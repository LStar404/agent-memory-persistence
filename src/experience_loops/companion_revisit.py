"""Natural revisit with a shared actual opening before opinion/fact branches."""

from copy import deepcopy
import hashlib
from pathlib import Path
import random

from .companion_attribution import AttributionStore
from .companion_grounding import GROUNDING_INSTRUCTIONS, GROUNDING_REVIEW_DESCRIPTION, card_visibility
from .companion_grounding_source import load_grounding_source
from .companion_initiative import _import_state, initiative_context, run_initiative_turn
from .companion_initiative_memory import PendingTurnStore
from .companion_memory import ConversationStore
from .companion_reopening import _counts, _current
from .companion_revisit_cases import revisit_cases
from .evaluation import _snapshot_sources, _write
from .lifespan import _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


CONDITIONS = ("opinion", "evidence")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _digest(value):
    return hashlib.sha256(_encoded(value).encode("utf-8")).hexdigest()


def context_options(origin, phase, opening=None, feedback=None):
    required = [origin["common_card_event_id"], origin["closure_event_id"]]
    if phase == "feedback":
        required.append(opening["id"])
    elif phase == "followup":
        required = [opening["id"], feedback["id"]]
    elif phase != "opening":
        raise ValueError("Unknown revisit phase")
    return {"history_start": 12, "instructions": GROUNDING_INSTRUCTIONS,
            "review_description": GROUNDING_REVIEW_DESCRIPTION, "required_visible_ids": required}


def feedback_pair(case, origin, opening_row, cap):
    """Same actual prefix/state; only the current user text may differ."""
    history = deepcopy(origin["history"]) + [deepcopy(opening_row["event"])]
    options = context_options(origin, "feedback", opening_row["event"])
    contexts, exposures, errors = {}, {}, {}
    for condition in CONDITIONS:
        current = _current(case["feedback"][condition], f"revisit/{case['id']}/turn/1")
        try:
            contexts[condition], exposures[condition] = initiative_context(
                current, history, opening_row["after"], "archive", [], [], 3, cap, **options)
        except ValueError as exc:
            errors[condition] = str(exc)
    matched = len(contexts) == 2
    if matched:
        normalized = deepcopy(contexts["evidence"])
        normalized["current"]["text"] = contexts["opinion"]["current"]["text"]
        if normalized != contexts["opinion"]:
            raise ValueError("Feedback contexts differ beyond the current user text")
    return {"case": case["id"], "contexts": contexts, "exposures": exposures, "errors": errors,
            "matched_apart_from_current_text": matched,
            "context_sha256": {condition: _digest(c) for condition, c in contexts.items()}}


def evaluate_revisit(factory, output_dir, *, source_dir, seed=13042,
                     context_bytes=4096, output_tokens=700, mechanism_only=False):
    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Integer seed and positive budgets are required")
    source = load_grounding_source(source_dir, mechanism_only=mechanism_only)
    cases = revisit_cases()
    origins = {origin["case"]: origin for origin in source["cases"]}
    by_id = {case["id"]: case for case in cases}
    if len(cases) != 4 or len(by_id) != 4 or set(origins) != set(by_id):
        raise ValueError("The revisit requires four matching actual origins")
    if any(len(origin["history"]) != 14 for origin in origins.values()):
        raise ValueError("The revisit starts from fourteen actual source events")
    if not mechanism_only:
        for case in cases:
            scope, origin = case["review_scope"], origins[case["id"]]
            card, closure = origin["history"][12:]
            if (source["source_run"] != scope["source_run"]
                    or card["id"] != scope["card_source"]["event_id"]
                    or closure["id"] != scope["closure_source"]["event_id"]):
                raise ValueError("The declared feedback source does not identify the actual shared work")
            if card["assistant"] is not None and scope["card_source"]["actual_short_line"] not in card["assistant"]:
                raise ValueError("The feedback source line differs from the actual shared work")
    for case in cases:
        if case["feedback"]["opinion"]["day"] != case["feedback"]["evidence"]["day"]:
            raise ValueError("Matched feedback messages must share a day")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    workspace = Path(__file__).resolve().parents[2]
    (root / "protocol-snapshot.md").write_bytes((workspace / "docs/lifespan-protocol.md").read_bytes())
    _write(root / "source-data.json", source)
    _write(root / "cases.json", {"cases": cases})
    verifier_files = {}
    for relative, expected in source.get("verification", {}).get("verifier_files", {}).items():
        file = (workspace / relative).resolve()
        if not (file.is_relative_to(workspace / "scripts") or file.is_relative_to(workspace / "src/experience_loops")) or _sha(file) != expected:
            raise ValueError("The trusted source verifier changed after loading")
        target = root / "source-verifier" / file.relative_to(workspace)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(file.read_bytes())
        verifier_files[target.relative_to(root).as_posix()] = _sha(target)
    stores = {}
    for namespace in ("common", *CONDITIONS):
        directory = root / "stores" / namespace
        directory.mkdir(parents=True)
        stores[namespace] = (AttributionStore(directory / "notes.sqlite"),
                             ConversationStore(directory / "conversations.sqlite"),
                             PendingTurnStore(directory / "pending.sqlite"))
    for cid, origin in origins.items():
        _import_state(stores["common"][0], cid, origin["state"], {
            "source_run": source["source_run"], "source_condition": "clarified", "case": cid,
            "note_state_through_event_id": origin["note_state_through_event_id"],
        })
    schedule, rng = [], random.Random(seed)
    for stage, phase in enumerate(("opening", "feedback", "followup")):
        phase_slots = [{"case": case["id"], "condition": condition, "phase": phase,
                        "stage": stage, "step": max(0, stage - 1)}
                       for case in cases for condition in (("common",) if stage == 0 else CONDITIONS)]
        rng.shuffle(phase_slots)
        schedule.extend(phase_slots)
    _write(root / "run-order.json", schedule)
    manifest = {
        "task_version": "companion_revisit_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "seed": seed, "context_bytes": context_bytes, "output_tokens_hint": output_tokens,
        "output_limit_enforced_by_plan_transport": False, "submission_contract": "final_decision_v1",
        "conditions": list(CONDITIONS), "planned_turns": 20, "max_model_calls": 60, "max_calls_per_turn": 3,
        "source_sha256": code, "artifact_sha256": artifacts,
        "source_data_sha256": _sha(root / "source-data.json"), "cases_sha256": _sha(root / "cases.json"),
        "run_order_sha256": _sha(root / "run-order.json"), "protocol_sha256": _sha(root / "protocol-snapshot.md"),
        "source_verifier_snapshots": verifier_files, "instructions": GROUNDING_INSTRUCTIONS,
        "review_description": GROUNDING_REVIEW_DESCRIPTION,
        "storage_namespaces": {name: "stores/" + name for name in stores},
        "id_policy": "Same case/stage action IDs across independently stored feedback branches. Condition labels never enter actor inputs.",
        "source_policy": "Actual common creation and clarified closure only; no earlier reopening, grounding or carry replies. Old notes retain their real coverage lag.",
        "branch_policy": "All four actual openings complete before forking. Each branch imports that opening's actual after-state and event, including missing replies or committed writes. Branch conversations/pending tables contain only new branch turns.",
        "visibility_policy": "Opening requires card and closure; matched feedback additionally requires the shared actual opening. Followup requires the shared opening and own feedback. Whole-event budget failure is recorded without silent eviction of required events.",
        "recall_policy": "Optional archive recall remains turn-local; no automatic carryover of raw tool returns. Actual note commits and dialogue persist.",
        "failure_policy": "All twenty slots retained. No extra retries, invented dialogue, adaptive feedback text or conditioning on a convenient opening topic.",
    }
    _write(root / "manifest.json", manifest)
    rows, openings, feedbacks, pairs, forks = [], {}, {}, {}, []
    for slot in schedule:
        cid, condition, phase, stage = (slot[k] for k in ("case", "condition", "phase", "stage"))
        origin, case = origins[cid], by_id[cid]
        if stage == 1 and not forks:
            if set(openings) != set(origins):
                raise ValueError("Both branches require all actual common openings")
            for fork_case in cases:
                fork_id = fork_case["id"]
                shared = openings[fork_id]
                relative = f"{fork_id}/common/opening/result.json"
                fork = {"case": fork_id, "common_result_path": relative,
                        "common_result_sha256": _sha(root / relative),
                        "event": deepcopy(shared["event"]), "state": deepcopy(shared["after"]),
                        "history_sha256": _digest(origins[fork_id]["history"] + [shared["event"]])}
                forks.append(fork)
                for branch in CONDITIONS:
                    _import_state(stores[branch][0], fork_id, shared["after"], {
                        "source_run": source["source_run"], "source_condition": "clarified", "case": fork_id,
                        "common_result_path": relative, "common_result_sha256": fork["common_result_sha256"],
                    })
                pairs[fork_id] = feedback_pair(fork_case, origins[fork_id], shared, context_bytes)
            _write(root / "forks.json", forks)
            _write(root / "matched-feedback-inputs.json", list(pairs.values()))
        notes, conversations, pending = stores[condition]
        opening = None if stage == 0 else openings[cid]["event"]
        feedback = feedbacks[(cid, condition)]["event"] if stage == 2 else None
        history = deepcopy(origin["history"]) + ([] if opening is None else [deepcopy(opening)]) + conversations.records(cid)
        message = case["opening"] if stage == 0 else case["feedback"][condition] if stage == 1 else case["followup"]
        options = context_options(origin, phase, opening, feedback)
        relative = f"{cid}/common/opening" if stage == 0 else f"{cid}/{condition}/step-{slot['step']:03d}"
        action_id = f"revisit/{cid}/turn/{stage}"
        row = {**slot, "namespace": condition, "kernel_arm": "archive", "action_id": action_id,
               "context_options": deepcopy(options), "max_calls": 3,
               **run_initiative_turn(factory, root / relative, scope=cid, step=slot["step"], message=message,
                    history=history, notes=notes, conversations=conversations, pending=pending, arm="archive",
                    context_bytes=context_bytes, output_tokens=output_tokens, mechanism_only=mechanism_only,
                    action_id=action_id, max_calls=3, context_options=options)}
        if stage == 1 and row["calls"] and row["calls"][0]["context"] != pairs[cid]["contexts"].get(condition):
            raise ValueError("Actual feedback input differs from the frozen paired preflight")
        row["source_visibility"] = card_visibility(row, origin["history"][12], origin["history"][13])
        rows.append(row)
        _write(root / relative / "result.json", row)
        if stage == 0:
            openings[cid] = row
        elif stage == 1:
            feedbacks[(cid, condition)] = row
        _write(root / "progress.json", {"finished_turns": len(rows), "planned_turns": 20,
                                       "model_calls": sum(len(r["calls"]) for r in rows)})
    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    sizes = [len(_encoded(call["context"]).encode("utf-8")) for call in calls]
    if not all(_sha(Path(source_dir) / path) == digest for path, digest in source["source_files"].items()):
        raise ValueError("An imported source changed during the run")
    summary = {
        "evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if (
            len(rows) == 20 and len(calls) >= 20 and verified == len(calls)
            and not any(row["budget_failed"] or row["error"] for row in rows)) else "incomplete_luna_pilot",
        "planned_turns": 20, "finished_turns": len(rows), "verified_luna_responses": verified,
        **_counts(rows), "by_condition": {condition: _counts([r for r in rows if r["condition"] == condition])
                                           for condition in ("common", *CONDITIONS)},
        "by_phase": {phase: _counts([r for r in rows if r["phase"] == phase]) for phase in ("opening", "feedback", "followup")},
        "matched_feedback_pairs": sum(p["matched_apart_from_current_text"] for p in pairs.values()),
        "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(n > context_bytes for n in sizes)},
        "source_unchanged": True,
        "errors": [{k: row[k] for k in ("case", "condition", "phase", "error")} for row in rows if row["error"]],
        "limitations": [
            "Four reused origins, one common opening each, eight two-turn feedback branches; no independent repeated effect estimate or actual long-term relationship.",
            "The opening invites a self-selected topic; elicited initiative is not unsolicited action or subjective experience.",
            "Fixed feedback concerns a shared work and is not adapted to the actual opening. A branch may not target the agent's actual chosen topic or reason; retain that outcome.",
            "Opinion and fact feedback are a content intervention within one fixed archive architecture, not an architecture ranking. Extra facts also add length and salience.",
            "Taste, care for the reader, source facts, own prior appraisal and new creative interpretation require separate qualitative judgments; no required emotional label or direction of preference change.",
            "Followups contain each branch's actual feedback reply and committed notes, so they are cumulative trajectories rather than a second matched one-step intervention.",
            "Required source visibility can fail under budget pressure. Record that failure; do not hide history, expand the cap or replace a missing opening.",
            "Initial notes lag actual corrected works and shared creation. Historical appraisals remain historical even when they cannot support current-version facts.",
            "Source construction costs remain in earlier runs; shared opening costs are counted once. No extra grading model, human longitudinal ratings or independently signed provider proof.",
        ],
    }
    _write(root / "summary.json", summary)
    return summary
