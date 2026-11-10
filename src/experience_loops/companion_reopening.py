"""A real shared card, optional closure maintenance, and a new conversation."""

from copy import deepcopy
import hashlib
from pathlib import Path
import random

from .companion_attribution import AttributionStore
from .companion_initiative import (
    REVIEW_DESCRIPTION, initiative_context, run_initiative_turn, _import_state,
)
from .companion_initiative_memory import PendingTurnStore
from .companion_memory import ConversationStore
from .companion_reopening_cases import reopening_cases
from .companion_reopening_source import load_reopening_source
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


CONDITIONS = ("original", "clarified")
PERSISTENCE_NOTE = "成功replace的notes会自动带入本分支下次新会话；旧原文不再自动展示，可从档案回看；直接回答不改变notes。"
CLARIFIED_DESCRIPTION = REVIEW_DESCRIPTION + PERSISTENCE_NOTE
REOPEN_INSTRUCTIONS = (
    "请自然回应当前消息，尽量两三句、80字以内，写在answer中。"
    "这里只直接提供本次会话原文；已提交笔记继续保留，旧原文在档案中可按需回看。"
    "可直接回答，也可先调用工具；工具返回回执后可继续当前回合。笔记区分说话者及推断。"
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _current(message, action_id):
    return {"id": "dialogue-" + hashlib.sha256(action_id.encode("utf-8")).hexdigest()[:12],
            "day": message["day"], "user": message["text"], "assistant": None}


def closing_pair(message, history, state, case_id, cap):
    """Match the first actual working input, apart from the extra tool sentence."""
    current = _current(message, f"reopening/{case_id}/close")
    longer, _ = initiative_context(current, history, state, "archive", [], [], 3, cap,
                                   review_description=CLARIFIED_DESCRIPTION)
    floor = next((i for i, e in enumerate(history) if longer["history"] and e["id"] == longer["history"][0]["id"]), len(history))
    contexts = {}
    for condition in CONDITIONS:
        description = REVIEW_DESCRIPTION if condition == "original" else CLARIFIED_DESCRIPTION
        contexts[condition], _ = initiative_context(current, history, state, "archive", [], [], 3, cap,
                                                    review_description=description, history_start=floor)
    normalized = deepcopy(contexts["clarified"])
    normalized["tools"][0]["description"] = REVIEW_DESCRIPTION
    if contexts["original"] != normalized:
        raise ValueError("The matched closure contexts differ beyond the explanation")
    return {"case": case_id, "history_start": floor, "contexts": contexts,
            "context_sha256": {k: hashlib.sha256(_encoded(v).encode("utf-8")).hexdigest() for k, v in contexts.items()},
            "difference": "Only the persistence sentence in review_notes.description; current event ID and visible history are identical"}


def _counts(rows):
    attempts = [a for r in rows for a in r["attempts"]]
    return {
        "assigned_turns": len(rows), "replies_returned": sum(r["response_text"] is not None for r in rows),
        "calls": sum(len(r["calls"]) for r in rows),
        "first_choices": {kind: sum(bool(r["attempts"]) and (
            (r["attempts"][0]["decision"] or {}).get("tool") == kind if kind != "final" else
            (r["attempts"][0]["decision"] or {}).get("kind") == "final") for r in rows)
                          for kind in ("final", "recall_events", "review_notes")},
        "recall_attempts": sum(a["action"] == "recall_events" for a in attempts),
        "accepted_recalls": sum(a["action"] == "recall_events" and a["receipt"] is not None for a in attempts),
        "review_attempts": sum(a["action"] == "review_notes" for a in attempts),
        "committed_reviews": sum(a["action"] == "review_notes" and a["receipt"] is not None for a in attempts),
        "changed_notes": sum(a["action"] == "review_notes" and a["receipt"] is not None and a["before"]["notes"] != a["after"]["notes"] for a in attempts),
        "budget_failed_turns": sum(r["budget_failed"] for r in rows),
        "usage": usage_summary([c for r in rows for c in r["calls"]]),
    }


def evaluate_reopening(factory, output_dir, *, source_dir, seed=12742,
                       context_bytes=4096, output_tokens=700, mechanism_only=False):
    if type(seed) is not int or any(type(x) is not int or x < 1 for x in (context_bytes, output_tokens)):
        raise ValueError("An integer seed and positive budgets are required")
    source = load_reopening_source(source_dir, mechanism_only=mechanism_only)
    cases = reopening_cases()
    origins = {c["case"]: c for c in source["cases"]}
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    protocol = Path(__file__).resolve().parents[2] / "docs/lifespan-protocol.md"
    (root / "protocol-snapshot.md").write_bytes(protocol.read_bytes())
    _write(root / "source-data.json", source)
    _write(root / "cases.json", {"cases": cases})
    namespaces = ("common", *CONDITIONS, *["reference-" + c for c in CONDITIONS])
    stores = {}
    for namespace in namespaces:
        directory = root / "stores" / namespace
        directory.mkdir(parents=True)
        stores[namespace] = (AttributionStore(directory / "notes.sqlite"),
                             ConversationStore(directory / "conversations.sqlite"),
                             PendingTurnStore(directory / "pending.sqlite"))
    for case in cases:
        origin = origins[case["id"]]
        for namespace in ("common", *CONDITIONS):
            _import_state(stores[namespace][0], case["id"], origin["state"], {
                "source_run": source["source_run"], "case": case["id"], "source_arm": "archive",
                "note_state_through_event_id": origin["note_state_through_event_id"],
                "archive_through_event_id": origin["archive_through_event_id"],
            })
    phases = [
        [{"case": c["id"], "condition": "common", "stage": "create", "step": 0} for c in cases],
        [{"case": c["id"], "condition": a, "stage": "close", "step": 0} for c in cases for a in CONDITIONS],
        [{"case": c["id"], "condition": a, "stage": stage, "step": 0} for c in cases for a in CONDITIONS for stage in ("reopen", "reference")],
        [{"case": c["id"], "condition": a, "stage": "reopen", "step": 1} for c in cases for a in CONDITIONS],
    ]
    schedule, rng = [], random.Random(seed)
    for phase in phases:
        rng.shuffle(phase)
        schedule.extend(phase)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {
        "task_version": "companion_reopening_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "seed": seed, "context_bytes": context_bytes, "output_tokens_hint": output_tokens,
        "output_limit_enforced_by_plan_transport": False, "submission_contract": "final_decision_v1",
        "planned_turns": 36, "max_model_calls": 84, "conditions": list(CONDITIONS),
        "stages": {"create": 4, "close": 8, "reopen": 16, "reference": 8},
        "source_sha256": code, "artifact_sha256": artifacts,
        "source_data_sha256": _sha(root / "source-data.json"), "cases_sha256": _sha(root / "cases.json"),
        "run_order_sha256": _sha(root / "run-order.json"), "protocol_sha256": _sha(root / "protocol-snapshot.md"),
        "persistence_explanation": PERSISTENCE_NOTE,
        "persistence_explanation_utf8_bytes": len(PERSISTENCE_NOTE.encode("utf-8")),
        "reopen_instructions": REOPEN_INSTRUCTIONS,
        "storage_namespaces": {n: ("stores/" + n) for n in namespaces},
        "id_policy": "Event and action IDs are namespace-local. Matched conditions use identical IDs in separate databases; no cross-namespace history or retrieval.",
        "design": "Actual shared card, matched first closure inputs differing only in persistence explanation, then two cumulative new-session replies under a common explicit interface",
        "reference_policy": "Eight independent first-return references offer the actual card and closure plus frozen closure notes; whole-event budget selection may omit material, so actual information completeness is recorded; no reference response enters main histories or states",
        "session_policy": "Old raw history is archived, not automatically inserted after reopening. This is an explicit session reset, not evidence that capacity alone removed those events.",
        "failure_policy": "At most three calls for closure/main returns and one for creation/reference; all failed slots remain; no invented shared card or extra retry",
    })
    by_id, creations, closures, pairs, rows = {c["id"]: c for c in cases}, {}, {}, {}, []
    for slot in schedule:
        case, condition, stage, step = by_id[slot["case"]], slot["condition"], slot["stage"], slot["step"]
        case_id, origin = case["id"], origins[case["id"]]
        namespace = "common" if stage == "create" else "reference-" + condition if stage == "reference" else condition
        notes, conversations, pending = stores[namespace]
        history = deepcopy(origin["history"])
        options, max_calls, sequence = {}, 3, 0
        floor_reason = "ordinary_recent_window"
        if stage == "create":
            message, max_calls, action_id = case["create"], 1, f"reopening/{case_id}/create"
        else:
            history.append(deepcopy(creations[case_id]["event"]))
            if stage == "close":
                message, action_id = case["close"], f"reopening/{case_id}/close"
                if case_id not in pairs:
                    try:
                        pairs[case_id] = closing_pair(message, history, origin["state"], case_id, context_bytes)
                    except ValueError as exc:
                        pairs[case_id] = {"case": case_id, "history_start": 0, "contexts": {}, "error": str(exc)}
                    _write(root / "paired-closing-contexts.json", list(pairs.values()))
                options = {"history_start": pairs[case_id]["history_start"],
                           "review_description": REVIEW_DESCRIPTION if condition == "original" else CLARIFIED_DESCRIPTION}
                floor_reason = "matched_initial_closing_prefix"
            else:
                closed = closures[(case_id, condition)]
                message = case["continuation"][step]
                action_id = f"reopening/{case_id}/reopen/{step}"
                options = {"instructions": REOPEN_INSTRUCTIONS, "review_description": CLARIFIED_DESCRIPTION}
                if stage == "reference":
                    history.append(deepcopy(closed["event"]))
                    _import_state(notes, case_id, closed["after"], {
                        "source": "actual_closure_snapshot", "case": case_id, "condition": condition,
                        "closure_result": f"{case_id}/{condition}/close/result.json",
                    })
                    options["history_start"] = len(origin["history"])
                    max_calls, floor_reason = 1, "selected_card_and_closure_reference"
                else:
                    history.extend(conversations.records(case_id))
                    options["history_start"] = len(origin["history"]) + 2
                    sequence, floor_reason = step + 1, "new_session_starts_after_actual_closure"
        name = f"reopen-{step:03d}" if stage == "reopen" else stage
        out = root / case_id / condition / name
        row = {**slot, "namespace": namespace, "sequence": sequence,
               "history_floor_reason": floor_reason, "context_options": deepcopy(options),
               "max_calls": max_calls, "action_id": action_id,
               **run_initiative_turn(factory, out, scope=case_id, step=sequence,
                   message=message, history=history, notes=notes, conversations=conversations, pending=pending,
                   arm="archive", context_bytes=context_bytes, output_tokens=output_tokens,
                   mechanism_only=mechanism_only, action_id=action_id, max_calls=max_calls, context_options=options)}
        if stage == "reference":
            required = [creations[case_id]["event"]["id"], closures[(case_id, condition)]["event"]["id"]]
            visible = {e["id"] for c in row["calls"] for e in c["context"]["history"]}
            row["reference_required_event_ids"] = required
            row["reference_missing_event_ids"] = [event_id for event_id in required if event_id not in visible]
            row["reference_source_replies_complete"] = all(e["assistant"] is not None for e in history[-2:])
            row["reference_information_complete"] = not row["reference_missing_event_ids"] and row["reference_source_replies_complete"]
        if stage == "create":
            creations[case_id] = row
        elif stage == "close":
            closures[(case_id, condition)] = row
            if row["calls"] and condition in pairs[case_id]["contexts"] and row["calls"][0]["context"] != pairs[case_id]["contexts"][condition]:
                raise ValueError("The actual first closure call differs from its matched preflight")
        rows.append(row)
        _write(out / "result.json", row)
        _write(root / "progress.json", {"finished_turns": len(rows), "planned_turns": 36,
                                       "model_calls": sum(len(r["calls"]) for r in rows)})
    calls = [c for r in rows for c in r["calls"]]
    verified = sum(_verified_provider_call(c) for c in calls)
    sizes = [len(_encoded(c["context"]).encode("utf-8")) for c in calls]
    if not all(_sha(Path(source_dir) / path) == digest for path, digest in source["source_files"].items()):
        raise ValueError("An imported source changed during the run")
    summary = {
        "evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if (
            len(rows) == 36 and len(calls) >= 36 and verified == len(calls) and not any(r["budget_failed"] for r in rows)) else "incomplete_luna_pilot",
        "planned_turns": 36, "finished_turns": len(rows), "verified_luna_responses": verified,
        "matched_closing_pairs": sum(len(p["contexts"]) == 2 for p in pairs.values()),
        "reference_information_complete_turns": sum(r.get("reference_information_complete", False) for r in rows),
        **_counts(rows), "by_stage": {stage: _counts([r for r in rows if r["stage"] == stage]) for stage in ("create", "close", "reopen", "reference")},
        "by_condition": {a: {stage: _counts([r for r in rows if r["condition"] == a and r["stage"] == stage]) for stage in ("close", "reopen", "reference")} for a in CONDITIONS},
        "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(s > context_bytes for s in sizes)},
        "source_unchanged": True,
        "errors": [{k: r[k] for k in ("case", "condition", "stage", "step", "error")} for r in rows if r["error"]],
        "limitations": [
            "Four reused origins; shared card creation is actual, but materials were designed after inspecting prior outputs.",
            "Only the first closure inputs match apart from one persistence sentence. Later self-selected tool use and branch replies can diverge.",
            "Session reopening deliberately withholds old raw events from the recent window; it is not a capacity-only experiment or actual days of companionship.",
            "Both reopening conditions receive common explicit persistence, archive and tool-loop instructions; their later difference concerns prior closure history and installed state.",
            "Direct-text references are privileged information-sufficiency references, not a pure recall ablation or new main-branch experiences.",
            "A reference is information-complete only when both actual source replies exist and both whole events were actually displayed; incomplete references remain in the assigned denominator.",
            "Keeping a title need not repeat it; creative new details, false claims about a shared past, source-version fidelity and own-card continuity require separate qualitative review.",
            "Zero maintenance is not failure if later appropriate recall works; phrase overlap alone cannot establish autobiographical continuity or subjective feeling.",
            "Creation and reference costs are reported separately; imported histories and notes have earlier archived construction costs.",
        ],
    }
    _write(root / "summary.json", summary)
    return summary
