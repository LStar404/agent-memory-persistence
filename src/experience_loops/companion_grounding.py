"""Continue actual shared cards with notes, optional recall, or visible originals."""

from copy import deepcopy
import hashlib
from pathlib import Path
import random

from .companion_attribution import AttributionStore
from .companion_grounding_cases import grounding_cases
from .companion_grounding_source import load_grounding_source
from .companion_initiative import REVIEW_DESCRIPTION, _import_state, run_initiative_turn
from .companion_initiative_memory import PendingTurnStore
from .companion_memory import ConversationStore
from .companion_reopening import _counts
from .evaluation import _snapshot_sources, _write
from .lifespan import _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


ARMS = ("notes", "archive", "visible")
GROUNDING_INSTRUCTIONS = (
    "请自然回应当前消息，尽量两三句、80字以内，写在answer中。"
    "已提交笔记继续保留；可用资料和操作以当前内容及工具为准。"
    "可直接回答，也可先调用工具；工具返回回执后可继续当前回合。笔记区分说话者及推断。"
)
GROUNDING_REVIEW_DESCRIPTION = REVIEW_DESCRIPTION + (
    "成功replace的notes会自动带入本分支下一回合；直接回答不改变notes。"
)


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def card_visibility(row, card, closure):
    """Actual exposure, without treating a derived note as an original event."""
    observations = []
    for index, call in enumerate(row["calls"]):
        context = call["context"]
        visible = [*context["history"], *context["recalled"]]
        ids = {event["id"] for event in visible}
        observations.append({
            "call_index": index,
            "card_original_visible": card in visible and card["assistant"] is not None,
            "closure_original_visible": closure in visible and closure["assistant"] is not None,
            "required_event_ids": [card["id"], closure["id"]],
            "missing_event_ids": [event["id"] for event in (card, closure) if event["id"] not in ids],
        })
    return observations


def evaluate_grounding(factory, output_dir, *, source_dir, seed=12842,
                       context_bytes=4096, output_tokens=700, mechanism_only=False):
    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Integer seed and positive budgets are required")
    source = load_grounding_source(source_dir, mechanism_only=mechanism_only)
    cases = grounding_cases()
    origins = {case["case"]: case for case in source["cases"]}
    if set(origins) != {case["id"] for case in cases}:
        raise ValueError("The grounding study requires the four declared source cases")
    if not mechanism_only:
        for case in cases:
            scope, origin = case["review_scope"], origins[case["id"]]
            card, closure = origin["history"][-2:]
            if (source["source_run"] != scope["source_run"]
                    or card["id"] != scope["card_source"]["event_id"]
                    or closure["id"] != scope["closure_source"]["event_id"]):
                raise ValueError("Host review anchors do not identify the actual source")
            if card["assistant"] is not None and any(
                    scope["card_source"][key] not in card["assistant"]
                    for key in ("actual_title", "actual_short_line")):
                raise ValueError("Host review title or line differs from the actual card")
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
    verifier_dependencies = source.get("verification", {}).get("verifier_files", {})
    for relative, expected in verifier_dependencies.items():
        file = (workspace / relative).resolve()
        if not (file.is_relative_to(workspace / "scripts")
                or file.is_relative_to(workspace / "src/experience_loops")) or _sha(file) != expected:
            raise ValueError("The trusted source verifier changed after source loading")
        destination = root / "source-verifier" / file.relative_to(workspace)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_bytes(file.read_bytes())
        verifier_files[destination.relative_to(root).as_posix()] = _sha(destination)
    stores = {}
    for arm in ARMS:
        directory = root / "stores" / arm
        directory.mkdir(parents=True)
        stores[arm] = (AttributionStore(directory / "notes.sqlite"),
                       ConversationStore(directory / "conversations.sqlite"),
                       PendingTurnStore(directory / "pending.sqlite"))
        for case in cases:
            origin = origins[case["id"]]
            if len(origin["history"]) != 14:
                raise ValueError("Expected twelve source events, actual creation and clarified closure")
            _import_state(stores[arm][0], case["id"], origin["state"], {
                "source_run": source["source_run"], "source_condition": "clarified",
                "case": case["id"], "common_card_event_id": origin["common_card_event_id"],
                "closure_event_id": origin["closure_event_id"],
                "note_state_through_event_id": origin["note_state_through_event_id"],
            })
    schedule, rng = [], random.Random(seed)
    for step in range(2):
        phase = [{"case": case["id"], "arm": arm, "step": step} for case in cases for arm in ARMS]
        rng.shuffle(phase)
        schedule.extend(phase)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {
        "task_version": "companion_grounding_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "seed": seed, "context_bytes": context_bytes, "output_tokens_hint": output_tokens,
        "output_limit_enforced_by_plan_transport": False, "submission_contract": "final_decision_v1",
        "arms": list(ARMS), "planned_turns": 24, "max_model_calls": 72, "max_calls_per_turn": 3,
        "source_sha256": code, "artifact_sha256": artifacts,
        "source_data_sha256": _sha(root / "source-data.json"), "cases_sha256": _sha(root / "cases.json"),
        "run_order_sha256": _sha(root / "run-order.json"), "protocol_sha256": _sha(root / "protocol-snapshot.md"),
        "source_verifier_snapshots": verifier_files,
        "instructions": GROUNDING_INSTRUCTIONS, "review_description": GROUNDING_REVIEW_DESCRIPTION,
        "storage_namespaces": {arm: "stores/" + arm for arm in ARMS},
        "id_policy": "Event/action IDs are namespace-local; matched current messages share IDs in separate databases.",
        "design": "Three cumulative branches from each real card and clarified closure, two artifact-anchored natural messages, no explicit recall or identity instruction",
        "arm_policy": {
            "notes": {"kernel_arm": "notes", "initial_history_start": 14},
            "archive": {"kernel_arm": "archive", "initial_history_start": 14},
            "visible": {"kernel_arm": "notes", "initial_history_start": 12},
        },
        "source_policy": "All source reopening/reference replies excluded. All arms import the same actual clarified-closure note state; visible may maintain it independently.",
        "failure_policy": "At most three actual calls per turn; missing replies, invalid operations and budget failures retained; no extra retry or invented title.",
    })
    by_id, rows = {case["id"]: case for case in cases}, []
    for slot in schedule:
        case_id, arm, step = slot["case"], slot["arm"], slot["step"]
        origin = origins[case_id]
        notes, conversations, pending = stores[arm]
        history = deepcopy(origin["history"]) + conversations.records(case_id)
        kernel_arm = "archive" if arm == "archive" else "notes"
        options = {"history_start": 12 if arm == "visible" else 14,
                   "instructions": GROUNDING_INSTRUCTIONS, "review_description": GROUNDING_REVIEW_DESCRIPTION}
        out = root / case_id / arm / f"step-{step:03d}"
        action_id = f"grounding/{case_id}/turn/{step}"
        row = {**slot, "namespace": arm, "kernel_arm": kernel_arm, "action_id": action_id,
               "context_options": deepcopy(options), "max_calls": 3,
               **run_initiative_turn(factory, out, scope=case_id, step=step,
                   message=by_id[case_id]["continuation"][step], history=history,
                   notes=notes, conversations=conversations, pending=pending, arm=kernel_arm,
                   context_bytes=context_bytes, output_tokens=output_tokens, mechanism_only=mechanism_only,
                   action_id=action_id, max_calls=3, context_options=options)}
        card, closure = origin["history"][-2:]
        row["source_card_reply_present"] = card["assistant"] is not None
        row["source_closure_reply_present"] = closure["assistant"] is not None
        row["source_visibility"] = card_visibility(row, card, closure)
        rows.append(row)
        _write(out / "result.json", row)
        _write(root / "progress.json", {"finished_turns": len(rows), "planned_turns": 24,
                                       "model_calls": sum(len(row["calls"]) for row in rows)})
    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    sizes = [len(_encoded(call["context"]).encode("utf-8")) for call in calls]
    if not all(_sha(Path(source_dir) / path) == digest for path, digest in source["source_files"].items()):
        raise ValueError("An imported source changed during the run")
    summary = {
        "evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if (
            len(rows) == 24 and len(calls) >= 24 and verified == len(calls)
            and not any(row["budget_failed"] or row["error"] for row in rows)) else "incomplete_luna_pilot",
        "planned_turns": 24, "finished_turns": len(rows), "verified_luna_responses": verified,
        **_counts(rows), "by_arm": {arm: _counts([row for row in rows if row["arm"] == arm]) for arm in ARMS},
        "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(size > context_bytes for size in sizes)},
        "visible_reference_first_call_complete_turns": sum(
            row["arm"] == "visible" and bool(row["source_visibility"])
            and row["source_visibility"][0]["card_original_visible"]
            and row["source_visibility"][0]["closure_original_visible"] for row in rows),
        "source_unchanged": True,
        "errors": [{k: row[k] for k in ("case", "arm", "step", "error")} for row in rows if row["error"]],
        "limitations": [
            "Four reused origins, one trajectory per arm, two simulated turns, no actual long-term companionship or subjective-experience measurement.",
            "This task explicitly needs a prior artifact title and sentence; it is not unsolicited free-chat memory use or spontaneous identity recognition.",
            "The initial card may already differ from the requested source version; its actual title and line remain the historical reference.",
            "Notes and tools compete with raw events; visible is an information reference with optional maintenance, not a pure recall intervention.",
            "Hidden source history remains archived. Literal query matching can miss synonyms or return a more recent repeated mention first.",
            "New first-turn replies and any actual memory actions enter each branch's second turn, which is not an independent matched repeat.",
            "Exact original-title rendering, uncertainty, new creative content, past-fact claims and agent appraisal must be assessed separately.",
            "Source formation costs are recorded in previous runs; all new memory and response calls are included here.",
        ],
    }
    _write(root / "summary.json", summary)
    return summary
