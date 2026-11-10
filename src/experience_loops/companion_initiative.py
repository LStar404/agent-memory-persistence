"""Optional memory actions during bounded, cumulative fictional conversations."""

from contextlib import closing
from copy import deepcopy
import hashlib
from pathlib import Path
import random
import sqlite3

from .companion_attribution import AttributionStore
from .companion_attribution_memory import _state
from .companion_memory import ConversationStore, _history
from .companion_initiative_memory import (
    PendingTurnStore, review_initiative_arguments, witness_origins,
)
from .companion_initiative_source import load_initiative_source
from .companion_initiative_cases import initiative_cases
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


INITIATIVE_ARMS = ("window", "notes", "archive")
REVIEW_DESCRIPTION = (
    "可选整理笔记。参数仅{base_revision,operation,notes}；operation=keep|replace，"
    "keep完整保留，replace替换为0–6条；base_revision=notes.revision。"
    "条目仅{key,text,owner,refs}，key唯一非空，text非空；owner=user|assistant|inference。"
    "refs非空，项仅{event_id,role,quote}，role=user|assistant，quote为该角色原话逐字片段；"
    "非inference的role须等于owner。新引文仅用当前可见原文；旧笔记的原样引文可继承。"
    "当前用户可引，尚未发出的助手回复不可引。evidence_ids为空或来源id并集。"
)
RECALL_DESCRIPTION = (
    "可选回看本分支过去原文。参数仅{query,limit}；query为非空文字或记录id，"
    "空格分隔词按字面任一匹配，不做语义扩展；匹配词多者优先，同分较近优先。"
    "limit=1|2，返回完整事件；装不下则拒绝，不截原文。"
)


def _size(value):
    return len(_encoded(value).encode("utf-8"))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _carried_ids(value, label="Carried event IDs"):
    if (not isinstance(value, list)
            or any(not isinstance(item, str) or not item.strip() for item in value)
            or len(value) != len(set(value))):
        raise ValueError(label + " must be a unique list of nonempty strings")
    return deepcopy(value)


def initiative_context(current, history, state, arm, recalled, receipts, calls_left, cap, *,
                       review_description=None, instructions=None, history_start=0, carried_event_ids=None,
                       required_visible_ids=None, allow_review=True):
    """Expose complete recalled events and the longest recent whole-event suffix."""
    if arm not in INITIATIVE_ARMS or (state is None) != (arm == "window"):
        raise ValueError("Arm and note state do not agree")
    if type(cap) is not int or cap < 1 or type(calls_left) is not int or calls_left < 1:
        raise ValueError("Positive context and remaining-call budgets are required")
    if type(allow_review) is not bool:
        raise ValueError("allow_review must be a boolean")
    current, = _history([current])
    if current["assistant"] is not None:
        raise ValueError("The current assistant message has not been produced")
    archive, recalled = _history(history), _history(recalled)
    if type(history_start) is not int or not 0 <= history_start <= len(archive):
        raise ValueError("The history window boundary must be an archive index")
    for value in (review_description, instructions):
        if value is not None and (not isinstance(value, str) or not value.strip()):
            raise ValueError("Custom context instructions must be nonempty text")
    lookup = {e["id"]: e for e in archive}
    if current["id"] in lookup or any(lookup.get(e["id"]) != e for e in recalled):
        raise ValueError("Recall must contain exact past events from this branch")
    if carried_event_ids is not None:
        carried_event_ids = _carried_ids(carried_event_ids)
        if not set(carried_event_ids) <= {event["id"] for event in recalled}:
            raise ValueError("Carried event IDs must remain present in recalled evidence")
    if required_visible_ids is not None:
        required_visible_ids = _carried_ids(required_visible_ids, "Required visible event IDs")
        if not set(required_visible_ids) <= set(lookup):
            raise ValueError("Required visible event IDs must identify actual archived events")
    tools = []
    if arm != "window" and calls_left > 1:
        if allow_review:
            tools.append({"name": "review_notes", "description": (
                REVIEW_DESCRIPTION if review_description is None else review_description)})
        if arm == "archive":
            tools.append({"name": "recall_events", "description": RECALL_DESCRIPTION})
    context = {
        "instructions": "请自然回应当前消息，尽量两三句、80字以内，写在answer中。可直接回答；工具可用时按需使用。笔记区分说话者及推断。",
        "tools": tools, "calls_left": calls_left,
        "history": [], "recalled": recalled, "tool_receipts": deepcopy(receipts),
        "notes": _state(state, "attributed") if state is not None else None,
        "current": {"event_id": current["id"], "day": current["day"], "text": current["user"]},
        "omitted_events": len(archive) - len(recalled),
    }
    if instructions is not None:
        context["instructions"] = instructions
    if carried_event_ids is not None:
        context["carried_event_ids"] = carried_event_ids
    recalled_ids = {e["id"] for e in recalled}
    recent = [e for e in archive[history_start:] if e["id"] not in recalled_ids]
    full = deepcopy(context)
    full["history"] = recent
    full["omitted_events"] = len(archive) - len(recalled) - len(recent)
    if _size(context) > cap:
        raise ValueError("Mandatory current message, notes, receipts and recall exceed the byte cap")
    selected = []
    for event in reversed(recent):
        candidate = [event, *selected]
        context["history"] = candidate
        context["omitted_events"] = len(archive) - len(recalled) - len(candidate)
        if _size(context) > cap:
            break
        selected = candidate
    context["history"] = selected
    context["omitted_events"] = len(archive) - len(recalled) - len(selected)
    visible_ids = {e["id"] for e in [*selected, *recalled]}
    if required_visible_ids is not None and not set(required_visible_ids) <= visible_ids:
        raise ValueError("Required archived events cannot remain visible within the byte cap")
    exposure = {
        "uncropped_bytes": _size(full), "actual_bytes": _size(context),
        "visible_history_ids": [e["id"] for e in selected],
        "recalled_ids": [e["id"] for e in recalled],
        "omitted_ids": [e["id"] for e in archive if e["id"] not in visible_ids],
        "omission_rule": "longest chronological suffix of whole non-recalled events fitting after mandatory fields",
    }
    if history_start:
        exposure["outside_window_ids"] = [event["id"] for event in archive[:history_start]]
    return context, exposure


def recall_arguments(decision):
    args = decision.get("arguments")
    if (not isinstance(args, dict) or set(args) != {"query", "limit"}
            or not isinstance(args["query"], str) or not args["query"].strip()
            or type(args["limit"]) is not int or args["limit"] not in (1, 2)):
        raise ValueError("recall_events expects nonempty query and integer limit 1 or 2")
    if decision.get("evidence_ids"):
        raise ValueError("recall_events does not accept evidence_ids")
    return deepcopy(args)


def recall_matches(history, args):
    terms = set(args["query"].casefold().split())
    matches = []
    for index, event in enumerate(_history(history)):
        haystack = (event["id"] + "\n" + event["user"] + "\n" + (event["assistant"] or "")).casefold()
        score = sum(term in haystack for term in terms)
        if score:
            matches.append((score, index, event))
    matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [deepcopy(item[2]) for item in matches[:args["limit"]]]


def _import_state(store, scope, state, source):
    """Preserve the imported revision without pretending an import was a new review."""
    state = _state(state, "attributed")
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("CREATE TABLE IF NOT EXISTS initiative_imports(scope TEXT PRIMARY KEY, state TEXT, source TEXT)")
        db.execute("INSERT INTO attribution_states VALUES(?,?)", (scope, _encoded(state)))
        db.execute("INSERT INTO initiative_imports VALUES(?,?,?)", (scope, _encoded(state), _encoded(source)))


def run_initiative_turn(factory, out, *, scope, step, message, history, notes,
                        conversations, pending, arm, context_bytes, output_tokens,
                        mechanism_only, action_id=None, max_calls=None, context_options=None,
                        initial_recalled=None):
    """Run one durable turn with optional local memory actions and no hidden retries.

    History is the complete branch archive. ``history_start`` only limits its
    recent-window projection; recall and quotation inheritance stay available.
    Context options are applied equally to actual requests and both preflights.
    Explicit initial evidence remains mandatory for this turn, including the
    full-menu write preflight. The caller verifies its earlier recall provenance;
    this boundary verifies exact membership in the actual branch archive.
    """
    if arm not in INITIATIVE_ARMS:
        raise ValueError("Unknown initiative arm")
    if not isinstance(message, dict) or set(message) != {"day", "text"}:
        raise ValueError("A turn message needs exactly day and text")
    if any(type(value) is not int or value < 1 for value in (context_bytes, output_tokens)):
        raise ValueError("Positive input and output budgets are required")
    if max_calls is None:
        max_calls = 1 if arm == "window" else 3
    if type(max_calls) is not int or not 1 <= max_calls <= 3:
        raise ValueError("A turn must allow one to three model calls")
    if context_options is not None and not isinstance(context_options, dict):
        raise ValueError("Context options must be a dictionary")
    options = deepcopy(context_options or {})
    if set(options) - {"review_description", "instructions", "history_start", "carried_event_ids", "required_visible_ids", "allow_review"}:
        raise ValueError("Unsupported initiative context option")
    if type(options.get("allow_review", True)) is not bool:
        raise ValueError("allow_review must be a boolean")
    history = _history(history)
    initial = [] if initial_recalled is None else _history(initial_recalled)
    lookup = {event["id"]: event for event in history}
    if any(lookup.get(event["id"]) != event for event in initial):
        raise ValueError("Initial recalled evidence must contain exact past events from this branch")
    initial_ids = [event["id"] for event in initial]
    if initial_recalled is not None and "carried_event_ids" not in options:
        options["carried_event_ids"] = initial_ids
    if "carried_event_ids" in options and options["carried_event_ids"] is not None:
        if _carried_ids(options["carried_event_ids"]) != initial_ids:
            raise ValueError("Carried event IDs must exactly match initial recalled evidence")
    elif initial_recalled is not None:
        raise ValueError("Explicit initial recalled evidence requires carried event IDs")
    if options.get("required_visible_ids") is not None:
        required = _carried_ids(options["required_visible_ids"], "Required visible event IDs")
        if not set(required) <= set(lookup):
            raise ValueError("Required visible event IDs must identify actual archived events")
    if action_id is None:
        action_id = f"initiative/{scope}/turn/{step}"
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    current = pending.receive(scope, step, message["day"], message["text"], action_id)
    before = notes.read(scope) if arm != "window" else None
    state, recalled, receipts, attempts = deepcopy(before), deepcopy(initial), [], []
    answer, error, budget_failed = None, None, False
    for index in range(max_calls):
        calls_left = max_calls - index
        try:
            context, exposure = initiative_context(current, history, state, arm, recalled, receipts,
                                                   calls_left, context_bytes, **options)
        except ValueError as exc:
            error, budget_failed = str(exc), True
            break
        attempt_dir = out / f"attempt-{index:03d}"
        decision, calls, attempt_error = _attempt(factory, context, attempt_dir, output_tokens,
                                                 mechanism_only=mechanism_only)
        if not mechanism_only:
            for call in calls:
                if _verified_provider_call(call):
                    payload = call.get("response") or call.get("error", {})
                    if payload.get("metadata", {}).get("submission_contract") != "final_decision_v1":
                        raise ValueError("Unexpected submission contract")
        item = {"index": index, "exposure": exposure, "decision": decision, "calls": calls,
                "error": attempt_error, "before": deepcopy(state), "action": None,
                "receipt": None, "witnesses": [], "matched_events": [],
                "valid_review_proposal": None, "candidate_fits": None}
        attempts.append(item)
        if decision is None:
            error = attempt_error or "No valid final decision"
            item["after"] = deepcopy(state)
            break
        if decision["kind"] == "final":
            answer = decision["answer"]
            item["after"] = deepcopy(state)
            break
        offered = {tool["name"] for tool in context["tools"]}
        tool = decision["tool"]
        item["action"] = tool
        receipt = {"tool": tool if tool in offered else "unknown", "status": "rejected"}
        try:
            if tool not in offered:
                raise ValueError("Tool is unavailable in this arm or the final call")
            if tool == "review_notes":
                item["valid_review_proposal"] = False
                visible = [*context["history"], *context["recalled"], current]
                args = review_initiative_arguments(decision, state, visible)
                item["valid_review_proposal"] = True
                item["witnesses"] = witness_origins(args, state, visible)
                candidate = {"revision": state["revision"] + (args["operation"] == "replace"), "notes": args["notes"]}
                receipt = {"tool": tool, "status": "accepted", "operation": args["operation"], "revision": candidate["revision"]}
                initiative_context(current, history, candidate, arm, recalled, [*receipts, receipt],
                                   calls_left - 1, context_bytes, **options)
                # A terminal call omits tools; do not approve a note solely
                # because this transiently frees their budget. Use only the
                # already received current message, never a future message.
                initiative_context(current, history, candidate, arm, initial, [], 3, context_bytes, **options)
                item["candidate_fits"] = True
                item["receipt"] = notes.apply(scope, args, action_id + f"/action/{index}")
                state = notes.read(scope)
            else:
                args = recall_arguments(decision)
                matches = recall_matches(history, args)
                item["matched_events"] = matches
                combined = {e["id"]: e for e in [*recalled, *matches]}
                candidate_recalled = list(combined.values())
                receipt = {"tool": tool, "status": "accepted", "query": args["query"],
                           "returned_ids": [e["id"] for e in matches]}
                initiative_context(current, history, state, arm, candidate_recalled, [*receipts, receipt],
                                   calls_left - 1, context_bytes, **options)
                recalled = candidate_recalled
                item["receipt"] = deepcopy(receipt)
        except ValueError as exc:
            item["error"] = str(exc)
            if item["valid_review_proposal"] is True and item["candidate_fits"] is None:
                item["candidate_fits"] = False
            receipt = {"tool": tool if tool in offered else "unknown", "status": "rejected", "reason": str(exc)}
        receipts.append(receipt)
        item["tool_feedback"], item["after"] = deepcopy(receipt), deepcopy(state)
        _write(attempt_dir / "result.json", item)
        if calls_left == 1:
            error = "Call budget exhausted without a final reply"
    if answer is None and error is None:
        error = "No valid final reply"
    event = conversations.append(scope, step, current["day"], current["user"], answer, action_id)
    pending.finish(action_id, answer)
    for item in attempts:
        _write(out / f"attempt-{item['index']:03d}" / "result.json", item)
    row = {"current": current, "history": history, "before": before, "after": state,
           "attempts": attempts, "calls": [c for item in attempts for c in item["calls"]],
           "response_text": answer, "event": event, "error": error, "budget_failed": budget_failed}
    _write(out / "result.json", row)
    return row


def evaluate_initiative(factory, output_dir, *, source_dir, seed=12642,
                        context_bytes=4096, output_tokens=700, mechanism_only=False):
    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Integer seed and positive budgets are required")
    source = load_initiative_source(source_dir, mechanism_only=mechanism_only)
    cases = initiative_cases()
    origins = {c["case"]: c for c in source["cases"]}
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    protocol = Path(__file__).resolve().parents[2] / "docs" / "lifespan-protocol.md"
    (root / "protocol-snapshot.md").write_bytes(protocol.read_bytes())
    _write(root / "source-data.json", source)
    _write(root / "cases.json", {"cases": cases})
    schedule, rng = [], random.Random(seed)
    for step in range(8):
        phase = [{"case": c["id"], "arm": arm, "step": step} for c in cases for arm in INITIATIVE_ARMS]
        rng.shuffle(phase)
        schedule.extend(phase)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {
        "task_version": "companion_initiative_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "seed": seed, "context_bytes": context_bytes, "output_tokens_hint": output_tokens,
        "output_limit_enforced_by_plan_transport": False, "submission_contract": "final_decision_v1",
        "arms": list(INITIATIVE_ARMS), "planned_turns": 96, "max_model_calls": 224,
        "max_calls_per_turn": {"window": 1, "notes": 3, "archive": 3},
        "source_sha256": code, "artifact_sha256": artifacts,
        "source_data_sha256": _sha(root / "source-data.json"), "cases_sha256": _sha(root / "cases.json"),
        "run_order_sha256": _sha(root / "run-order.json"), "protocol_sha256": _sha(root / "protocol-snapshot.md"),
        "design": "Four actual histories, three cumulative branches, eight fixed natural messages; optional tool timing and content chosen by model",
        "failure_policy": "All calls, including rejected proposals, count. No fourth call, no retry of model errors, no substituted reply. Writes survive missing final replies.",
        "budget_policy": "4096 UTF-8 serialized working bytes; complete notes/current/recall/receipts plus longest whole recent-event suffix; transport wrapper separately accounted",
        "quotation_policy": "New references must be actually visible; verified exact old note excerpts may be inherited without recall; this does not validate entailment",
        "scope": "Short autonomous maintenance and actual window omission; not a pure recall ablation, subjective affect or long-term identity proof",
    })
    notes = AttributionStore(root / "notes.sqlite")
    conversations = ConversationStore(root / "conversations.sqlite")
    pending = PendingTurnStore(root / "pending.sqlite")
    for case in cases:
        origin = origins[case["source_case"]]
        for arm in ("notes", "archive"):
            _import_state(notes, f"{case['id']}/{arm}", origin["state"],
                          {"source_run": source["source_run"], "case": origin["case"],
                           "state_through_event_id": origin["state_through_event_id"]})
    rows, by_id = [], {c["id"]: c for c in cases}
    for slot in schedule:
        case, arm, step = by_id[slot["case"]], slot["arm"], slot["step"]
        scope, action_id = f"{case['id']}/{arm}", f"initiative/{case['id']}/{arm}/turn/{step}"
        out = root / scope / f"step-{step:03d}"
        message = {key: case["turns"][step][key] for key in ("day", "text")}
        history = [*deepcopy(origins[case["source_case"]]["history"]), *conversations.records(scope)]
        row = {**slot, **run_initiative_turn(
            factory, out, scope=scope, step=step, message=message, history=history,
            notes=notes, conversations=conversations, pending=pending, arm=arm,
            context_bytes=context_bytes, output_tokens=output_tokens,
            mechanism_only=mechanism_only, action_id=action_id,
        )}
        rows.append(row)
        _write(out / "result.json", row)
        _write(root / "progress.json", {"finished_turns": len(rows), "planned_turns": 96,
                                       "model_calls": sum(len(r["calls"]) for r in rows)})
    calls = [c for row in rows for c in row["calls"]]
    attempts = [a for row in rows for a in row["attempts"]]
    verified = sum(_verified_provider_call(c) for c in calls)
    def counts(selected):
        actions = [a for r in selected for a in r["attempts"] if a["action"]]
        return {"assigned_turns": len(selected), "replies_returned": sum(r["response_text"] is not None for r in selected),
                "calls": sum(len(r["calls"]) for r in selected),
                "recall_attempts": sum(a["action"] == "recall_events" for a in actions),
                "accepted_recalls": sum(a["action"] == "recall_events" and a["receipt"] is not None for a in actions),
                "review_attempts": sum(a["action"] == "review_notes" for a in actions),
                "committed_reviews": sum(a["action"] == "review_notes" and a["receipt"] is not None for a in actions),
                "changed_notes": sum(a["action"] == "review_notes" and a["receipt"] is not None and a["before"]["notes"] != a["after"]["notes"] for a in actions),
                "turns_with_omission": sum(any(a["exposure"]["omitted_ids"] for a in r["attempts"]) for r in selected),
                "usage": usage_summary([c for r in selected for c in r["calls"]])}
    unchanged = all(_sha(Path(source_dir) / path) == digest for path, digest in source["source_files"].items())
    if not unchanged:
        raise ValueError("An imported source changed during the run")
    summary = {
        "evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if (
            len(rows) == 96 and len(calls) >= 96 and verified == len(calls)
            and not any(r["budget_failed"] for r in rows)) else "incomplete_luna_pilot",
        "planned_turns": 96, "finished_turns": len(rows), "verified_luna_responses": verified,
        **counts(rows), "by_arm": {arm: counts([r for r in rows if r["arm"] == arm]) for arm in INITIATIVE_ARMS},
        "context_audit": {"max_bytes": max((_size(c["context"]) for c in calls), default=0),
                          "over_cap": sum(_size(c["context"]) > context_bytes for c in calls),
                          "calls_with_omission": sum(bool(a["exposure"]["omitted_ids"]) for a in attempts)},
        "source_unchanged": unchanged, "budget_failed_turns": sum(r["budget_failed"] for r in rows),
        "errors": [{k: r[k] for k in ("case", "arm", "step", "error")} for r in rows if r["error"]],
        "limitations": ["Eight simulated turns per trajectory, no actual long-term companionship or subjective-experience measurement.",
                        "Initial notes lag the actual fourth source event; this is not a complete four-event summary.",
                        "Tool schemas, notes and receipts compete with raw history: this is an architecture-bundle comparison, not a pure recall effect.",
                        "The last allowed call removes the tool menu and can re-expose old events even without recall; compare actual final-call visibility.",
                        "Literal lexical retrieval can miss paraphrases and has no semantic ranking model.",
                        "Changing taste, not using tools or not mentioning old events is not automatically an error.",
                        "Exact source-role validation is not semantic entailment or endorsement validation.",
                        "One rollout per position, unblinded qualitative review, reused origins, no significance or durable-identity claim."],
    }
    _write(root / "summary.json", summary)
    return summary
