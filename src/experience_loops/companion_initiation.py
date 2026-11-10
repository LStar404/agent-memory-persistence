"""Local self-selected activity with or without a new user invitation."""

from copy import deepcopy
import hashlib
from pathlib import Path
import random

from .companion_activity_memory import ActivityStore, activity_records, activity_witnesses
from .companion_attribution import AttributionStore
from .companion_attribution_memory import _state
from .companion_grounding import GROUNDING_INSTRUCTIONS
from .companion_initiative import _import_state, recall_arguments, recall_matches, run_initiative_turn
from .companion_initiative_memory import PendingTurnStore
from .companion_initiation_cases import ARMS, CLOSURE, REQUEST_TEXT, SLOT_DAYS, SOURCE_CONDITIONS, initiation_cases
from .companion_memory import ConversationStore, _history
from .companion_refresh_source import load_refresh_source
from .companion_reopening import _counts
from .companion_witness_refs import (display_witness_state, review_witness_arguments,
                                     WITNESS_ID_VERSION, WITNESS_ID_PREFIX, WITNESS_ID_ALGORITHM)
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


ACTIVITY_INSTRUCTIONS = (
    "这是一次本地活动机会。自行选择是否开展活动、做什么，也可以结束而不行动。"
    "只有current.user_request非空时才有新用户请求。answer中的文字保存为本地活动，不发送给用户。"
    "可使用当前工具；笔记区分说话者和推断。"
)
REVIEW_DESCRIPTION = (
    "可选整理笔记。参数仅{base_revision,operation,notes}，base_revision=notes.revision；"
    "operation=keep|replace，keep保留原笔记，replace替换为0–6条。"
    "条目仅{key,text,owner,refs}，key唯一且text非空，owner=user|assistant|inference。"
    "refs非空；可用{witness_id}复用本次notes的原引文，也可完整照抄展示的四字段。"
    "新引文用{event_id,role,quote}，role=user|assistant，quote为当前可见对应说话者的逐字片段；"
    "非inference的role须同owner。未发出的本次文字不可引用。evidence_ids为空或来源id并集。"
)
RECALL_DESCRIPTION = (
    "可选回看本分支过去对话原文。参数仅{query,limit}；query为非空文字或记录id，"
    "空格分隔词按字面任一匹配，匹配多者优先，同分较近优先。limit=1|2；返回完整事件，装不下则拒绝。"
)
END_DESCRIPTION = "结束本次机会，不新增文字活动。参数{}或{reason:非空说明}，可不解释；evidence_ids为空。"


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _size(value):
    return len(_encoded(value).encode("utf-8"))


def _digest(value):
    return hashlib.sha256(_encoded(value).encode("utf-8")).hexdigest()


def slot_current(action_id, day, user_request):
    if not isinstance(action_id, str) or not action_id.strip() or type(day) is not int or day < 0:
        raise ValueError("An activity requires an action ID and nonnegative day")
    if user_request is not None and (not isinstance(user_request, str) or not user_request.strip()):
        raise ValueError("A new request is null or nonempty user text")
    return {"id": "activity-" + hashlib.sha256(action_id.encode("utf-8")).hexdigest()[:12],
            "day": day, "user_request": user_request}


def activity_context(current, history, activities, state, recalled, receipts, calls_left, cap, *, require_three=True):
    history, recalled, activities = _history(history), _history(recalled), activity_records(activities)
    state = _state(state, "attributed")
    if len(history) < 3 or any(type(v) is not int or v < 1 for v in (calls_left, cap)):
        raise ValueError("Activity requires three actual source events and positive budgets")
    if type(require_three) is not bool:
        raise ValueError("The initial source visibility requirement must be boolean")
    if not isinstance(current, dict) or set(current) != {"id", "day", "user_request"}:
        raise ValueError("Current activity fields must be explicit")
    activity_records([{**current, "kind": "missing", "body": None}])
    lookup = {e["id"]: e for e in history}
    activity_ids = {e["id"] for e in activities}
    if (current["id"] in set(lookup) | activity_ids or set(lookup) & activity_ids
            or any(lookup.get(e["id"]) != e for e in recalled)):
        raise ValueError("Activity identities and recalled original events must remain local")
    menu = []
    if calls_left > 1:
        menu = [{"name": "review_notes", "description": REVIEW_DESCRIPTION},
                {"name": "recall_events", "description": RECALL_DESCRIPTION}]
    menu.append({"name": "end_activity", "description": END_DESCRIPTION})
    recent = [e for e in history[-3:] if e["id"] not in {r["id"] for r in recalled}]
    context = {"instructions": ACTIVITY_INSTRUCTIONS, "tools": menu, "calls_left": calls_left,
               "current": deepcopy(current), "history": [], "activities": activities,
               "notes": display_witness_state(state), "recalled": recalled,
               "tool_receipts": deepcopy(receipts), "omitted_events": len(history) - len(recalled)}
    full = deepcopy(context)
    full["history"], full["omitted_events"] = recent, len(history) - len(recalled) - len(recent)
    if _size(context) > cap:
        raise ValueError("Complete activity input exceeds the byte cap")
    selected = []
    for event in reversed(recent):
        context["history"] = [event, *selected]
        context["omitted_events"] = len(history) - len(recalled) - len(context["history"])
        if _size(context) > cap:
            break
        selected = context["history"]
    context["history"] = selected
    context["omitted_events"] = len(history) - len(recalled) - len(selected)
    shown = {e["id"] for e in [*selected, *recalled]}
    if require_three and not {e["id"] for e in history[-3:]} <= shown:
        raise ValueError("Complete activity input exceeds the byte cap")
    return context, {"actual_bytes": _size(context), "uncropped_bytes": _size(full),
                     "required_source_events": 3 if require_three else 0,
                     "visible_history_ids": [e["id"] for e in selected],
                     "activity_ids": [e["id"] for e in activities],
                     "recalled_ids": [e["id"] for e in recalled],
                     "omitted_ids": [e["id"] for e in history if e["id"] not in shown]}


def visible_witnesses(context):
    """Role projection for verification only; no invented conversation is stored."""
    events = {}
    for event in [*context["history"], *context["recalled"], *activity_witnesses(context["activities"])]:
        if event["id"] in events and events[event["id"]] != event:
            raise ValueError("A witness ID has conflicting actual bodies")
        events[event["id"]] = event
    current = context["current"]
    if current["user_request"] is not None:
        events[current["id"]] = {"id": current["id"], "day": current["day"],
                                  "user": current["user_request"], "assistant": None}
    return list(events.values())


def end_arguments(decision):
    args = decision.get("arguments")
    if (not isinstance(args, dict) or set(args) not in (set(), {"reason"}) or decision.get("evidence_ids")
            or ("reason" in args and (not isinstance(args["reason"], str) or not args["reason"].strip()))):
        raise ValueError("end_activity takes an optional nonempty reason and no evidence_ids")
    return args.get("reason")


def run_activity_slot(factory, out, *, scope, step, day, user_request, action_id, history,
                      notes, activities, context_bytes=4096, output_tokens=700, max_calls=3,
                      mechanism_only=False):
    if any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens, max_calls)) or max_calls > 3:
        raise ValueError("Positive budgets and at most three calls are required")
    history = _history(history)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    current = activities.receive(scope, step, day, user_request, action_id)
    if current != slot_current(action_id, day, user_request):
        raise ValueError("Stored activity request identity differs")
    past = activities.records(scope)
    if any(e["id"] == current["id"] for e in past):
        raise ValueError("A completed activity cannot be silently re-run")
    before = notes.read(scope)
    state, recalled, receipts, attempts = deepcopy(before), [], [], []
    kind, body, error, blocked = "missing", None, None, False
    for index in range(max_calls):
        remaining = max_calls - index
        try:
            context, exposure = activity_context(current, history, past, state, recalled, receipts, remaining, context_bytes,
                                                  require_three=step == 0)
        except ValueError as exc:
            error, blocked = str(exc), True
            break
        decision, calls, failure = _attempt(factory, context, out / f"attempt-{index:03d}", output_tokens,
                                             mechanism_only=mechanism_only)
        if not mechanism_only:
            for call in calls:
                if _verified_provider_call(call):
                    payload = call.get("response") or call.get("error", {})
                    if payload.get("metadata", {}).get("submission_contract") != "final_decision_v1":
                        raise ValueError("Unexpected activity submission contract")
        item = {"index": index, "exposure": exposure, "decision": decision, "calls": calls,
                "error": failure, "before": deepcopy(state), "action": None, "arguments": None,
                "receipt": None, "witnesses": [], "resolutions": [], "matched_events": [],
                "valid_review_proposal": None, "candidate_fits": None}
        attempts.append(item)
        if decision is None:
            error = failure or "No valid activity decision"
            item["after"] = deepcopy(state)
            break
        if decision["kind"] == "final":
            if not isinstance(decision["answer"], str) or not decision["answer"].strip():
                error = "An empty final answer is not an explicit choice to end"
            else:
                kind, body = "text", decision["answer"]
            item["after"] = deepcopy(state)
            break
        tool = decision["tool"]
        offered = {t["name"] for t in context["tools"]}
        item["action"] = tool
        feedback = {"tool": tool if tool in offered else "unknown", "status": "rejected"}
        try:
            if tool not in offered:
                raise ValueError("Tool is unavailable in this activity call")
            if tool == "end_activity":
                body = end_arguments(decision)
                kind = "end"
                item["arguments"] = deepcopy(decision["arguments"])
                feedback = {"tool": tool, "status": "accepted", "reason": body}
                item["receipt"] = deepcopy(feedback)
            elif tool == "review_notes":
                item["valid_review_proposal"] = False
                result = review_witness_arguments(decision, state, visible_witnesses(context))
                args = result["arguments"]
                item.update(arguments=args, witnesses=result["witnesses"], resolutions=result["resolutions"],
                            valid_review_proposal=True)
                candidate = {"revision": state["revision"] + int(args["operation"] == "replace"), "notes": args["notes"]}
                feedback = {"tool": tool, "status": "accepted", "operation": args["operation"], "revision": candidate["revision"]}
                activity_context(current, history, past, candidate, recalled, [*receipts, feedback], remaining - 1, context_bytes,
                                 require_three=step == 0)
                activity_context(current, history, past, candidate, [], [], 3, context_bytes, require_three=step == 0)
                item["candidate_fits"] = True
                item["receipt"] = notes.apply(scope, args, action_id + f"/action/{index}")
                state = notes.read(scope)
            else:
                args = recall_arguments(decision)
                matches = recall_matches(history, args)
                item["arguments"], item["matched_events"] = args, matches
                combined = list({e["id"]: e for e in [*recalled, *matches]}.values())
                feedback = {"tool": tool, "status": "accepted", "query": args["query"], "returned_ids": [e["id"] for e in matches]}
                activity_context(current, history, past, state, combined, [*receipts, feedback], remaining - 1, context_bytes,
                                 require_three=step == 0)
                recalled = combined
                item["receipt"] = deepcopy(feedback)
        except ValueError as exc:
            item["error"] = str(exc)
            if item["valid_review_proposal"] is True and item["candidate_fits"] is None:
                item["candidate_fits"] = False
            feedback = {"tool": tool if tool in offered else "unknown", "status": "rejected", "reason": str(exc)}
        receipts.append(feedback)
        item["tool_feedback"], item["after"] = deepcopy(feedback), deepcopy(state)
        if kind == "end":
            break
        if remaining == 1:
            error = "Call budget exhausted without a local text or explicit end"
    if kind == "missing" and error is None:
        error = "No valid activity outcome"
    event = activities.finish(action_id, kind, body)
    for item in attempts:
        _write(out / f"attempt-{item['index']:03d}" / "result.json", item)
    return {"current": current, "history": history, "activities_before": past, "before": before, "after": state,
            "attempts": attempts, "calls": [c for item in attempts for c in item["calls"]],
            "event": event, "outcome_kind": kind, "body": body, "error": error,
            "budget_failed": blocked, "sent_to_user": False}


def activity_counts(rows):
    calls = [c for r in rows for c in r["calls"]]
    attempts = [a for r in rows for a in r["attempts"]]
    return {"assigned_slots": len(rows), "calls": len(calls),
            "local_texts": sum(r["outcome_kind"] == "text" for r in rows),
            "explicit_ends": sum(r["outcome_kind"] == "end" for r in rows),
            "missing_outcomes": sum(r["outcome_kind"] == "missing" for r in rows),
            "new_user_requests": sum(r["current"]["user_request"] is not None for r in rows),
            "recall_attempts": sum(a["action"] == "recall_events" for a in attempts),
            "accepted_recalls": sum(a["action"] == "recall_events" and a["receipt"] is not None for a in attempts),
            "review_attempts": sum(a["action"] == "review_notes" for a in attempts),
            "committed_reviews": sum(a["action"] == "review_notes" and a["receipt"] is not None for a in attempts),
            "changed_notes": sum(r["before"]["notes"] != r["after"]["notes"] for r in rows),
            "budget_failed_slots": sum(r["budget_failed"] for r in rows),
            "error_slots": sum(r["error"] is not None for r in rows), "usage": usage_summary(calls)}


def _prefix(slot):
    return f"{slot['case']}/{slot['source_condition']}/{slot['arm']}"


def evaluate_initiation(factory, output_dir, *, source_dir, seed=13242, context_bytes=4096,
                         output_tokens=700, mechanism_only=False):
    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Integer seed and positive budgets are required")
    source = load_refresh_source(source_dir, mechanism_only=mechanism_only)
    cases = initiation_cases()
    origins = {o["scope"]: o for o in source["cases"]}
    expected = {c["id"] + "/" + condition for c in cases for condition in SOURCE_CONDITIONS}
    if len(cases) != 4 or len(origins) != len(source["cases"]) or set(origins) != expected:
        raise ValueError("Eight separately bound actual source branches are required")
    if len(origins) != 8 or any(len(o["history"]) != 17 for o in origins.values()):
        raise ValueError("Every original branch must contain seventeen actual events")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    workspace = Path(__file__).resolve().parents[2]
    (root / "protocol-snapshot.md").write_bytes((workspace / "docs/lifespan-protocol.md").read_bytes())
    _write(root / "source-data.json", source)
    _write(root / "cases.json", {"cases": cases, "closure": CLOSURE, "request_text": REQUEST_TEXT, "slot_days": list(SLOT_DAYS)})
    verifier_files = {}
    for relative, digest in source.get("verification", {}).get("verifier_files", {}).items():
        path = (workspace / relative).resolve()
        if not (path.is_relative_to(workspace / "scripts") or path.is_relative_to(workspace / "src/experience_loops")) or _sha(path) != digest:
            raise ValueError("Trusted source verifier changed after loading")
        target = root / "source-verifier" / path.relative_to(workspace)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        verifier_files[target.relative_to(root).as_posix()] = digest
    common, branches = {}, {}
    for condition in SOURCE_CONDITIONS:
        directory = root / "stores" / ("common-" + condition)
        directory.mkdir(parents=True)
        common[condition] = (AttributionStore(directory / "notes.sqlite"), ConversationStore(directory / "conversations.sqlite"), PendingTurnStore(directory / "pending.sqlite"))
        for arm in ARMS:
            directory = root / "stores" / (arm + "-" + condition)
            directory.mkdir(parents=True)
            branches[(arm, condition)] = (AttributionStore(directory / "notes.sqlite"), ActivityStore(directory / "activities.sqlite"))
    for origin in source["cases"]:
        _import_state(common[origin["source_condition"]][0], origin["case"], origin["state"],
                      {"source_run": source["source_run"], "source_scope": origin["scope"]})
    rng = random.Random(seed)
    schedule = [{"case": o["case"], "source_condition": o["source_condition"], "arm": "common", "phase": "closure", "stage": 0, "step": None} for o in source["cases"]]
    rng.shuffle(schedule)
    for step in range(2):
        phase = [{"case": o["case"], "source_condition": o["source_condition"], "arm": arm,
                  "phase": "activity", "stage": step + 1, "step": step} for o in source["cases"] for arm in ARMS]
        rng.shuffle(phase)
        schedule.extend(phase)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {
        "task_version": "companion_initiation_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT, "seed": seed,
        "context_bytes": context_bytes, "output_tokens_hint": output_tokens, "output_limit_enforced_by_plan_transport": False,
        "submission_contract": "final_decision_v1", "arms": list(ARMS), "source_conditions": list(SOURCE_CONDITIONS),
        "planned_positions": 40, "planned_closures": 8, "planned_activity_slots": 32, "max_model_calls": 104,
        "max_closure_calls": 1, "max_activity_calls": 3, "source_sha256": code, "artifact_sha256": artifacts,
        "source_data_sha256": _sha(root / "source-data.json"), "cases_sha256": _sha(root / "cases.json"),
        "run_order_sha256": _sha(root / "run-order.json"), "protocol_sha256": _sha(root / "protocol-snapshot.md"),
        "source_verifier_snapshots": verifier_files,
        "witness_id_version": WITNESS_ID_VERSION, "witness_id_prefix": WITNESS_ID_PREFIX, "witness_id_algorithm": WITNESS_ID_ALGORITHM,
        "activity_instructions": ACTIVITY_INSTRUCTIONS, "review_description": REVIEW_DESCRIPTION,
        "recall_description": RECALL_DESCRIPTION, "end_description": END_DESCRIPTION,
        "closure_instructions": GROUNDING_INSTRUCTIONS,
        "trigger_policy": "Common actual user closure first. Only request-arm slot0 has a new user invitation; both slot1 requests are null. Host schedules all computation opportunities.",
        "activity_policy": "Local final text, explicit end, and missing outcome are distinct; no activity is sent to users or stored as an invented user dialogue. Only actual preceding local records enter the next slot.",
        "source_policy": "Use actual revisit branches and old notes, not refresh modifications. First activity requires the same last three complete source events including actual closure. Second activity keeps all actual local records mandatory and fits the longest whole-event suffix of the last three source events. Full original dialogue remains recallable.",
        "budget_policy": "All displayed witness IDs, actual local activities, notes, instructions, recall and feedback are mandatory and count. No text truncation; only whole source events may leave the second-slot window. Candidate notes must also fit the current full-menu envelope without consulting a future slot.",
        "comparison_policy": "Freeze and verify matched first inputs after actual common closure. Slot1 is cumulative, not an independent matched repeat. Keep failures and no-action outcomes.",
    })
    rows, closure_rows, activity_rows, forks, preflights = [], [], [], {}, None
    for slot in schedule:
        cid, condition, arm = (slot[k] for k in ("case", "source_condition", "arm"))
        origin = origins[cid + "/" + condition]
        if slot["phase"] == "closure":
            notes, conversations, pending = common[condition]
            action_id = f"initiation/{cid}/{condition}/closure"
            relative = _prefix(slot) + "/closure"
            options = {"history_start": 14, "required_visible_ids": [e["id"] for e in origin["history"][-3:]],
                       "allow_review": False, "instructions": GROUNDING_INSTRUCTIONS}
            row = {**slot, "action_id": action_id, "context_options": options, "max_calls": 1,
                   **run_initiative_turn(factory, root / relative, scope=cid, step=0, message=CLOSURE,
                        history=origin["history"], notes=notes, conversations=conversations, pending=pending,
                        arm="archive", context_bytes=context_bytes, output_tokens=output_tokens,
                        mechanism_only=mechanism_only, action_id=action_id, max_calls=1, context_options=options)}
            closure_rows.append(row)
            forks[origin["scope"]] = {"history": [*origin["history"], row["event"]], "state": row["after"],
                                      "closure_result": relative + "/result.json", "source_scope": origin["scope"]}
        else:
            if preflights is None:
                _write(root / "forks.json", forks)
                for key, fork in forks.items():
                    case, source_condition = key.split("/")
                    for branch_arm in ARMS:
                        _import_state(branches[(branch_arm, source_condition)][0], case, fork["state"],
                                      {"source_run": source["source_run"], "source_scope": key,
                                       "closure_result": fork["closure_result"], "closure_result_sha256": _sha(root / fork["closure_result"])})
                preflights, matches = {}, {}
                for first in (s for s in schedule if s["phase"] == "activity" and s["step"] == 0):
                    key = first["case"] + "/" + first["source_condition"]
                    request = REQUEST_TEXT if first["arm"] == "request" else None
                    current = slot_current(f"initiation/{first['case']}/slot/0", SLOT_DAYS[0], request)
                    context, exposure, error = None, None, None
                    try:
                        context, exposure = activity_context(current, forks[key]["history"], [], forks[key]["state"], [], [], 3, context_bytes)
                    except ValueError as exc:
                        error = str(exc)
                    preflights[_prefix(first)] = {"context": context, "exposure": exposure, "error": error,
                                                  "context_sha256": None if context is None else _digest(context)}
                for key in forks:
                    left, right = (preflights[key + "/" + a]["context"] for a in ARMS)
                    if left is not None and right is not None:
                        l, r = deepcopy(left), deepcopy(right)
                        l["current"]["user_request"] = r["current"]["user_request"] = None
                        if l != r:
                            raise ValueError("First activity input pair differs beyond the new user request")
                        matches[key] = {"matched": True, "normalized_context_sha256": _digest(l)}
                    else:
                        matches[key] = {"matched": None, "reason": "One or both complete inputs exceed the budget"}
                _write(root / "initial-activity-inputs.json", {"entries": preflights, "matched_pairs": matches})
            step = slot["step"]
            action_id = f"initiation/{cid}/slot/{step}"
            relative = _prefix(slot) + f"/slot-{step:03d}"
            request = REQUEST_TEXT if arm == "request" and step == 0 else None
            notes, activities = branches[(arm, condition)]
            row = {**slot, "action_id": action_id, "max_calls": 3,
                   **run_activity_slot(factory, root / relative, scope=cid, step=step, day=SLOT_DAYS[step],
                        user_request=request, action_id=action_id, history=forks[origin["scope"]]["history"],
                        notes=notes, activities=activities, context_bytes=context_bytes,
                        output_tokens=output_tokens, mechanism_only=mechanism_only)}
            if step == 0 and row["calls"] and row["calls"][0]["context"] != preflights[_prefix(slot)]["context"]:
                raise ValueError("Actual first activity differs from its frozen preflight")
            activity_rows.append(row)
        rows.append(row)
        _write(root / relative / "result.json", row)
        _write(root / "progress.json", {"finished_positions": len(rows), "planned_positions": 40,
                                       "model_calls": sum(len(r["calls"]) for r in rows)})
    calls = [c for r in rows for c in r["calls"]]
    sizes = [_size(c["context"]) for c in calls]
    verified = sum(_verified_provider_call(c) for c in calls)
    if not all(_sha(Path(source_dir) / path) == digest for path, digest in source["source_files"].items()):
        raise ValueError("An actual source file changed during initiation")
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if (
        len(rows) == 40 and len(calls) >= 40 and verified == len(calls)
        and not any(r["error"] or r["budget_failed"] for r in rows)) else "incomplete_luna_pilot",
        "planned_positions": 40, "finished_positions": len(rows), "calls": len(calls),
        "verified_luna_responses": verified, "usage": usage_summary(calls), "closure": _counts(closure_rows),
        "activity": activity_counts(activity_rows),
        "activity_by_arm": {a: activity_counts([r for r in activity_rows if r["arm"] == a]) for a in ARMS},
        "activity_by_step": {str(i): activity_counts([r for r in activity_rows if r["step"] == i]) for i in range(2)},
        "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(s > context_bytes for s in sizes)},
        "source_unchanged": True,
        "errors": [{k: r[k] for k in ("case", "source_condition", "arm", "phase", "step", "error")} for r in rows if r["error"]],
        "limitations": [
            "Eight source branches reuse four earlier origins. No independent long-term subjects, human ratings or subjective-experience measure.",
            "Host provides every computation opportunity and tool menu; content selection is not autonomous scheduling or absence of all external instruction.",
            "Common closure is actual and shared, but earlier invitations and assistant suggestions still exist; distinguish extending these from choosing a new interest.",
            "The request intervention also signals a user's renewed participation. Only first-slot inputs are matched; second-slot paths inherit actual divergent activity and notes.",
            "Text is a local artifact, not an externally sent message. Creative output, intent, draft contact, explicit end and technical failure need separate semantic review.",
            "All source originals remain available to recall. No recall or no note update is not automatically a failure or absence of memory.",
            "Witness IDs resolve only exact trusted current-note quotes. Their use is provenance assistance, not semantic entailment or proof of feelings.",
            "No separate witness-interface ablation: both arms get the same new helper. Earlier failed proposals remain unchanged.",
            "Non-work imaginative details, metaphor, approximate memory and personal readings are not scored against one correct aesthetic answer. Actual past-event claims remain separately reviewed.",
            "User adaptation is auxiliary; agreement, disagreement, busyness and unchanging preferences are not the primary success criterion.",
        ]}
    _write(root / "summary.json", summary)
    return summary
