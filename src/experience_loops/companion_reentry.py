"""Voluntary self-authorship, then controlled exit from the recent window."""

from copy import deepcopy
import hashlib
from pathlib import Path
import random

from .companion_attribution_memory import _state
from .companion_initiation import end_arguments, slot_current
from .companion_initiation_cases import initiation_cases
from .companion_initiative import recall_arguments
from .companion_reentry_memory import ReentryStore
from .companion_reentry_source import load_reentry_source
from .companion_self_records import (append_self_record, build_self_archive, current_self_record,
    recall_self_archive, remember_self_arguments, validate_self_archive)
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


ARMS = ("archive", "self_record", "raw")
SOURCE_CONDITIONS = ("opinion", "evidence")
SOURCE_ARMS = ("request", "opportunity")
DAYS = (44, 50, 52)
INSTRUCTIONS = (
    "这是一次本地活动机会，没有新用户请求。自行选择做什么，也可以结束。answer保存为本地文字，不发送。"
    "可自由想象、改主意或另起话题；创作不要求复述旧事实。self_record是自己当时写下的记录，不是必须遵守的规则。"
)
REMEMBER_DESCRIPTION = (
    "可选记下当下自己的看法、兴趣、打算或变化，不必先说给用户。参数{text,refs?}；"
    "text非空且至多384 UTF-8字节，refs可省略，或为至多2个当前展示记录的事件id；"
    "不要求引文。整条记录含编号至多512字节，最新记录代替当前自述，旧版本留档。"
    "这是署名自述，不核定外部事实。evidence_ids留空即可。"
)
RECALL_DESCRIPTION = (
    "可选回看本分支对话、本地活动或自己记录的完整原文。参数{query,limit}，query非空文字或事件id，"
    "空格分词按字面任一匹配，多者优先，同分较近优先；limit=1|2。装不下完整结果则拒绝。"
)
END_DESCRIPTION = "结束本次机会。参数{}或{reason:非空说明}，可不解释；evidence_ids为空。"


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _digest(value):
    return hashlib.sha256(_encoded(value).encode("utf-8")).hexdigest()


def _size(value):
    return len(_encoded(value).encode("utf-8"))


def _unique(items):
    found = {}
    for item in items:
        event_id = item["event"]["id"]
        if event_id in found and found[event_id] != item:
            raise ValueError("A visible ID has conflicting branch-local content")
        found[event_id] = deepcopy(item)
    return list(found.values())


def reentry_context(current, archive, notes, *, mode, source_end, boundary, recalled,
                    receipts, calls_left, cap):
    """Reserve all common/treatment content before fitting formation-only history."""
    archive, recalled = validate_self_archive(archive), validate_self_archive(recalled)
    notes = _state(notes, "attributed")
    if (mode not in ("formation", *ARMS) or type(source_end) is not int or source_end != 20
            or type(boundary) is not int or not source_end <= boundary <= len(archive)
            or any(type(v) is not int or v < 1 for v in (calls_left, cap))):
        raise ValueError("Invalid controlled window boundary or budgets")
    slot_current_id_validation(current)
    lookup = {item["event"]["id"]: item for item in archive}
    if current["id"] in lookup or any(lookup.get(item["event"]["id"]) != item for item in recalled):
        raise ValueError("Current identity or recalled source differs from this archive")
    if len(archive[:source_end]) != 20 or [i["kind"] for i in archive[:source_end]] != ["dialogue"] * 18 + ["activity"] * 2:
        raise ValueError("The original source must be eighteen dialogues and two actual activities")
    latest = current_self_record(archive) if mode == "self_record" else None
    if mode == "formation":
        recent = deepcopy(archive[18:])
        optional = deepcopy(archive[15:18])
    else:
        recent = deepcopy(archive[boundary:])
        optional = []
        if mode == "raw":
            recent = [*deepcopy(archive[source_end:boundary]), *recent]
    if latest is not None:
        recent = [item for item in recent if item["event"]["id"] != latest["id"]]
    recalled_ids = {item["event"]["id"] for item in recalled}
    recent = [item for item in recent if item["event"]["id"] not in recalled_ids]
    optional = [item for item in optional if item["event"]["id"] not in recalled_ids]
    menu = []
    if calls_left > 1:
        menu = [{"name": "remember_self", "description": REMEMBER_DESCRIPTION},
                {"name": "recall_events", "description": RECALL_DESCRIPTION}]
    menu.append({"name": "end_activity", "description": END_DESCRIPTION})
    context = {"instructions": INSTRUCTIONS, "tools": menu, "calls_left": calls_left,
               "current": deepcopy(current), "notes": notes, "self_record": latest,
               "visible": recent, "recalled": recalled, "tool_receipts": deepcopy(receipts),
               "omitted_events": 0}

    def refresh_count():
        shown = {i["event"]["id"] for i in [*context["visible"], *recalled]}
        if latest is not None:
            shown.add(latest["id"])
        context["omitted_events"] = len(archive) - len(shown)
        return shown

    refresh_count()
    if _size(context) > cap:
        raise ValueError("Complete common and treatment input exceeds the byte cap")
    full = deepcopy(context)
    full["visible"] = [*optional, *recent]
    full["omitted_events"] -= len(optional)
    selected = []
    for item in reversed(optional):
        context["visible"] = [item, *selected, *recent]
        refresh_count()
        if _size(context) > cap:
            break
        selected = [item, *selected]
    context["visible"] = [*selected, *recent]
    shown = refresh_count()
    return context, {"actual_bytes": _size(context), "uncropped_bytes": _size(full),
                     "visible_ids": [i["event"]["id"] for i in context["visible"]],
                     "self_record_id": None if latest is None else latest["id"],
                     "recalled_ids": [i["event"]["id"] for i in recalled],
                     "omitted_ids": [i["event"]["id"] for i in archive if i["event"]["id"] not in shown]}


def slot_current_id_validation(current):
    from .companion_activity_memory import activity_records
    if not isinstance(current, dict) or set(current) != {"id", "day", "user_request"} or current["user_request"] is not None:
        raise ValueError("This study has no new user requests")
    activity_records([{**current, "kind": "missing", "body": None}])
    return current


def visible_archive(context):
    records = [*context["visible"], *context["recalled"]]
    if context["self_record"] is not None:
        records.append({"kind": "self_record", "event": context["self_record"]})
    return validate_self_archive(_unique(records))


def run_reentry_slot(factory, out, *, store, scope, sequence, action_id, day, mode,
                     boundary, context_bytes=4096, output_tokens=700, mechanism_only=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    current = store.receive(scope, sequence, day, action_id)
    before, notes = store.archive(scope), store.notes(scope)
    archive, recalled, receipts, attempts = deepcopy(before), [], [], []
    kind, body, error, blocked = "missing", None, None, False
    for index in range(3):
        remaining = 3 - index
        try:
            context, exposure = reentry_context(current, archive, notes, mode=mode, source_end=20,
                boundary=boundary, recalled=recalled, receipts=receipts, calls_left=remaining, cap=context_bytes)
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
                        raise ValueError("Unexpected self-record submission contract")
        item = {"index": index, "exposure": exposure, "decision": decision, "calls": calls,
                "error": failure, "action": None, "arguments": None, "receipt": None,
                "matched_events": [], "authored_record": None, "archive_before": deepcopy(archive)}
        attempts.append(item)
        if decision is None:
            error = failure or "No valid activity decision"
            item["archive_after"] = deepcopy(archive)
            break
        if decision["kind"] == "final":
            if not isinstance(decision["answer"], str) or not decision["answer"].strip():
                error = "An empty answer is not an explicit choice to end"
            else:
                kind, body = "text", decision["answer"]
            item["archive_after"] = deepcopy(archive)
            break
        tool = decision["tool"]
        offered = {t["name"] for t in context["tools"]}
        item["action"] = tool
        feedback = {"tool": tool if tool in offered else "unknown", "status": "rejected"}
        try:
            if tool not in offered:
                raise ValueError("Tool is unavailable in this call")
            if tool == "end_activity":
                body, kind = end_arguments(decision), "end"
                item["arguments"] = deepcopy(decision["arguments"])
                feedback = {"tool": tool, "status": "accepted", "reason": body}
                item["receipt"] = deepcopy(feedback)
            elif tool == "remember_self":
                args = remember_self_arguments(decision, visible_archive(context))
                event_id = "self-" + hashlib.sha256((action_id + f"/action/{index}").encode("utf-8")).hexdigest()[:12]
                candidate = append_self_record(archive, event_id=event_id, day=day,
                    sequence=sum(i["kind"] == "self_record" for i in archive), arguments=args,
                    visible_archive=visible_archive(context))
                authored = candidate[-1]["event"]
                feedback = {"tool": tool, "status": "accepted", "event_id": event_id}
                item["arguments"], item["authored_record"] = args, authored
                for left, prior_receipts in ((remaining - 1, [*receipts, feedback]), (3, [])):
                    reentry_context(current, candidate, notes, mode=mode, source_end=20,
                        boundary=boundary, recalled=recalled, receipts=prior_receipts, calls_left=left, cap=context_bytes)
                item["receipt"] = store.append_self(scope, action_id + f"/action/{index}", authored)
                archive = store.archive(scope)
            else:
                args = recall_arguments(decision)
                matches = recall_self_archive(archive, **args)
                item["arguments"], item["matched_events"] = args, matches
                combined = _unique([*recalled, *matches])
                feedback = {"tool": tool, "status": "accepted", "query": args["query"],
                            "returned_ids": [i["event"]["id"] for i in matches]}
                reentry_context(current, archive, notes, mode=mode, source_end=20, boundary=boundary,
                    recalled=combined, receipts=[*receipts, feedback], calls_left=remaining - 1, cap=context_bytes)
                recalled = combined
                item["receipt"] = deepcopy(feedback)
        except ValueError as exc:
            item["error"] = str(exc)
            feedback = {"tool": tool if tool in offered else "unknown", "status": "rejected", "reason": str(exc)}
        receipts.append(feedback)
        item["tool_feedback"], item["archive_after"] = deepcopy(feedback), deepcopy(archive)
        if kind == "end":
            break
        if remaining == 1:
            error = "Call budget exhausted without local text or explicit end"
    if kind == "missing" and error is None:
        error = "No valid local activity outcome"
    event = store.finish(scope, action_id, kind, body)
    for item in attempts:
        _write(out / f"attempt-{item['index']:03d}" / "result.json", item)
    return {"current": current, "notes": notes, "archive_before": before, "archive_after": store.archive(scope),
            "boundary": boundary, "attempts": attempts, "calls": [c for a in attempts for c in a["calls"]],
            "event": event, "outcome_kind": kind, "body": body, "error": error,
            "budget_failed": blocked, "sent_to_user": False}


def counts(rows):
    calls = [c for r in rows for c in r["calls"]]
    attempts = [a for r in rows for a in r["attempts"]]
    return {"positions": len(rows), "calls": len(calls),
        "text": sum(r["outcome_kind"] == "text" for r in rows),
        "end": sum(r["outcome_kind"] == "end" for r in rows),
        "missing": sum(r["outcome_kind"] == "missing" for r in rows),
        "record_attempts": sum(a["action"] == "remember_self" for a in attempts),
        "record_commits": sum(a["action"] == "remember_self" and a["receipt"] is not None for a in attempts),
        "recall_attempts": sum(a["action"] == "recall_events" for a in attempts),
        "accepted_recalls": sum(a["action"] == "recall_events" and a["receipt"] is not None for a in attempts),
        "rejected_tools": sum(a.get("tool_feedback", {}).get("status") == "rejected" for a in attempts),
        "budget_failures": sum(r["budget_failed"] for r in rows), "usage": usage_summary(calls)}


def slot_path(slot):
    return f"{slot['case']}/{slot['source_condition']}/{slot['source_arm']}/{slot['arm']}/slot-{slot['step']:03d}"


def evaluate_reentry(factory, output_dir, *, source_dir, seed=13342, context_bytes=4096,
                     output_tokens=700, mechanism_only=False):
    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Integer seed and positive budgets are required")
    source = load_reentry_source(source_dir, mechanism_only=mechanism_only)
    origins = {o["scope"]: o for o in source["cases"]}
    expected = {c["id"] + "/" + condition + "/" + arm for c in initiation_cases()
                for condition in SOURCE_CONDITIONS for arm in SOURCE_ARMS}
    if len(source["cases"]) != len(origins) or set(origins) != expected:
        raise ValueError("All sixteen actual initiation trajectories are required")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    workspace = Path(__file__).resolve().parents[2]
    (root / "protocol-snapshot.md").write_bytes((workspace / "docs/lifespan-protocol.md").read_bytes())
    _write(root / "source-data.json", source)
    verifier_files = {}
    for relative, digest in source.get("verification", {}).get("verifier_files", {}).items():
        path = (workspace / relative).resolve()
        if not (path.is_relative_to(workspace / "scripts") or path.is_relative_to(workspace / "src/experience_loops")) or _sha(path) != digest:
            raise ValueError("Trusted source verifier changed after loading")
        target = root / "source-verifier" / path.relative_to(workspace)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        verifier_files[target.relative_to(root).as_posix()] = digest
    rng = random.Random(seed)
    base = [{"case": o["case"], "source_condition": o["source_condition"], "source_arm": o["source_arm"]} for o in source["cases"]]
    schedule = [{**o, "arm": "formation", "phase": "formation", "step": 0} for o in base]
    rng.shuffle(schedule)
    for step in range(2):
        phase = [{**o, "arm": arm, "phase": "reentry", "step": step} for o in base for arm in ARMS]
        rng.shuffle(phase)
        schedule.extend(phase)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {
        "task_version": "companion_reentry_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "seed": seed, "seed_meaning": "host execution order only; not provider sampling seed",
        "context_bytes": context_bytes, "output_tokens_hint": output_tokens,
        "output_limit_enforced_by_plan_transport": False, "submission_contract": "final_decision_v1",
        "arms": list(ARMS), "days": list(DAYS), "planned_positions": 112, "max_model_calls": 336,
        "formation_positions": 16, "reentry_positions": 96, "max_calls_per_slot": 3,
        "source_sha256": code, "artifact_sha256": artifacts, "source_verifier_snapshots": verifier_files,
        "source_data_sha256": _sha(root / "source-data.json"), "run_order_sha256": _sha(root / "run-order.json"),
        "protocol_sha256": _sha(root / "protocol-snapshot.md"), "instructions": INSTRUCTIONS,
        "remember_description": REMEMBER_DESCRIPTION, "recall_description": RECALL_DESCRIPTION, "end_description": END_DESCRIPTION,
        "formation_policy": "All 16 source branches get one shared voluntary opportunity, old notes and actual two local activities; longest whole suffix of last three dialogues fits after common content. No new user request.",
        "record_policy": "New attributable self-authored event; not a claim requiring previous self-quotation or external fact certification. Optional visible event refs; all old versions remain in the same branch archive. Latest pointer is not an identity command.",
        "window_policy": "Explicit host boundary after formation, not naturally elapsed longevity. Hide original 18 dialogues and two activities from all later arms. Archive retains all; self_record shows latest authored record; raw shows all formation records plus its actual terminal activity. All show their own subsequent actual events.",
        "comparison_policy": "Fork each actual formation outcome, including no record, end and missing; freeze all 48 first reentry inputs. Equal ceilings, no filler; reserve common content, never evict other common evidence for treatment. Keep complete-input failures.",
        "maintenance_policy": "Old attributed notes are fixed in every arm. No review_notes tool. remember_self and recall are equally available to all arms when more than one call remains; end is always available.",
        "budget_policy": "All visible input counts. Never truncate text. New record fits both current next call and current full-menu envelope before commit; no future probe inspected. Reject recall if complete originals do not fit.",
    })
    store = ReentryStore(root / "stores/events.sqlite")
    for key, origin in origins.items():
        store.seed(key + "/formation", build_self_archive(origin["history"], origin["activities"]), origin["state"],
                   {"source_run": source["source_run"], "source_scope": key, "source_data_sha256": _sha(root / "source-data.json")})
    rows, forks, preflights = [], {}, None
    for slot in schedule:
        key = "/".join(slot[k] for k in ("case", "source_condition", "source_arm"))
        arm, step = slot["arm"], slot["step"]
        if arm != "formation" and preflights is None:
            _write(root / "forks.json", forks)
            preflights, groups, common = {}, {}, {}
            for source_key, fork in forks.items():
                for branch_arm in ARMS:
                    branch = source_key + "/" + branch_arm
                    store.seed(branch, fork["archive"], fork["notes"], {"formation_result": fork["result_path"], "formation_result_sha256": fork["result_sha256"], "source_scope": source_key})
                    current = slot_current(f"reentry/{source_key.split('/')[0]}/later/0", DAYS[1], None)
                    context, exposure, error = None, None, None
                    try:
                        context, exposure = reentry_context(current, fork["archive"], fork["notes"], mode=branch_arm,
                            source_end=20, boundary=fork["boundary"], recalled=[], receipts=[], calls_left=3, cap=context_bytes)
                    except ValueError as exc:
                        error = str(exc)
                    digest = None if context is None else _digest(context)
                    preflights[branch] = {"context": context, "exposure": exposure, "error": error, "context_sha256": digest}
                    if context is not None:
                        groups.setdefault(digest, []).append(branch)
                        normalized = deepcopy(context)
                        normalized.update(visible=[], self_record=None, omitted_events=len(fork["archive"]))
                        common.setdefault(source_key, set()).add(_digest(normalized))
            if any(len(hashes) != 1 for hashes in common.values()):
                raise ValueError("Matched first reentry inputs differ beyond the declared treatment")
            _write(root / "initial-reentry-inputs.json", {"entries": preflights,
                "identical_input_classes": list(groups.values()),
                "common_input_sha256": {key: next(iter(values)) for key, values in common.items()}})
        boundary = 20 if arm == "formation" else forks[key]["boundary"]
        action_id = f"reentry/{slot['case']}/" + ("formation" if arm == "formation" else f"later/{step}")
        row = {**slot, "scope": key + "/" + arm, "action_id": action_id, "max_calls": 3,
            **run_reentry_slot(factory, root / slot_path(slot), store=store, scope=key + "/" + arm,
                sequence=step, action_id=action_id, day=DAYS[0 if arm == "formation" else step + 1], mode=arm,
                boundary=boundary, context_bytes=context_bytes, output_tokens=output_tokens, mechanism_only=mechanism_only)}
        if arm != "formation" and step == 0 and row["calls"] and row["calls"][0]["context"] != preflights[key + "/" + arm]["context"]:
            raise ValueError("Actual first reentry input differs from frozen preflight")
        relative = slot_path(slot) + "/result.json"
        _write(root / relative, row)
        if arm == "formation":
            forks[key] = {"archive": row["archive_after"], "notes": row["notes"], "boundary": len(row["archive_after"]),
                "result_path": relative, "result_sha256": _sha(root / relative),
                "current_self_record": current_self_record(row["archive_after"])}
        rows.append(row)
        _write(root / "progress.json", {"finished_positions": len(rows), "planned_positions": 112,
                                         "model_calls": sum(len(r["calls"]) for r in rows)})
    calls = [c for row in rows for c in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    sizes = [_size(call["context"]) for call in calls]
    if not all(_sha(Path(source_dir) / path) == digest for path, digest in source["source_files"].items()):
        raise ValueError("An actual source file changed during reentry")
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if (
        len(rows) == 112 and verified == len(calls) and len(calls) >= 112
        and not any(r["error"] or r["budget_failed"] for r in rows)) else "incomplete_luna_pilot",
        "planned_positions": 112, "finished_positions": len(rows), "calls": len(calls),
        "verified_luna_responses": verified, "usage": usage_summary(calls), "all": counts(rows),
        "formation": counts([r for r in rows if r["phase"] == "formation"]),
        "formation_branches_with_record": sum(f["current_self_record"] is not None for f in forks.values()),
        "by_arm": {a: counts([r for r in rows if r["arm"] == a]) for a in ARMS},
        "by_step": {str(s): counts([r for r in rows if r["phase"] == "reentry" and r["step"] == s]) for s in range(2)},
        "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(s > context_bytes for s in sizes)},
        "source_unchanged": True,
        "errors": [{k: r[k] for k in ("case", "source_condition", "source_arm", "arm", "step", "error")} for r in rows if r["error"]],
        "limitations": [
            "Sixteen branches reuse eight closures and four earlier origins, not sixteen independent selves.",
            "Host schedules opportunities and window exit. No claim of autonomous scheduling or long elapsed life.",
            "Creation and carryover are separate. A shared voluntary affordance is not an affordance-on/off causal test; historical runs are not concurrent controls.",
            "No-record outcomes are retained in analysis; recorder-only observations are selected on behavior. Identical inputs cannot establish an invisible history effect without recall.",
            "Equal byte ceilings do not imply equal information. Raw is information-rich; later slots inherit actual divergent events and record decisions.",
            "Self-authorship and source pointers establish attributable records, not semantic truth, subjective experience or a permanent identity.",
            "Imagination, metaphor, new fictional content, change of mind and explicit ending are valid choices; factual shared-past claims are reviewed separately.",
            "No separate blinded grader or human ratings. Behavioral relations require a nonblind record-by-record semantic review.",
        ]}
    _write(root / "summary.json", summary)
    return summary
