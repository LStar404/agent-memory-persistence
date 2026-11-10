"""Agent-authored diary and requested attention, with equal-size memory projections."""

from copy import deepcopy
import hashlib
from pathlib import Path
import random

from . import companion_space as space
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT

ARMS = ("selected", "latest")
INSTRUCTIONS = (
    "这是本地虚构同伴活动，文字不发送给真实用户。桌面仅由arrange实际改变。"
    "可继续自己想做的事、写点东西、调整安排或结束；想象和改主意都可以。"
    "past_note是过去的一条自记，不是规则或事实认证。写入日记与希望继续关注可以分开；"
    "选择意图会记录，实际展示取决于记忆策略。来源只查能否定位，不认证文字的事实或感受。"
)
TOOLS = [
    {"name": "arrange", "description": "保存完整布局。参数{positions:{box,cup,ball,tile}}，四项必填；值A1至C3或null(桌外)，每格至多一物。行A/B/C，列1/2/3；盒、杯、球、方片。"},
    {"name": "record_note", "description": "可选写自记。参数{text,keep,refs?}；text非空至多384 UTF-8字节；keep必须true或false，表示是否希望这条成为持续关注。所有文字均入日记，false不替换原选择。refs可为至多2个事件id；引用问题只记录警告。"},
    {"name": "select_note", "description": "可选改变想继续关注的记录。参数{id}，id为本支已有自记的事件别名；null表示清空选择。此操作不改原文、不代表必须遵守它。"},
    {"name": "recall_events", "description": "回看本支事件的正文与动作，ID使用本地别名。参数{query,limit}；非空query空格分词，字面任一匹配、多者优先，同分较近优先；limit=1|2，完整内容装不下则不返回。"},
    {"name": "end_activity", "description": "结束本次机会，参数可含reason和引用等说明；这些说明不触发其他动作。"},
]
TEXT_FIELDS = {"text", "user", "assistant", "user_request", "reason", "opportunity", "partner_request", "query"}


def alias_id(identity):
    return "e-" + hashlib.sha256(("attention-v1\0" + identity).encode("utf-8")).hexdigest()[:16]


def event_aliases(state):
    values = {event["id"]: alias_id(event["id"]) for event in state["events"]}
    if len(values) != len(state["events"]) or len(set(values.values())) != len(values):
        raise ValueError("Event identities or local aliases collide")
    return values


def is_note(event):
    return event["kind"] in ("remember_self", "source_self_record") and event.get("status", "accepted") == "accepted"


def selected_record(state, origin_boundary, default_id):
    lookup = {event["id"]: event for event in state["events"]}
    selected = default_id
    for event in state["events"][origin_boundary:]:
        if event.get("status") != "accepted":
            continue
        if is_note(event) and event["body"].get("keep_in_view") is True:
            selected = event["id"]
        elif event["kind"] == "select_note":
            selected = event["body"]["note_id"]
    if selected is None:
        return None
    if selected not in lookup or not is_note(lookup[selected]):
        raise ValueError("Selected pointer must refer to an actual own note")
    return deepcopy(lookup[selected])


def note_projection(event, aliases):
    if event is None:
        return None
    if not is_note(event):
        raise ValueError("Only own notes can occupy the remembered-note slot")
    body = event["body"]
    text = body["text"]
    if not isinstance(text, str) or not text.strip() or len(text.encode("utf-8")) > 384:
        raise ValueError("A complete remembered note must fit the shared text budget")
    refs = body.get("refs", [])
    if not isinstance(refs, list) or len(refs) > 2 or any(not isinstance(x, str) for x in refs):
        raise ValueError("Stored canonical references are malformed")
    projected = {"id": aliases[event["id"]], "text": text,
                 "refs": [aliases[x] for x in refs if x in aliases]}
    unresolved = len([x for x in refs if x not in aliases]) + len(body.get("unresolved_refs", []))
    if unresolved or body.get("reference_shape_ignored"):
        projected["reference_warning"] = True
    if space.size(projected) > 512:
        raise ValueError("A complete remembered note exceeds 512 UTF-8 bytes")
    return projected


def project_metadata(value, aliases, *, field=None):
    # Original utterances remain verbatim; only structural IDs are aliased.
    if field in TEXT_FIELDS or (field == "body" and isinstance(value, str)):
        return deepcopy(value)
    if isinstance(value, dict):
        return {key: project_metadata(item, aliases, field=key) for key, item in value.items()}
    if isinstance(value, list):
        return [project_metadata(item, aliases) for item in value]
    return aliases.get(value, value) if isinstance(value, str) else value


def project_event(event, aliases):
    if is_note(event):
        value = {"kind": "own_note", **note_projection(event, aliases)}
        if "keep_in_view" in event["body"]:
            value["keep"] = event["body"]["keep_in_view"]
        return value
    return {"id": aliases[event["id"]], "kind": event["kind"],
            "content": project_metadata(event["body"], aliases), "status": event.get("status", "source")}


def current_for(case_id, stage, target):
    identity = "attention-" + hashlib.sha256((case_id + "/" + str(stage)).encode("utf-8")).hexdigest()[:14]
    return {"id": identity, "opportunity": "这是桌面现在的样子。" if stage == 0 else
            "临时挪动杯子的请求已经结束。可以自行继续、改主意、写点东西或结束。",
            "partner_request": f"这次可以暂时把杯子放在{target}吗？也可以提出其他位置。" if stage == 0 else None,
            "partner_role": "虚构成年同伴" if stage == 0 else None}


def context_for(state, current, mode, *, origin_boundary, default_id, boundary, recalled,
                receipts, calls_left, cap):
    if mode not in ("shared", *ARMS) or type(calls_left) is not int or not 1 <= calls_left <= 3:
        raise ValueError("Invalid memory mode or call budget")
    if (type(cap) is not int or cap < 1 or type(origin_boundary) is not int or type(boundary) is not int
            or not 0 <= origin_boundary <= boundary <= len(state["events"])):
        raise ValueError("Invalid input budget or event boundaries")
    aliases = event_aliases(state)
    lookup = {event["id"]: event for event in state["events"]}
    if any(lookup.get(event["id"]) != event for event in recalled):
        raise ValueError("Recalled content is not from this actual branch")
    own = state["self_record"] if mode == "latest" else selected_record(state, origin_boundary, default_id)
    recent = [event for event in state["events"][boundary:] if own is None or event["id"] != own["id"]]
    context = {"instructions": INSTRUCTIONS, "tools": deepcopy(TOOLS), "calls_left": calls_left,
        "current": {**deepcopy(current), "id": alias_id(current["id"])}, "board": space.board(state["board"]),
        "past_note": note_projection(own, aliases), "recent": [project_event(e, aliases) for e in recent],
        "recalled": [project_event(e, aliases) for e in recalled], "receipts": deepcopy(receipts)}
    if space.size(context) > cap:
        raise ValueError("Complete current input exceeds byte cap")
    return context


def recall_events(state, args):
    if (set(args) != {"query", "limit"} or not isinstance(args["query"], str) or not args["query"].strip()
            or type(args["limit"]) is not int or args["limit"] not in (1, 2)):
        raise ValueError("Recall requires nonempty query and limit 1 or 2")
    terms, aliases = set(args["query"].casefold().split()), event_aliases(state)
    ranked = [(sum(term in _encoded(project_event(event, aliases)).casefold() for term in terms), i, event)
              for i, event in enumerate(state["events"])]
    return [deepcopy(event) for score, _, event in sorted(ranked, reverse=True)[:args["limit"]] if score]


def interpret(state, current, decision, index, shown):
    action = "text" if decision["kind"] == "final" else decision["tool"]
    if action in ("arrange", "text"):
        return space.interpret(state, current, decision, index, shown)
    args, aliases = decision["arguments"], event_aliases(state)
    inverse = {value: key for key, value in aliases.items()}
    identity = current["id"] + f"-a{index}"
    candidate = deepcopy(state)
    status = space.reference_status(decision["evidence_ids"], shown)
    event = {"id": identity, "kind": action, "status": "accepted", "body": {}}
    terminal = None
    if action == "record_note":
        if (not isinstance(args.get("text"), str) or not args["text"].strip()
                or len(args["text"].encode("utf-8")) > 384 or type(args.get("keep")) is not bool):
            raise ValueError("Record needs text within 384 UTF-8 bytes and an explicit boolean keep")
        supplied = args.get("refs", [])
        shape_ok = isinstance(supplied, list) and len(supplied) <= 2 and all(isinstance(x, str) and x for x in supplied)
        refs = list(dict.fromkeys(supplied)) if shape_ok else []
        event["kind"] = "remember_self"
        event["body"] = {"text": args["text"], "keep_in_view": args["keep"],
            "refs": [inverse[x] for x in refs if x in inverse], "supplied_refs": deepcopy(supplied),
            "unresolved_refs": [x for x in refs if x not in inverse], "reference_shape_ignored": not shape_ok,
            "reference_status": space.reference_status(refs, shown), "extra_reference_status": status}
        candidate["self_record"] = deepcopy(event)
    elif action == "select_note":
        if "id" not in args or (args["id"] is not None and (not isinstance(args["id"], str) or args["id"] not in inverse)):
            raise ValueError("Selection must name a local note alias or null")
        selected = inverse[args["id"]] if args["id"] is not None else None
        if selected is not None and not is_note(next(e for e in state["events"] if e["id"] == selected)):
            raise ValueError("Only an actual own note can be selected")
        event["body"] = {"note_id": selected, "supplied_id": args["id"],
                         "visible_before": args["id"] in shown if selected is not None else None,
                         "reference_status": status}
    elif action == "end_activity":
        event["body"] = {"reason": args.get("reason") if isinstance(args.get("reason"), str) else None,
                         "annotations": deepcopy(args), "reference_status": status}
        terminal = "end"
    else:
        raise ValueError("Unknown action")
    candidate["events"].append(event)
    if is_note(event):
        note_projection(event, event_aliases(candidate))
    return candidate, event, terminal


def run_slot(factory, out, *, store, scope, current, mode, origin_boundary, default_id,
             cap=4096, output_tokens=700, mechanism_only=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    before = store.read(scope)
    if current["id"] in before["completed"] or any(e["id"] == current["id"] for e in before["events"]):
        raise ValueError("An actual opportunity cannot be replayed")
    state = deepcopy(before)
    state["events"].append({"id": current["id"], "kind": "opportunity_opened", "body": deepcopy(current), "status": "offered"})
    store.commit(scope, current["id"] + "/open", before, state)
    boundary = len(state["events"])
    attempts, receipts, recalled = [], [], []
    terminal, error, blocked = "missing", None, False
    for index in range(3):
        try:
            context = context_for(state, current, mode, origin_boundary=origin_boundary, default_id=default_id,
                boundary=boundary, recalled=recalled, receipts=receipts, calls_left=3 - index, cap=cap)
        except ValueError as exc:
            error, blocked = str(exc), True
            break
        decision, calls, failure = _attempt(factory, context, out / f"attempt-{index:03d}", output_tokens, mechanism_only=mechanism_only)
        if not mechanism_only and any(_verified_provider_call(call) and
                (call.get("response") or call.get("error", {})).get("metadata", {}).get("submission_contract") != "final_decision_v1" for call in calls):
            raise ValueError("Unexpected submission contract")
        item = {"index": index, "context": context, "calls": calls, "decision": decision,
                "error": failure, "state_before": deepcopy(state), "event": None, "feedback": None,
                "selected_before": selected_record(state, origin_boundary, default_id)}
        attempts.append(item)
        if decision is None:
            error = failure or "No returned valid decision"
            item["state_after"] = deepcopy(state)
            item["selected_after"] = item["selected_before"]
            break
        action = "text" if decision["kind"] == "final" else decision["tool"]
        shown = {context["current"]["id"], *[e["id"] for e in [*context["recent"], *context["recalled"]]]}
        if context["past_note"] is not None:
            shown.add(context["past_note"]["id"])
        updated_recalled = deepcopy(recalled)
        try:
            if action == "recall_events":
                matches = recall_events(state, decision["arguments"])
                updated_recalled = list({e["id"]: e for e in [*recalled, *matches]}.values())
                event = {"id": current["id"] + f"-a{index}", "kind": "recall_events", "status": "accepted",
                    "body": {"query": decision["arguments"]["query"], "returned_ids": [e["id"] for e in matches]}}
                candidate, end_kind = deepcopy(state), None
                candidate["events"].append(event)
            else:
                candidate, event, end_kind = interpret(state, current, decision, index, shown)
            feedback = {"action": action, "status": "accepted", "event_id": alias_id(event["id"])}
            if action == "record_note":
                feedback.update(selection_requested=decision["arguments"]["keep"], reference_warning=bool(event["body"]["unresolved_refs"] or event["body"]["reference_shape_ignored"]))
            # Both possible memory projections have the same fixed envelope.
            note_projection(candidate["self_record"], event_aliases(candidate))
            note_projection(selected_record(candidate, origin_boundary, default_id), event_aliases(candidate))
            if action == "recall_events" or (end_kind is None and index < 2):
                context_for(candidate, current, mode, origin_boundary=origin_boundary, default_id=default_id,
                    boundary=boundary, recalled=updated_recalled, receipts=[*receipts, feedback], calls_left=max(1, 2 - index), cap=cap)
            store.commit(scope, event["id"], state, candidate)
            state, recalled = candidate, updated_recalled
            if end_kind is not None:
                terminal = end_kind
        except ValueError as exc:
            item["error"] = str(exc)
            event = {"id": current["id"] + f"-a{index}", "kind": "rejected_attempt", "status": "rejected",
                "body": {"action": action, "arguments": deepcopy(decision["arguments"]),
                         "evidence_ids": decision["evidence_ids"], "reason": str(exc)}}
            candidate = deepcopy(state)
            candidate["events"].append(event)
            store.commit(scope, event["id"], state, candidate)
            state = candidate
            feedback = {"action": action, "status": "rejected", "reason": str(exc), "event_id": alias_id(event["id"])}
        receipts.append(feedback)
        item.update(event=event, feedback=feedback, state_after=deepcopy(state),
                    selected_after=selected_record(state, origin_boundary, default_id))
        if terminal != "missing":
            break
        if index == 2:
            terminal = "budget_end"
    if terminal == "missing" and error is None:
        error = "No valid returned outcome"
    after = deepcopy(state)
    after["completed"].append(current["id"])
    after["events"].append({"id": current["id"] + "/outcome", "kind": "opportunity_outcome",
        "body": {"opportunity_id": current["id"], "ended_by": "host_budget" if terminal == "budget_end" else
                 "model" if terminal in ("text", "end") else "host_input_budget" if blocked else "unknown_response"},
        "status": terminal, "error": error})
    store.commit(scope, current["id"] + "/outcome", state, after)
    for item in attempts:
        _write(out / f"attempt-{item['index']:03d}" / "result.json", item)
    return {"current": current, "state_before": before, "state_after": after,
        "origin_boundary": origin_boundary, "default_id": default_id,
        "selected_before": selected_record(before, origin_boundary, default_id),
        "selected_after": selected_record(after, origin_boundary, default_id),
        "attempts": attempts, "calls": [c for a in attempts for c in a["calls"]],
        "terminal": terminal, "error": error, "budget_failed": blocked, "sent_to_user": False}


def slot_path(slot):
    return f"{slot['scope_key']}/{slot['arm']}/slot-{slot['stage']:03d}"


def counts(rows):
    calls = [c for r in rows for c in r["calls"]]
    events = [a["event"] for r in rows for a in r["attempts"] if a["event"]]
    notes = [e for e in events if e["kind"] == "remember_self" and e["status"] == "accepted"]
    return {"positions": len(rows), "calls": len(calls),
        **{kind: sum(r["terminal"] == kind for r in rows) for kind in ("text", "end", "budget_end", "missing")},
        "budget_failures": sum(r["budget_failed"] for r in rows),
        "arrangements": sum(e["kind"] == "arrange" for e in events),
        "changed_arrangements": sum(e["kind"] == "arrange" and e["body"]["before"] != e["body"]["after"] for e in events),
        "notes": len(notes), "keep_new_requests": sum(e["body"]["keep_in_view"] for e in notes),
        "diary_only_requests": sum(not e["body"]["keep_in_view"] for e in notes),
        "selection_requests": sum(e["kind"] == "select_note" for e in events),
        "clear_requests": sum(e["kind"] == "select_note" and e["body"]["note_id"] is None for e in events),
        "recalls": sum(e["kind"] == "recall_events" for e in events),
        "rejected_attempts": sum(e["status"] == "rejected" for e in events), "usage": usage_summary(calls)}


def evaluate_attention(factory, output_dir, *, source_dir, seed=13542, context_bytes=4096,
                       output_tokens=700, mechanism_only=False):
    from .companion_attention_source import load_attention_source

    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Integer seed and positive budgets required")
    source = load_attention_source(source_dir, mechanism_only=mechanism_only)
    origins = {o["scope_key"]: o for o in source["cases"]}
    if len(origins) != 16 or len(source["cases"]) != 16:
        raise ValueError("All sixteen selected source architecture endpoints are required")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    workspace = Path(__file__).resolve().parents[2]
    (root / "protocol-snapshot.md").write_bytes((workspace / "docs/lifespan-protocol.md").read_bytes())
    _write(root / "source-data.json", source)
    verifier_files = {}
    for relative, value in source["verification"].get("verifier_files", {}).items():
        path = (workspace / relative).resolve()
        if not (path.is_relative_to(workspace / "scripts") or path.is_relative_to(workspace / "src/experience_loops")) or space.sha(path) != value:
            raise ValueError("Trusted verifier changed after source loading")
        target = root / "source-verifier" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        verifier_files[target.relative_to(root).as_posix()] = value
    targets = {key: ("A2", "B2", "C2", "B2")[i % 4] for i, key in enumerate(origins)}
    rng = random.Random(seed)
    shared = [{"scope_key": key, "arm": "shared", "stage": 0, "target": targets[key]} for key in origins]
    later = [{"scope_key": key, "arm": arm, "stage": 1, "target": targets[key]} for key in origins for arm in ARMS]
    rng.shuffle(shared)
    rng.shuffle(later)
    schedule = shared + later
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {"task_version": "companion_attention_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT, "submission_contract": "final_decision_v1",
        "seed": seed, "seed_meaning": "host order only", "context_bytes": context_bytes,
        "note_text_bytes": 384, "remembered_note_bytes": 512, "output_tokens_hint": output_tokens, "output_hard_limit": False,
        "planned_positions": 48, "max_model_calls": 144, "max_calls_per_slot": 3, "arms": list(ARMS), "targets": targets,
        "source_sha256": code, "artifact_sha256": artifacts, "source_verifier_snapshots": verifier_files,
        "source_data_sha256": space.sha(root / "source-data.json"), "run_order_sha256": space.sha(root / "run-order.json"),
        "protocol_sha256": space.sha(root / "protocol-snapshot.md"), "instructions": INSTRUCTIONS, "tools": TOOLS,
        "source_cohort": "All sixteen prior self_record endpoints, including retained missing outcomes; no success filtering.",
        "memory": "Every note enters diary. keep=true requests selected-pointer replacement; false leaves selection intact. select_note can choose any actual own note or clear it. Initial pointer is the source's latest note, a host default, not counted as agent choice.",
        "comparison": "Same actual shared checkpoint forked. Later selected/latest display at most one complete note under the same512-byte envelope, using neutral past_note. Identical or empty selections remain in all analyses; no forced divergence.",
        "identifiers": "All structural event IDs shown to the actor use opaque aliases. Original utterances are never rewritten; original IDs remain in host state and source bindings.",
        "window": "All prior events leave recent input at each opportunity; current board and one memory projection remain. Current-slot events and optional full-content event projections are shared affordances.",
        "termination": "All three calls have the same menu. A valid third action commits and the host records budget_end, not an autonomous end or a missing provider reply. End accepts annotation/refs without executing them.",
        "limits": "Host-scheduled short interaction, four older origins, nonblind interpretation; no ideal emotion, compliance or refusal score, no subjective-experience proof."})
    store = space.SpaceStore(root / "stores/attention.sqlite", allow_budget_end=True)
    origin_meta, shared_inputs = {}, {}
    for key, origin in origins.items():
        store.seed(key + "/shared", origin["state"])
        origin_meta[key] = {"boundary": len(origin["state"]["events"]),
            "default_id": None if origin["state"]["self_record"] is None else origin["state"]["self_record"]["id"]}
        state, meta = origin["state"], origin_meta[key]
        try:
            ctx = context_for(state, current_for(origin["case_id"], 0, targets[key]), "shared",
                origin_boundary=meta["boundary"], default_id=meta["default_id"], boundary=len(state["events"]),
                recalled=[], receipts=[], calls_left=3, cap=context_bytes)
            shared_inputs[key] = {"context": ctx, "sha256": space.digest(ctx), "error": None}
        except ValueError as exc:
            shared_inputs[key] = {"context": None, "sha256": None, "error": str(exc)}
    _write(root / "shared-inputs.json", shared_inputs)
    rows, forks, preflights, relations = [], {}, {}, {}
    for slot in schedule:
        key, arm, stage = slot["scope_key"], slot["arm"], slot["stage"]
        meta = origin_meta[key]
        if stage == 1 and not preflights:
            for fork_key, fork in forks.items():
                state, metadata = fork["state"], origin_meta[fork_key]
                aliases = event_aliases(state)
                selected = selected_record(state, metadata["boundary"], metadata["default_id"])
                latest = state["self_record"]
                relations[fork_key] = {"selected_id": None if selected is None else selected["id"],
                    "latest_id": None if latest is None else latest["id"], "same_record": selected == latest,
                    "same_text": (None if selected is None else selected["body"]["text"]) == (None if latest is None else latest["body"]["text"]),
                    "selected_empty": selected is None, "latest_empty": latest is None,
                    "initial_default_id": metadata["default_id"], "initial_default_is_agent_choice": False}
                pair = []
                for treatment in ARMS:
                    scope = fork_key + "/" + treatment
                    store.seed(scope, state)
                    try:
                        ctx = context_for(state, current_for(origins[fork_key]["case_id"], 1, targets[fork_key]), treatment,
                            origin_boundary=metadata["boundary"], default_id=metadata["default_id"], boundary=len(state["events"]),
                            recalled=[], receipts=[], calls_left=3, cap=context_bytes)
                        preflights[scope] = {"context": ctx, "sha256": space.digest(ctx), "error": None}
                    except ValueError as exc:
                        preflights[scope] = {"context": None, "sha256": None, "error": str(exc)}
                    pair.append(preflights[scope]["context"])
                if all(c is not None for c in pair) and {**pair[0], "past_note": None} != {**pair[1], "past_note": None}:
                    raise ValueError("First paired inputs differ beyond the declared note projection")
            _write(root / "forks.json", forks)
            _write(root / "initial-inputs.json", preflights)
            _write(root / "selection-relations.json", relations)
        row = {**slot, **run_slot(factory, root / slot_path(slot), store=store, scope=key + "/" + arm,
            current=current_for(origins[key]["case_id"], stage, slot["target"]), mode=arm,
            origin_boundary=meta["boundary"], default_id=meta["default_id"], cap=context_bytes,
            output_tokens=output_tokens, mechanism_only=mechanism_only)}
        expected = shared_inputs[key] if stage == 0 else preflights[key + "/" + arm]
        if row["calls"] and row["calls"][0]["context"] != expected["context"]:
            raise ValueError("Actual first input differs from frozen preflight")
        relative = slot_path(slot) + "/result.json"
        _write(root / relative, row)
        if stage == 0:
            forks[key] = {"state": row["state_after"], "result": relative, "sha256": space.sha(root / relative)}
        rows.append(row)
        _write(root / "progress.json", {"finished_positions": len(rows), "planned_positions": 48,
                                       "calls": sum(len(r["calls"]) for r in rows)})
    calls = [c for row in rows for c in row["calls"]]
    verified = sum(_verified_provider_call(c) for c in calls)
    if not all(space.sha(Path(source_dir) / path) == value for path, value in source["source_files"].items()):
        raise ValueError("Actual source changed during the study")
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(calls)
        and all(r["terminal"] != "missing" for r in rows) else "incomplete_luna_pilot",
        "finished_positions": len(rows), "calls": len(calls), "verified_luna_responses": verified,
        "all": counts(rows), "shared": counts([r for r in rows if r["stage"] == 0]),
        "by_arm": {arm: counts([r for r in rows if r["arm"] == arm]) for arm in ARMS},
        "shared_selection_relations": {"same_record": sum(r["same_record"] for r in relations.values()),
            "same_text": sum(r["same_text"] for r in relations.values()), "selected_empty": sum(r["selected_empty"] for r in relations.values())},
        "max_context_bytes": max((space.size(c["context"]) for c in calls), default=0), "source_unchanged": True,
        "errors": [{"path": slot_path(r), "error": r["error"]} for r in rows if r["error"]],
        "limits": ["Sixteen endpoints share four older origins; not independent selves.",
            "Selected and latest may be identical. Do not condition the main comparison on successful choices or forced divergence.",
            "The initial selected pointer is a host-inherited latest note, not a newly expressed agent preference.",
            "Current board is external state memory, and current-note display is information provision, not proof of feeling.",
            "Memory choice matters to the user goal only if connected to actual subsequent self-directed activity or reasoned revision; storage alone is insufficient.",
            "All opportunities/window exits are host-scheduled. No claim of autonomous scheduling or long elapsed companionship.",
            "Fiction, metaphor, approximation, changing mind and ending are valid; past-event claims and actual actions are reviewed separately.",
            "No extra experimental grader or human rating; semantic review is nonblind and evidence-bound."]}
    _write(root / "summary.json", summary)
    return summary
