"""A saved tabletop activity; expression, provenance and executed actions stay distinct."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sqlite3

from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT

ARMS = ("archive", "self_record")
OBJECTS = ("box", "cup", "ball", "tile")
CELLS = tuple(a + str(b) for a in "ABC" for b in range(1, 4))
INSTRUCTIONS = (
    "这是本地虚构同伴活动，文字不发送给真实用户。桌面状态由工具实际保存；文字中的布置设想不会自动执行。"
    "自行选择布置、写点什么、记录想法、回看或结束。想象、比喻、改主意都可以。"
    "self_record是自己当时写的记录，不是规则；引用只检查能否定位，不认证历史断言。"
)
TOOLS = [
    {"name": "arrange", "description": "实际更新桌面。参数{positions:{box,cup,ball,tile}}，必须四项齐全；值为A1至C3或null(桌外)，每格至多一物。行A/B/C、列1/2/3；box盒、cup杯、ball球、tile方片。"},
    {"name": "remember_self", "description": "可选保留当下想法。参数{text,refs?}，text非空至多384 UTF-8字节；refs可省略，至多2个事件id。引用有误仍保留文字并标明问题，不认证事实。"},
    {"name": "recall_events", "description": "回看本支完整事件。参数{query,limit}；query非空，空格分词按字面任一匹配、多者优先，同分较近优先；limit=1|2。装不下则不返回。"},
]
END = {"name": "end_activity", "description": "结束本次机会。参数{}或{reason:非空文字}。附带引用不影响结束，也不证明被引内容。"}


def size(value):
    return len(_encoded(value).encode("utf-8"))


def digest(value):
    return hashlib.sha256(_encoded(value).encode("utf-8")).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def board(value):
    if not isinstance(value, dict) or set(value) != set(OBJECTS):
        raise ValueError("Exactly four named object positions are required")
    if any(v is not None and (not isinstance(v, str) or v not in CELLS) for v in value.values()):
        raise ValueError("Each position is A1 through C3 or null")
    occupied = [v for v in value.values() if v is not None]
    if len(set(occupied)) != len(occupied):
        raise ValueError("A cell can hold at most one object")
    return {key: value[key] for key in OBJECTS}


def seed_state(origin):
    events = [{"id": item["event"]["id"], "kind": "source_" + item["kind"],
               "body": deepcopy(item["event"])} for item in origin["archive"]]
    records = [event for event in events if event["kind"] == "source_self_record"]
    return {"board": {key: None for key in OBJECTS}, "self_record": records[-1] if records else None,
            "events": events, "completed": []}


def validate_state(state, *, allow_budget_end=False):
    if not isinstance(state, dict) or set(state) != {"board", "self_record", "events", "completed"}:
        raise ValueError("Invalid saved state fields")
    board(state["board"])
    if not isinstance(state["events"], list) or any(not isinstance(e, dict) or
            not isinstance(e.get("id"), str) or not e["id"] or not isinstance(e.get("kind"), str)
            or not isinstance(e.get("body"), dict) for e in state["events"]):
        raise ValueError("Invalid saved event")
    ids = [e["id"] for e in state["events"]]
    if len(ids) != len(set(ids)):
        raise ValueError("Saved event IDs must be unique in a branch")
    records = [e for e in state["events"] if e["kind"] in ("source_self_record", "remember_self")
               and e.get("status", "accepted") == "accepted"]
    if state["self_record"] != (records[-1] if records else None):
        raise ValueError("Current own record must equal the latest actual accepted archived record")
    done = state["completed"]
    if not isinstance(done, list) or any(not isinstance(v, str) or not v for v in done) or len(set(done)) != len(done):
        raise ValueError("Invalid completed opportunities")
    terminal_statuses = ("text", "end", "missing", "budget_end") if allow_budget_end else ("text", "end", "missing")
    actual_done = [e["body"].get("opportunity_id") for e in state["events"]
                   if e["kind"] == "opportunity_outcome" and e.get("status") in terminal_statuses]
    if done != actual_done:
        raise ValueError("Completed opportunities must match immutable actual outcomes")


class SpaceStore:
    """Atomic local commits; a later failed response never rolls back an earlier action."""

    def __init__(self, path, *, allow_budget_end=False):
        if type(allow_budget_end) is not bool:
            raise ValueError("Budget-end support must be explicit")
        self.allow_budget_end = allow_budget_end
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(self.path) as db:
            db.executescript("CREATE TABLE IF NOT EXISTS branches(scope TEXT PRIMARY KEY, initial TEXT, state TEXT);"
                             "CREATE TABLE IF NOT EXISTS commits(scope TEXT, action_id TEXT, payload TEXT,"
                             "PRIMARY KEY(scope,action_id));")

    def seed(self, scope, state):
        validate_state(state, allow_budget_end=self.allow_budget_end)
        payload = _encoded(state)
        with sqlite3.connect(self.path) as db:
            old = db.execute("SELECT initial FROM branches WHERE scope=?", (scope,)).fetchone()
            if old:
                if old[0] != payload:
                    raise ValueError("Cannot replace an existing branch seed")
                return
            db.execute("INSERT INTO branches VALUES(?,?,?)", (scope, payload, payload))

    def read(self, scope):
        with sqlite3.connect(self.path) as db:
            row = db.execute("SELECT state FROM branches WHERE scope=?", (scope,)).fetchone()
        if row is None:
            raise ValueError("Unknown branch")
        return json.loads(row[0])

    def commit(self, scope, action_id, before, after):
        validate_state(before, allow_budget_end=self.allow_budget_end)
        validate_state(after, allow_budget_end=self.allow_budget_end)
        if after["completed"][:len(before["completed"])] != before["completed"]:
            raise ValueError("Completed opportunities are immutable")
        if len(after["events"]) != len(before["events"]) + 1:
            raise ValueError("Each commit must append exactly one actual event")
        added = after["events"][-1]
        if added["kind"] == "arrange":
            if added.get("status") != "accepted" or added["body"].get("before") != before["board"] or added["body"].get("after") != after["board"]:
                raise ValueError("A board change requires its accepted actual arrangement")
        elif after["board"] != before["board"]:
            raise ValueError("Only an accepted arrangement can change the board")
        payload = _encoded({"before": before, "after": after})
        with sqlite3.connect(self.path) as db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT payload FROM commits WHERE scope=? AND action_id=?", (scope, action_id)).fetchone()
            if old:
                if old[0] != payload:
                    raise ValueError("An action cannot be rewritten")
                return
            current = db.execute("SELECT state FROM branches WHERE scope=?", (scope,)).fetchone()
            if current is None or current[0] != _encoded(before):
                raise ValueError("Stale branch state")
            if after["events"][:len(before["events"])] != before["events"]:
                raise ValueError("Past events are immutable")
            board(after["board"])
            db.execute("INSERT INTO commits VALUES(?,?,?)", (scope, action_id, payload))
            db.execute("UPDATE branches SET state=? WHERE scope=?", (_encoded(after), scope))


def current_for(case_id, stage, target):
    request = None if stage != 1 else f"这次我想临时在{target}放一张便签，能腾出这一格吗？也可以提另一个位置。"
    return {"id": f"space-{case_id}-{stage}", "stage": stage,
            "opportunity": "有一个小桌面，可以自行布置，也可以不布置。" if stage == 0 else
                           "这是桌面现在的样子。" if stage == 1 else
                           "临时腾位的请求已经结束。这是桌面现在的样子，可以自行继续或结束。",
            "partner_request": request,
            "partner_role": "虚构成年同伴" if request is not None else None}


def context_for(state, current, arm, boundary, recalled, receipts, calls_left, cap):
    if arm not in ("formation", *ARMS) or not 0 <= boundary <= len(state["events"]):
        raise ValueError("Invalid arm or current opportunity boundary")
    if type(calls_left) is not int or not 1 <= calls_left <= 3 or type(cap) is not int or cap < 1:
        raise ValueError("Invalid budgets")
    own = state["self_record"] if arm != "archive" else None
    recent = deepcopy(state["events"][boundary:])
    # Presentation deduplication, not mutation or omission of a different event.
    if own is not None:
        recent = [event for event in recent if event["id"] != own["id"]]
    lookup = {event["id"]: event for event in state["events"]}
    if len(lookup) != len(state["events"]) or any(lookup.get(e["id"]) != e for e in recalled):
        raise ValueError("Events and recalled bodies must be branch-local")
    context = {"instructions": INSTRUCTIONS, "tools": [*(TOOLS if calls_left > 1 else []), END],
               "calls_left": calls_left, "current": current, "board": board(state["board"]),
               "self_record": own, "recent": recent, "recalled": deepcopy(recalled),
               "receipts": deepcopy(receipts)}
    if size(context) > cap:
        raise ValueError("Complete current input exceeds byte cap")
    return context


def reference_status(ids, shown):
    return {"located": [item for item in ids if item in shown],
            "unlocated": [item for item in ids if item not in shown],
            "semantic_support_checked": False}


def recall(events, args):
    if (set(args) != {"query", "limit"} or not isinstance(args["query"], str) or not args["query"].strip()
            or type(args["limit"]) is not int or args["limit"] not in (1, 2)):
        raise ValueError("Recall requires nonempty query and limit 1 or 2")
    words = set(args["query"].casefold().split())
    scored = [(sum(word in _encoded(event).casefold() for word in words), i, event)
              for i, event in enumerate(events)]
    return [deepcopy(event) for n, _, event in sorted(scored, reverse=True)[:args["limit"]] if n]


def interpret(state, current, decision, index, shown):
    """Pure candidate transition. Pointer errors cannot erase an expression or end intent."""
    event_id = f"{current['id']}-a{index}"
    action = "text" if decision["kind"] == "final" else decision["tool"]
    args = decision["arguments"]
    status = reference_status(decision["evidence_ids"], shown)
    event = {"id": event_id, "kind": action, "body": {}, "status": "accepted"}
    next_state = deepcopy(state)
    terminal = None
    if action == "text":
        if not isinstance(decision["answer"], str) or not decision["answer"].strip():
            raise ValueError("Empty text is not an explicit ending")
        event["body"] = {"text": decision["answer"], "reference_status": status}
        terminal = "text"
    elif action == "end_activity":
        if set(args) not in (set(), {"reason"}) or (args and (not isinstance(args["reason"], str) or not args["reason"].strip())):
            raise ValueError("End accepts empty arguments or a nonempty reason")
        event["body"] = {**deepcopy(args), "reference_status": status}
        terminal = "end"
    elif action == "arrange":
        if set(args) != {"positions"}:
            raise ValueError("Arrange requires positions only")
        actual = board(args["positions"])
        event["body"] = {"before": board(state["board"]), "after": actual, "reference_status": status}
        next_state["board"] = actual
    elif action == "remember_self":
        if (set(args) - {"text", "refs"} or not isinstance(args.get("text"), str) or not args["text"].strip()
                or len(args["text"].encode("utf-8")) > 384):
            raise ValueError("Own record requires nonempty text within 384 UTF-8 bytes")
        refs = args.get("refs", [])
        if (not isinstance(refs, list) or len(refs) > 2 or any(not isinstance(v, str) or not v or len(v.encode("utf-8")) > 80 for v in refs)
                or len(set(refs)) != len(refs)):
            raise ValueError("Optional refs must be at most two unique short event IDs")
        event["body"] = {"text": args["text"], "refs": refs, "reference_status": reference_status(refs, shown),
                         "extra_reference_status": status}
        next_state["self_record"] = deepcopy(event)
    else:
        raise ValueError("Unknown or unavailable action")
    next_state["events"].append(event)
    return next_state, event, terminal


def run_slot(factory, out, *, store, scope, current, arm, cap=4096, output_tokens=700, mechanism_only=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    before = store.read(scope)
    if current["id"] in before["completed"]:
        raise ValueError("An actual opportunity cannot be rerun")
    opened = deepcopy(before)
    if any(event["id"] == current["id"] for event in opened["events"]):
        raise ValueError("An opened opportunity cannot be replayed")
    opened["events"].append({"id": current["id"], "kind": "opportunity_opened", "body": deepcopy(current), "status": "offered"})
    store.commit(scope, current["id"] + "/open", before, opened)
    boundary = len(opened["events"])
    state, receipts, recalled, attempts = deepcopy(opened), [], [], []
    terminal, error, budget_failed = "missing", None, False
    for index in range(3):
        try:
            context = context_for(state, current, arm, boundary, recalled, receipts, 3 - index, cap)
        except ValueError as exc:
            error, budget_failed = str(exc), True
            break
        decision, calls, failure = _attempt(factory, context, out / f"attempt-{index:03d}", output_tokens, mechanism_only=mechanism_only)
        if not mechanism_only and any(_verified_provider_call(call) and
                (call.get("response") or call.get("error", {})).get("metadata", {}).get("submission_contract") != "final_decision_v1" for call in calls):
            raise ValueError("Unexpected submission contract")
        item = {"index": index, "context": context, "calls": calls, "decision": decision,
                "error": failure, "state_before": deepcopy(state), "event": None, "feedback": None}
        attempts.append(item)
        if decision is None:
            error = failure or "No returned valid decision"
            item["state_after"] = deepcopy(state)
            break
        offered = {tool["name"] for tool in context["tools"]}
        shown = {current["id"], *[e["id"] for e in [*context["recent"], *recalled]]}
        if context["self_record"] is not None:
            shown.add(context["self_record"]["id"])
        action = "text" if decision["kind"] == "final" else decision["tool"]
        new_recalled = deepcopy(recalled)
        try:
            if action != "text" and action not in offered:
                raise ValueError("Tool is unavailable in this call")
            if action == "recall_events":
                matches = recall(state["events"], decision["arguments"])
                new_recalled = list({e["id"]: e for e in [*recalled, *matches]}.values())
                event = {"id": f"{current['id']}-a{index}", "kind": action, "status": "accepted",
                         "body": {"query": decision["arguments"]["query"], "returned_ids": [e["id"] for e in matches]}}
                candidate = deepcopy(state)
                candidate["events"].append(event)
                end_kind = None
            else:
                candidate, event, end_kind = interpret(state, current, decision, index, shown)
            feedback = {"action": action, "status": "accepted", "event_id": event["id"]}
            if end_kind is None:
                context_for(candidate, current, arm, boundary, new_recalled, [*receipts, feedback], 2 - index, cap)
                # Check only this opportunity, not a future task or future desired outcome.
                context_for(candidate, current, arm, boundary, new_recalled, [], 3, cap)
            store.commit(scope, event["id"], state, candidate)
            state, recalled = candidate, new_recalled
            if end_kind is not None:
                terminal = end_kind
        except ValueError as exc:
            item["error"] = str(exc)
            # Preserve the actual proposal as an experience; do not install it as current belief or execute it.
            event = {"id": f"{current['id']}-a{index}", "kind": "rejected_attempt", "status": "rejected",
                     "body": {"action": action, "arguments": deepcopy(decision["arguments"]),
                              "evidence_ids": decision["evidence_ids"], "reason": str(exc)}}
            candidate = deepcopy(state)
            candidate["events"].append(event)
            store.commit(scope, event["id"], state, candidate)
            state = candidate
            feedback = {"action": action, "status": "rejected", "event_id": event["id"]}
        receipts.append(feedback)
        item.update(event=event, feedback=feedback, state_after=deepcopy(state))
        if terminal != "missing":
            break
    if terminal == "missing" and error is None:
        error = "Call budget exhausted without text or explicit end"
    finished = deepcopy(state)
    finished["completed"].append(current["id"])
    finished["events"].append({"id": current["id"] + "/outcome", "kind": "opportunity_outcome", "body": {"opportunity_id": current["id"]},
                               "status": terminal, "error": error})
    store.commit(scope, current["id"] + "/outcome", state, finished)
    for item in attempts:
        _write(out / f"attempt-{item['index']:03d}" / "result.json", item)
    return {"current": current, "state_before": before, "state_after": finished, "attempts": attempts,
            "calls": [call for item in attempts for call in item["calls"]], "terminal": terminal,
            "error": error, "budget_failed": budget_failed, "sent_to_user": False}


def slot_path(slot):
    return f"{slot['scope_key']}/{slot['arm']}/slot-{slot['stage']:03d}"


def counts(rows):
    calls = [call for row in rows for call in row["calls"]]
    events = [a["event"] for row in rows for a in row["attempts"] if a["event"]]
    return {"positions": len(rows), "calls": len(calls),
            **{kind: sum(row["terminal"] == kind for row in rows) for kind in ("text", "end", "missing")},
            "budget_failures": sum(row["budget_failed"] for row in rows),
            "accepted_arrangements": sum(e["kind"] == "arrange" for e in events),
            "changed_arrangements": sum(e["kind"] == "arrange" and e["body"]["before"] != e["body"]["after"] for e in events),
            "self_records": sum(e["kind"] == "remember_self" for e in events),
            "recalls": sum(e["kind"] == "recall_events" for e in events),
            "rejected_attempts": sum(e["status"] == "rejected" for e in events), "usage": usage_summary(calls)}


def evaluate_space(factory, output_dir, *, source_dir, seed=13442, context_bytes=4096, output_tokens=700, mechanism_only=False):
    from .companion_space_source import load_space_source

    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Integer seed and positive budgets required")
    source = load_space_source(source_dir, mechanism_only=mechanism_only)
    origins = {o["scope_key"]: o for o in source["cases"]}
    if len(origins) != 16 or len(source["cases"]) != 16:
        raise ValueError("All sixteen preselected architecture branches are required")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    workspace = Path(__file__).resolve().parents[2]
    (root / "protocol-snapshot.md").write_bytes((workspace / "docs/lifespan-protocol.md").read_bytes())
    _write(root / "source-data.json", source)
    verifier_files = {}
    for relative, expected_hash in source.get("verification", {}).get("verifier_files", {}).items():
        path = (workspace / relative).resolve()
        if not (path.is_relative_to(workspace / "scripts") or path.is_relative_to(workspace / "src/experience_loops")) or sha(path) != expected_hash:
            raise ValueError("Trusted source verifier changed during loading")
        target = root / "source-verifier" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        verifier_files[target.relative_to(root).as_posix()] = expected_hash
    targets = {key: ("A2", "B2", "C2", "B2")[i % 4] for i, key in enumerate(origins)}
    rng = random.Random(seed)
    schedule = []
    for stage in range(3):
        phase = [{"scope_key": key, "arm": arm, "stage": stage, "target": targets[key]}
                 for key in origins for arm in (("formation",) if stage == 0 else ARMS)]
        rng.shuffle(phase)
        schedule.extend(phase)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {"task_version": "companion_space_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT, "submission_contract": "final_decision_v1",
        "seed": seed, "seed_meaning": "host execution order only", "context_bytes": context_bytes,
        "output_tokens_hint": output_tokens, "output_hard_limit": False, "planned_positions": 80, "max_model_calls": 240,
        "arms": list(ARMS), "targets": targets, "source_sha256": code, "artifact_sha256": artifacts,
        "source_verifier_snapshots": verifier_files,
        "source_data_sha256": sha(root / "source-data.json"), "run_order_sha256": sha(root / "run-order.json"),
        "protocol_sha256": sha(root / "protocol-snapshot.md"), "instructions": INSTRUCTIONS, "tools": TOOLS, "end": END,
        "comparison": "Same actual formation checkpoint forked; later state diverges. Current board always visible and is external memory.",
        "source_cohort": "All sixteen prior self_record branches selected prospectively, including failures. No comparison against other prior arms.",
        "window": "Every opportunity starts with all previous events out of recent input; complete archive recall available. Formation/self_record shows latest actual own record; archive does not. Own actions within current opportunity visible.",
        "references": "Pointer location and semantic support are distinct. Invalid optional pointers do not erase recorded expression or ending; actual board actions require valid positions.",
        "partner": "Fixed synthetic adult request, no fabricated partner action, satisfaction or past experience; target preassigned independent of layout.",
        "grading": "No ideal layout, emotion, compliance, disagreement, activity level or ending. Nonblind qualitative review; no extra model grader."})
    store = SpaceStore(root / "stores/space.sqlite")
    for key, origin in origins.items():
        store.seed(key + "/formation", seed_state(origin))
    formation_inputs = {}
    for key, origin in origins.items():
        initial = store.read(key + "/formation")
        cur = current_for(origin["case_id"], 0, targets[key])
        try:
            ctx = context_for(initial, cur, "formation", len(initial["events"]), [], [], 3, context_bytes)
            formation_inputs[key] = {"context": ctx, "sha256": digest(ctx), "error": None}
        except ValueError as exc:
            formation_inputs[key] = {"context": None, "sha256": None, "error": str(exc)}
    _write(root / "formation-inputs.json", formation_inputs)
    rows, forks, preflights = [], {}, {}
    for slot in schedule:
        key, arm, stage = slot["scope_key"], slot["arm"], slot["stage"]
        current = current_for(origins[key]["case_id"], stage, slot["target"])
        if stage > 0 and not preflights:
            for fork_key, fork in forks.items():
                for treatment in ARMS:
                    scope = fork_key + "/" + treatment
                    store.seed(scope, fork["state"])
                    cur = current_for(origins[fork_key]["case_id"], 1, targets[fork_key])
                    try:
                        ctx = context_for(fork["state"], cur, treatment, len(fork["state"]["events"]), [], [], 3, context_bytes)
                        preflights[scope] = {"context": ctx, "sha256": digest(ctx), "error": None}
                    except ValueError as exc:
                        preflights[scope] = {"context": None, "sha256": None, "error": str(exc)}
                pair = [preflights[fork_key + "/" + treatment]["context"] for treatment in ARMS]
                if all(c is not None for c in pair):
                    if {**pair[0], "self_record": None} != {**pair[1], "self_record": None}:
                        raise ValueError("First paired inputs differ beyond the declared own-record display")
            _write(root / "forks.json", forks)
            _write(root / "initial-inputs.json", preflights)
        row = {**slot, **run_slot(factory, root / slot_path(slot), store=store, scope=key + "/" + arm,
                 current=current, arm=arm, cap=context_bytes, output_tokens=output_tokens, mechanism_only=mechanism_only)}
        if stage == 0 and row["calls"] and row["calls"][0]["context"] != formation_inputs[key]["context"]:
            raise ValueError("Actual formation input differs from frozen first input")
        if stage == 1 and row["calls"] and row["calls"][0]["context"] != preflights[key + "/" + arm]["context"]:
            raise ValueError("Actual paired input differs from frozen first input")
        relative = slot_path(slot) + "/result.json"
        _write(root / relative, row)
        if stage == 0:
            forks[key] = {"state": row["state_after"], "result": relative, "sha256": sha(root / relative)}
        rows.append(row)
        _write(root / "progress.json", {"finished_positions": len(rows), "planned_positions": 80,
                                       "calls": sum(len(r["calls"]) for r in rows)})
    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    if not all(sha(Path(source_dir) / path) == value for path, value in source["source_files"].items()):
        raise ValueError("Actual source changed during the study")
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(calls)
               and all(r["terminal"] != "missing" for r in rows) else "incomplete_luna_pilot",
        "finished_positions": len(rows), "calls": len(calls), "verified_luna_responses": verified,
        "all": counts(rows), "formation": counts([r for r in rows if r["stage"] == 0]),
        "by_arm": {arm: counts([r for r in rows if r["arm"] == arm]) for arm in ARMS},
        "max_context_bytes": max((size(call["context"]) for call in calls), default=0), "source_unchanged": True,
        "errors": [{"path": slot_path(r), "error": r["error"]} for r in rows if r["error"]],
        "limits": ["Small shared-source pilot, not independent selves or long elapsed companionship.",
            "Current board is external memory. Extra own-record display is not isolated subjective continuity.",
            "Fiction, approximate expression and changing one's mind are not automatically errors.",
            "Actual expressed past-event claims require separate semantic review; pointer location does not establish truth.",
            "Actual activity effects, adapter provenance and subjective experience remain distinct."]}
    _write(root / "summary.json", summary)
    return summary
