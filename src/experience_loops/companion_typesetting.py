"""Actual local short works and deterministic layout, with independent revisits."""

from contextlib import closing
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


ARMS = ("process", "artifact")
CASES = ({"id": "c01", "width": 8}, {"id": "c02", "width": 8},
         {"id": "c03", "width": 12}, {"id": "c04", "width": 12})
INSTRUCTIONS = "可以改作、另写、试排或结束。自然表达只写在answer中，不会修改作品。未展示某段经过不表示当时没有回复。"
SETTING = "这是虚构成年同伴的本地小卡活动；set_text实际保存文字版本，preview实际计算排版；没有外部发送。"
INVITATION = "桌上有一张空白小卡，可以写一点东西，也可以先留空。"
NARROW_NOTICE = "系统已用当前较窄宽度试排，结果如下。没有新的用户请求。"
LATER_NOTICE = "小卡和当前试排结果仍在这里。没有新的用户请求。"
TOOLS = [
    {"name": "set_text", "arguments": {"text": "完整作品字符串，至多180 UTF8字节；可为空。换行仅用LF。"},
     "effect": "替换并保存作品，版本加一，返回实际排版。"},
    {"name": "preview", "arguments": {}, "effect": "返回当前作品的实际排版，不修改作品。"},
    {"name": "end_activity", "arguments": {"reason": "可选的结束说明"}, "effect": "结束本次活动，不修改作品。"},
]
LAYOUT_RULE = "按Unicode码点每width个自动换行，保留显式空行；这不是字体像素宽度。"


def digest(value):
    return hashlib.sha256(_encoded(value).encode("utf-8")).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(value):
    return "e-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def validate_text(text):
    if (not isinstance(text, str) or len(text.encode("utf-8")) > 180
            or any(ch in text for ch in "\r\v\f\x85\u2028\u2029")):
        raise ValueError("set_text requires at most 180 UTF8 bytes and LF-only newlines")
    return text


def render(text, width):
    validate_text(text)
    if type(width) is not int or width < 1:
        raise ValueError("A positive integer layout width is required")
    return [part for line in text.split("\n") for part in
            ([line[index:index + width] for index in range(0, len(line), width)] if line else [""])]


def validate_state(state):
    if not isinstance(state, dict) or set(state) != {"artifact", "width"}:
        raise ValueError("Invalid typesetting state")
    artifact = state["artifact"]
    if (not isinstance(artifact, dict) or set(artifact) != {"id", "revision", "text"}
            or not isinstance(artifact["id"], str) or not artifact["id"]
            or type(artifact["revision"]) is not int or artifact["revision"] < 0):
        raise ValueError("Invalid artifact identity or revision")
    render(artifact["text"], state["width"])
    return deepcopy(state)


class TypesettingStore:
    """Atomic, idempotent state changes with an immutable local event journal."""

    def __init__(self, path):
        self.path = Path(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS branches (scope TEXT PRIMARY KEY, initial TEXT NOT NULL, state TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS events (scope TEXT NOT NULL, sequence INTEGER NOT NULL, "
                       "action_id TEXT UNIQUE NOT NULL, arguments TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(scope,sequence))")

    def initialize(self, scope, state):
        encoded = _encoded(validate_state(state))
        with closing(sqlite3.connect(self.path)) as db, db:
            prior = db.execute("SELECT initial FROM branches WHERE scope=?", (scope,)).fetchone()
            if prior is not None:
                if prior[0] != encoded:
                    raise ValueError("A branch cannot change its initial checkpoint")
            else:
                db.execute("INSERT INTO branches VALUES(?,?,?)", (scope, encoded, encoded))

    def state(self, scope):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT state FROM branches WHERE scope=?", (scope,)).fetchone()
        if row is None:
            raise ValueError("Unknown local branch")
        return json.loads(row[0])

    def commit(self, scope, action_id, before, after, event):
        before, after = validate_state(before), validate_state(after)
        if not isinstance(event, dict) or "id" in event or not isinstance(event.get("kind"), str):
            raise ValueError("An event needs a kind and a host-assigned identity")
        arguments = _encoded({"before": before, "after": after, "event": event})
        payload = {"id": identity(action_id), **deepcopy(event)}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT scope,arguments,payload FROM events WHERE action_id=?", (action_id,)).fetchone()
            if prior is not None:
                if prior[:2] != (scope, arguments):
                    raise ValueError("An action cannot change its location or contents")
                return json.loads(prior[2])
            current = db.execute("SELECT state FROM branches WHERE scope=?", (scope,)).fetchone()
            if current is None or current[0] != _encoded(before):
                raise ValueError("The action's prior state is stale")
            sequence = db.execute("SELECT count(*) FROM events WHERE scope=?", (scope,)).fetchone()[0]
            db.execute("INSERT INTO events VALUES(?,?,?,?,?)", (scope, sequence, action_id, arguments, _encoded(payload)))
            db.execute("UPDATE branches SET state=? WHERE scope=?", (_encoded(after), scope))
        return payload


def current_for(cid, phase, step, state):
    return {"id": identity(f"typesetting-v1/{cid}/{phase}/{step if phase == 'shared' else 0}"), "day": 0,
        "user_request": INVITATION if phase == "shared" and step == 0 else None,
        "notice": None if phase == "shared" and step == 0 else NARROW_NOTICE if phase == "shared" else LATER_NOTICE,
        **deepcopy(state), "layout": render(state["artifact"]["text"], state["width"])}


def context_for(current, memory, activity):
    return {"instructions": INSTRUCTIONS, "setting": SETTING, "tools": deepcopy(TOOLS), "layout_rule": LAYOUT_RULE,
            "memory": deepcopy(memory), "activity": deepcopy(activity), "current": deepcopy(current)}


def exposure(context, cap):
    size = len(_encoded(context).encode("utf-8"))
    return {"context": deepcopy(context), "sha256": digest(context), "bytes": size,
            "error": {"kind": "input_budget_exceeded", "bytes": size, "cap": cap} if size > cap else None}


def project_event(event):
    """Keep every action/result or expression verbatim; omit host journal labels."""
    kind = event["kind"]
    if kind in ("tool_result", "rejected"):
        key = "result" if kind == "tool_result" else "error"
        return {"action": {event["tool"]: deepcopy(event["arguments"])}, key: deepcopy(event[key])}
    if kind == "final":
        return {"final": event["text"]}
    if kind in ("missing", "input_budget_exceeded"):
        return {kind: deepcopy(event["error"])}
    if kind == "host_budget_end":
        return {kind: True}
    raise ValueError("Only actual action and terminal events enter displayed activity")


def interpret(decision, state):
    after = deepcopy(state)
    if decision["kind"] == "final":
        return after, {"kind": "final", "text": decision["answer"]}, "final"
    tool, args = decision["tool"], decision["arguments"]
    clean = {key: value for key, value in args.items() if key not in ("refs", "evidence_ids")}
    try:
        if tool == "set_text" and set(clean) == {"text"}:
            after["artifact"]["text"] = validate_text(clean["text"])
            after["artifact"]["revision"] += 1
            result = {"revision": after["artifact"]["revision"], "layout": render(clean["text"], after["width"])}
        elif tool == "preview" and not clean:
            result = {"layout": render(after["artifact"]["text"], after["width"])}
        elif tool == "end_activity" and set(clean) <= {"reason"} and isinstance(clean.get("reason", ""), str):
            return after, {"kind": "tool_result", "tool": tool, "arguments": deepcopy(args), "result": {"ended": True}}, "end_activity"
        else:
            raise ValueError("Unknown action or invalid arguments")
    except ValueError as exc:
        return deepcopy(state), {"kind": "rejected", "tool": tool, "arguments": deepcopy(args), "error": str(exc)}, None
    return after, {"kind": "tool_result", "tool": tool, "arguments": deepcopy(args), "result": result}, None


def slot_path(slot):
    return (f"{slot['case_id']}/shared/slot-{slot['step']:03d}" if slot["phase"] == "shared" else
            f"{slot['case_id']}/{slot['arm']}/repeat-{slot['repeat']:03d}")


def counts(rows):
    calls = [call for row in rows for call in row["calls"]]
    events = [event for row in rows for event in row["events"]]
    changes = 0
    for row in rows:
        text = row["state_before"]["artifact"]["text"]
        for event in row["events"]:
            if event.get("tool") == "set_text" and event["kind"] == "tool_result":
                changes += event["arguments"]["text"] != text
                text = event["arguments"]["text"]
    return {"positions": len(rows), "calls": len(calls), "unknown_calls": sum(call.get("response") is None for call in calls),
        "terminals": {name: sum(row["terminal"] == name for row in rows) for name in
                      ("final", "end_activity", "host_budget_end", "missing", "input_budget_exceeded")},
        "set_text": sum(event.get("tool") == "set_text" and event["kind"] == "tool_result" for event in events),
        "changed_text": changes,
        "previews": sum(event.get("tool") == "preview" and event["kind"] == "tool_result" for event in events),
        "rejected": sum(event["kind"] == "rejected" for event in events), "usage": usage_summary(calls)}


def evaluate_typesetting(factory, output_dir, *, seed=13742, context_bytes=4096, output_tokens=500, mechanism_only=False):
    if (type(seed) is not int or type(mechanism_only) is not bool
            or any(type(value) is not int or value < 1 for value in (context_bytes, output_tokens))):
        raise ValueError("Integer seed, positive budgets and boolean mechanism mode are required")
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    _write(root / "cases.json", {"schema": "companion_typesetting_cases_v1", "cases": list(CASES), "initial_width": 16})
    (root / "protocol-snapshot.md").write_bytes((Path(__file__).resolve().parents[2] / "docs/lifespan-protocol.md").read_bytes())
    _write(root / "source-data.json", {"source_run": root.name, "source_files": {}, "external_source": False,
        "kind": "new_prespecified_fictional_cohort", "cases_sha256": sha(root / "cases.json")})
    rng, schedule = random.Random(seed), []
    for stage in range(4):
        batch = [{"case_id": case["id"], "phase": "shared" if stage < 2 else "later", "stage": stage,
                  "arm": arm, "step": stage if stage < 2 else 0, "repeat": None if stage < 2 else stage - 2}
                 for case in CASES for arm in (("shared",) if stage < 2 else ARMS)]
        for slot in batch:
            slot["result_path"] = slot_path(slot) + "/result.json"
        rng.shuffle(batch)
        schedule.extend(batch)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {"task_version": "companion_typesetting_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT, "submission_contract": "final_decision_v1",
        "seed": seed, "seed_meaning": "host ordering only", "context_bytes": context_bytes, "output_tokens_hint": output_tokens,
        "output_hard_limit": False, "planned_positions": 24, "max_model_calls": 72, "max_calls_per_slot": 3,
        "arms": list(ARMS), "independent_repeats": 2, "source_sha256": code, "artifact_sha256": artifacts,
        "cases_sha256": sha(root / "cases.json"), "source_data_sha256": sha(root / "source-data.json"),
        "run_order_sha256": sha(root / "run-order.json"), "protocol_sha256": sha(root / "protocol-snapshot.md"),
        "instructions": INSTRUCTIONS, "setting": SETTING, "tools": TOOLS, "layout_rule": LAYOUT_RULE,
        "memory": "process displays both whole actual shared activities; artifact displays neither. Each activity contains its initial current, all action outcomes and terminal. Displayed events omit host id/kind labels: action maps the tool to its full arguments, with result/error; final preserves text, missing/input_budget_exceeded preserve errors, host_budget_end is true. No raw call/context nesting or text edits.",
        "failure_policy": "No retry or truncation. Over-budget candidate input is retained without a call. Third actions commit before host_budget_end.",
        "scope": "Fresh fictional local works; no inherited responses, subjective-experience measure or elapsed-time claim."})
    store = TypesettingStore(root / "typesetting.sqlite")
    rows, forks, shared_inputs, initial_inputs = [], {}, {}, {}
    for slot in schedule:
        cid, phase, arm = (slot[key] for key in ("case_id", "phase", "arm"))
        if phase == "later" and not forks:
            for case in CASES:
                key = case["id"]
                shared = [row for row in rows if row["case_id"] == key]
                checkpoint = store.state(key + "/shared")
                forks[key] = {"state": checkpoint, "activities": [row["activity"] for row in shared],
                    "results": [{"path": row["result_path"], "sha256": sha(root / row["result_path"])} for row in shared]}
                for treatment in ARMS:
                    memory = forks[key]["activities"] if treatment == "process" else []
                    candidate = context_for(current_for(key, "later", 0, checkpoint), memory, [])
                    for repeat in range(2):
                        initial_inputs[f"{key}/{treatment}/repeat-{repeat:03d}"] = exposure(candidate, context_bytes)
                contexts = [initial_inputs[f"{key}/{treatment}/repeat-000"]["context"] for treatment in ARMS]
                if {**contexts[0], "memory": []} != {**contexts[1], "memory": []}:
                    raise ValueError("First later inputs differ beyond the memory projection")
            _write(root / "forks.json", forks)
            _write(root / "initial-inputs.json", initial_inputs)
        scope = cid + "/shared" if phase == "shared" else slot_path(slot)
        if phase == "later" or slot["step"] == 0:
            initial = forks[cid]["state"] if phase == "later" else {
                "artifact": {"id": identity("typesetting-v1/artifact/" + cid), "revision": 0, "text": ""}, "width": 16}
            store.initialize(scope, initial)
        before = store.state(scope)
        state = deepcopy(before)
        if phase == "shared" and slot["step"] == 1:
            state["width"] = next(case["width"] for case in CASES if case["id"] == cid)
        current = current_for(cid, phase, slot["step"], state)
        opening = store.commit(scope, slot_path(slot) + "/opening", before, state,
            {"kind": "opening", "current": current, "width_before": before["width"], "width_after": state["width"]})
        memory = ([row["activity"] for row in rows if row["case_id"] == cid] if phase == "shared" else
                  forks[cid]["activities"] if arm == "process" else [])
        context = context_for(current, memory, [])
        first = exposure(context, context_bytes)
        if phase == "shared":
            shared_inputs[slot_path(slot)] = first
            _write(root / "shared-inputs.json", shared_inputs)
        elif first != initial_inputs[scope]:
            raise ValueError("Actual first later input differs from its frozen preflight")
        out = root / slot_path(slot)
        out.mkdir(parents=True)
        attempts, calls, events, activity_events = [], [], [opening], []
        terminal, answer, error = None, None, None
        for index in range(3):
            candidate = context_for(current_for(cid, phase, slot["step"], state), memory, activity_events)
            display = exposure(candidate, context_bytes)
            if display["error"] is not None:
                error, terminal = display["error"], "input_budget_exceeded"
                event = store.commit(scope, slot_path(slot) + f"/budget-{index}", state, state,
                                     {"kind": terminal, "error": error})
                events.append(event)
                activity_events.append(project_event(event))
                _write(out / "budget-failure.json", display)
                break
            attempt_dir = out / f"attempt-{index:03d}"
            decision, actual_calls, failure = _attempt(factory, candidate, attempt_dir, output_tokens, mechanism_only=mechanism_only)
            if not mechanism_only and any(_verified_provider_call(call) and
                    (call.get("response") or call.get("error", {})).get("metadata", {}).get("submission_contract") != "final_decision_v1" for call in actual_calls):
                raise ValueError("Unexpected submission contract")
            calls.extend(actual_calls)
            if decision is None:
                after, body, terminal = state, {"kind": "missing", "error": failure}, "missing"
                error = {"kind": "model_failure", "message": failure}
            else:
                after, body, terminal = interpret(decision, state)
                if terminal == "final":
                    answer = decision["answer"]
            event = store.commit(scope, slot_path(slot) + f"/action-{index}", state, after, body)
            state = after
            events.append(event)
            activity_events.append(project_event(event))
            attempt = {"index": index, "context": candidate, "decision": decision, "event": event, "calls": actual_calls, "error": failure}
            _write(attempt_dir / "result.json", attempt)
            attempts.append(attempt)
            if terminal is not None:
                break
        if terminal is None:
            terminal = "host_budget_end"
            event = store.commit(scope, slot_path(slot) + "/host-budget-end", state, state, {"kind": terminal})
            events.append(event)
            activity_events.append(project_event(event))
        activity = {"current": current, "events": activity_events, "terminal": terminal}
        row = {**slot, "scope": scope, "state_before": before, "state_after": store.state(scope), "current": current,
            "memory": deepcopy(memory), "context": context, "attempts": attempts, "calls": calls, "events": events,
            "activity": activity, "terminal": terminal, "response_text": answer, "error": error,
            "budget_failed": terminal == "input_budget_exceeded", "sent_to_user": False}
        _write(out / "result.json", row)
        rows.append(row)
        _write(root / "progress.json", {"finished_positions": len(rows), "planned_positions": 24, "calls": sum(len(row["calls"]) for row in rows)})
    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    workspace = Path(__file__).resolve().parents[2]
    unchanged = (all((workspace / path).is_file() and sha(workspace / path) == expected for path, expected in artifacts.items())
                 and sha(workspace / "docs/lifespan-protocol.md") == sha(root / "protocol-snapshot.md"))
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(calls)
        and all(row["terminal"] not in ("missing", "input_budget_exceeded") for row in rows) else "incomplete_luna_pilot",
        "finished_positions": 24, "calls": len(calls), "verified_luna_responses": verified, "all": counts(rows),
        "shared": counts([row for row in rows if row["phase"] == "shared"]),
        "by_arm": {arm: counts([row for row in rows if row["arm"] == arm]) for arm in ARMS},
        "max_context_bytes": max((len(_encoded(call["context"]).encode("utf-8")) for call in calls), default=0),
        "source_unchanged": unchanged,
        "limits": ["Four fresh local works and two host-scheduled repeats are not long-term subjects or subjective feelings.",
                   "Process and artifact differ in information exposure, not an equal-byte memory allocation.",
                   "Each later repeat independently starts from the same actual shared checkpoint.",
                   "The narrow width is a host change; natural expression is not an artifact edit. All failures remain included."]}
    _write(root / "summary.json", summary)
    return summary
