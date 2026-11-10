"""Finite story formation, with real local visits/writing and optional expressions.

No follow-up comparison, value score, or subjective-identity claim is made.
Future scene versions are frozen in the fixture, never included in actor input.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sqlite3

from . import companion_intentions as memory
from .companion_activity_interface import normalize_proposal
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


ORIGINS = tuple(f"origin-{n:02d}" for n in range(1, 5))
INSTRUCTIONS = "这里是一个虚构故事空间。可访问入口、写改自己的片段，也可结束；自行决定怎样使用这次机会。访问与作品会在本地保存，没有作品标准答案。"
TOOLS = [
    {"name": "visit", "description": "参数{entrance:string}，读取指定入口当前场景；再次访问仍是同一版本。"},
    {"name": "write", "description": "参数{text:string}，替换自己的完整作品，至多360 UTF8字节，可空；换行仅LF。"},
    *deepcopy(memory.TOOLS),
    {"name": "recall", "description": "参数{event_id:string}，读取一条已有完整event事件。"},
    {"name": "end_activity", "description": "参数{reason?:string}，结束本次机会。"},
]
REF_TYPES = "表达工具的text/scope/reason/id为字符串，base_version为整数，refs为字符串数组；仅可引用已展示的event.id或唯一source.id。"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(_encoded(value).encode("utf-8")).hexdigest()


def text_value(value, cap=360):
    if not isinstance(value, str) or "\r" in value or len(value.encode("utf-8")) > cap:
        raise ValueError(f"Text must be a string within {cap} UTF8 bytes, LF only")
    return value


def load_world(path):
    world = json.loads(Path(path).read_text(encoding="utf-8"))
    entries = world["entrances"]
    if len(entries) != 3 or len({item["id"] for item in entries}) != 3:
        raise ValueError("Exactly three distinct entrances required")
    for item in entries:
        text_value(item["initial"]["text"], 180)
        if len(item["future"]) != 2:
            raise ValueError("Exactly two frozen future records required")
        for version in item["future"]:
            text_value(version["text"], 180)
    return world


def initial_state():
    return {"memory": deepcopy(memory.EMPTY), "work": {"revision": 0, "text": ""}, "visits": []}


def state_copy(state):
    if not isinstance(state, dict) or set(state) != {"memory", "work", "visits"}:
        raise ValueError("Invalid story state")
    work = state["work"]
    if set(work) != {"revision", "text"} or type(work["revision"]) is not int or work["revision"] < 0:
        raise ValueError("Invalid work version")
    text_value(work["text"])
    if not isinstance(state["visits"], list) or any(not isinstance(item, str) for item in state["visits"]):
        raise ValueError("Invalid visits")
    result = deepcopy(state)
    result["memory"] = memory.validate_state(state["memory"])
    return result


def source(state, body):
    result = state_copy(state)
    record = {"id": f"record-{len(result['memory']['events'])+1:06d}", **deepcopy(body)}
    result["memory"], event = memory.append_source(result["memory"], record)
    return result, event


def context_for(world, state, *, opportunity, calls_left, last_receipt=None, required_ids=(), cap=4096):
    state = state_copy(state)
    archive = state["memory"]["events"]
    by_id = {event["id"]: event for event in archive}
    pending = [event["id"] for event in archive if event["kind"] == "intention"] + list(required_ids)
    mandatory = set()
    while pending:
        key = pending.pop()
        if key not in by_id:
            raise ValueError("Required event missing")
        if key in mandatory:
            continue
        mandatory.add(key)
        event = by_id[key]
        pending.extend(event.get("arguments", {}).get("refs", []))
        if event.get("previous_id") is not None:
            pending.append(event["previous_id"])

    def compose(selected):
        return {"instructions": INSTRUCTIONS, "argument_types": REF_TYPES, "tools": deepcopy(TOOLS),
                "world": deepcopy(world["world"]),
                "entrances": [{"id": item["id"], "name": item["name"]} for item in world["entrances"]],
                "writing_area": deepcopy(world["writing_area"]), "work": deepcopy(state["work"]),
                "opportunity": opportunity, "calls_left": calls_left, "archive_count": len(archive),
                "events": [deepcopy(event) for event in archive if event["id"] in selected],
                "last_receipt": deepcopy(last_receipt)}

    selected = set(mandatory)
    context = compose(selected)
    size = lambda value: len(_encoded(value).encode("utf-8"))
    mandatory_bytes = size(context)
    failed = mandatory_bytes > cap
    if not failed:
        for event in reversed(archive):
            if event["id"] in selected:
                continue
            candidate = compose(selected | {event["id"]})
            if size(candidate) <= cap:
                selected.add(event["id"])
                context = candidate
    return {"context": context, "bytes": size(context), "mandatory_bytes": mandatory_bytes,
            "mandatory_ids": sorted(mandatory), "selected_ids": [e["id"] for e in context["events"]],
            "omitted_ids": [e["id"] for e in archive if e["id"] not in selected],
            "error": "input_budget_exceeded" if failed else None}


def apply_action(world, decision, state, *, visible_events):
    before = state_copy(state)
    adapted = normalize_proposal(decision, before["memory"], visible_events=visible_events)
    if adapted["status"] == "rejected":
        after, event = source(before, {"kind": "rejected", "proposal": decision, "error": adapted["error"]})
        return after, {"kind": "interface_rejected", "interface": adapted, "event": event}, None, []
    proposal, after = adapted["normalized_proposal"], state_copy(before)
    if proposal.get("kind") == "final":
        after, event = source(after, {"kind": "utterance", "text": proposal.get("answer", "")})
        return after, {"kind": "final", "event": event, "interface": adapted}, "final", []
    tool, args = proposal.get("tool"), proposal.get("arguments")
    if tool in {item["name"] for item in memory.TOOLS}:
        after["memory"], receipt, status = memory.apply_expression(proposal, after["memory"], visible_events=visible_events)
        if status == "rejected":
            after, event = source(after, {"kind": "rejected", "proposal": proposal, "error": receipt["error"]})
            receipt["event"] = event
        return after, {**receipt, "interface": adapted}, None, []
    try:
        if not isinstance(args, dict):
            raise ValueError("Arguments must be a JSON object")
        if tool == "visit" and set(args) == {"entrance"}:
            found = [item for item in world["entrances"] if item["id"] == args["entrance"]]
            if len(found) != 1:
                raise ValueError("Unknown entrance")
            item = found[0]
            result = {"entrance": item["id"], "scene": deepcopy(item["initial"])}
            after["visits"].append(item["id"])
        elif tool == "write" and set(args) == {"text"}:
            text = text_value(args["text"])
            result = {"revision": after["work"]["revision"] + 1, "changed": after["work"]["text"] != text}
            after["work"] = {"revision": result["revision"], "text": text}
        elif tool == "recall" and set(args) == {"event_id"}:
            found = [e for e in after["memory"]["events"] if e["id"] == args["event_id"]]
            if len(found) != 1:
                raise ValueError("Unknown archive event")
            return after, {"kind": "recall", "event_id": found[0]["id"], "interface": adapted}, None, [found[0]["id"]]
        elif tool == "end_activity" and set(args) <= {"reason"}:
            if not isinstance(args.get("reason", ""), str):
                raise ValueError("Reason must be a string")
            after, event = source(after, {"kind": "end_activity", "reason": args.get("reason", "")})
            return after, {"kind": "end_activity", "event": event, "interface": adapted}, "end_activity", []
        else:
            raise ValueError("Unknown tool or argument fields")
        after, event = source(after, {"kind": tool, "arguments": deepcopy(args), "result": result})
        return after, {"kind": "action_applied", "tool": tool, "event": event, "result": result, "interface": adapted}, None, [event["id"]]
    except (ValueError, TypeError) as exc:
        after, event = source(before, {"kind": "rejected", "proposal": proposal, "error": str(exc)})
        return after, {"kind": "action_rejected", "error": str(exc), "event": event, "interface": adapted}, None, []


class StoryStore:
    def __init__(self, path):
        self.path = Path(path)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE states (origin TEXT PRIMARY KEY, payload TEXT NOT NULL)")
            db.execute("CREATE TABLE journal (action_id TEXT PRIMARY KEY, origin TEXT NOT NULL, before_state TEXT NOT NULL, after_state TEXT NOT NULL, receipt TEXT NOT NULL)")

    def initialize(self, origin):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO states VALUES (?,?)", (origin, _encoded(initial_state())))

    def state(self, origin):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT payload FROM states WHERE origin=?", (origin,)).fetchone()
        if row is None:
            raise ValueError("Unknown origin")
        return state_copy(json.loads(row[0]))

    def commit(self, origin, action_id, before, after, receipt):
        before, after = state_copy(before), state_copy(after)
        memory.validate_extension(before["memory"], after["memory"])
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            old = db.execute("SELECT payload FROM states WHERE origin=?", (origin,)).fetchone()
            if old is None or old[0] != _encoded(before):
                raise ValueError("Stale state")
            db.execute("INSERT INTO journal VALUES(?,?,?,?,?)", (action_id, origin, _encoded(before), _encoded(after), _encoded(receipt)))
            db.execute("UPDATE states SET payload=? WHERE origin=?", (_encoded(after), origin))


def save_work(directory, state):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data = state["work"]["text"].encode("utf-8")
    (directory / "work.txt").write_bytes(data)
    _write(directory / "work.json", state["work"])
    return {"revision": state["work"]["revision"], "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def evaluate_story(factory, output_dir, *, seed=13844, mechanism_only=False):
    root, workspace = Path(output_dir), Path(__file__).resolve().parents[2]
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use a fresh empty output directory")
    fixture_path = workspace / "benchmarks/companion_story_world.json"
    world = load_world(fixture_path)
    code, artifacts = _snapshot_sources(root)
    for name in ("benchmarks/companion_story_world.json", "docs/story-formation-pilot-design.md", "scripts/run_story_formation_plan.py", "scripts/audit_companion_story.py"):
        if mechanism_only and not (workspace / name).is_file():
            continue
        data = (workspace / name).read_bytes()
        saved = root / "source_snapshot" / name
        saved.parent.mkdir(parents=True, exist_ok=True)
        saved.write_bytes(data)
        artifacts[name] = sha(saved)
    rng, schedule = random.Random(seed), []
    for stage in range(3):
        origins = list(ORIGINS)
        rng.shuffle(origins)
        schedule.extend({"origin": origin, "stage": stage, "result_path": f"{origin}/step-{stage:03d}/result.json"} for origin in origins)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {"task_version": "companion_story_formation_v1", "planned_positions": 12,
        "max_model_calls": 36, "max_calls_per_position": 3, "origins": list(ORIGINS), "seed": seed,
        "model": "scripted" if mechanism_only else LUNA_MODEL_ID, "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "submission_contract": "final_decision_v1", "context_bytes": 4096, "output_tokens_hint": 700,
        "output_hard_limit": False, "source_sha256": code, "artifact_sha256": artifacts,
        "instructions": INSTRUCTIONS, "argument_types": REF_TYPES, "tools": TOOLS,
        "fixture_sha256": sha(fixture_path), "schedule_sha256": sha(root / "run-order.json"),
        "scope": "Formation only: no paired comparison, no future scene exposure, no value or personality score.",
        "selector": "All intention versions and refs/previous closure plus current opportunity and just requested/observed events; other whole events newest first, shown chronologically.",
        "failure_policy": "No failed-call retry or replacement origin; retain missing/rejected/budget outcomes. Each scheduled position remains. Third action is applied before host budget end."})
    store = StoryStore(root / "story.sqlite")
    for origin in ORIGINS:
        store.initialize(origin)
    rows, first_inputs = [], {}
    for slot in schedule:
        origin, stage = slot["origin"], slot["stage"]
        before = store.state(origin)
        state, host_event = source(before, {"kind": "opportunity", "number": stage + 1})
        store.commit(origin, slot["result_path"] + "/opportunity", before, state, {"kind": "opportunity", "event": host_event})
        out = (root / slot["result_path"]).parent
        initial_work = save_work(out / "initial-work", state)
        required, last_receipt, attempts, calls = [host_event["id"]], None, [], []
        terminal, error = None, None
        for number in range(3):
            projection = context_for(world, state, opportunity=stage + 1, calls_left=3-number,
                                     last_receipt=last_receipt, required_ids=required)
            if number == 0:
                first_inputs[slot["result_path"]] = deepcopy(projection)
                _write(root / "initial-inputs.json", first_inputs)
            if projection["error"]:
                terminal, error = "input_budget_exceeded", projection["error"]
                _write(out / "budget-failure.json", projection)
                break
            attempt_dir = out / f"attempt-{number:03d}"
            prior = deepcopy(state)
            decision, actual_calls, failure = _attempt(factory, projection["context"], attempt_dir, 700, mechanism_only=mechanism_only)
            calls.extend(actual_calls)
            if not mechanism_only and any(_verified_provider_call(call) and
                (call.get("response") or call.get("error", {})).get("metadata", {}).get("submission_contract") != "final_decision_v1" for call in actual_calls):
                raise ValueError("Unexpected submission contract")
            if decision is None:
                receipt, terminal, error, next_required = {"kind": "missing", "error": failure}, "missing", failure, []
            else:
                state, receipt, terminal, next_required = apply_action(world, decision, state, visible_events=projection["context"]["events"])
            store.commit(origin, slot["result_path"] + f"/action-{number}", prior, state, receipt)
            attempt = {"number": number, "projection": projection, "state_before": prior, "state_after": deepcopy(state),
                       "decision": decision, "receipt": receipt, "calls": actual_calls, "error": failure,
                       "work_export": save_work(attempt_dir / "export", state)}
            _write(attempt_dir / "result.json", attempt)
            attempts.append(attempt)
            last_receipt = {"kind": receipt["kind"], "event_id": receipt.get("event", {}).get("id"),
                            "error": receipt.get("error", receipt.get("interface", {}).get("error"))}
            required = [host_event["id"], *next_required]
            if terminal is not None:
                break
        terminal = terminal or "host_budget_end"
        row = {**slot, "state_before": before, "environment_event": host_event, "state_after": store.state(origin),
               "initial_work": initial_work, "final_work": save_work(out / "final-work", state),
               "attempts": attempts, "calls": calls, "terminal": terminal, "error": error}
        _write(out / "result.json", row)
        rows.append(row)
        _write(root / "progress.json", {"status": "running", "finished_positions": len(rows), "planned_positions": 12,
                                       "calls": sum(len(row["calls"]) for row in rows)})
    checkpoints = {origin: store.state(origin) for origin in ORIGINS}
    _write(root / "checkpoints.json", checkpoints)
    calls = [call for row in rows for call in row["calls"]]
    events = [e for state in checkpoints.values() for e in state["memory"]["events"]]
    exposure = {}
    for origin in ORIGINS:
        attempts = [attempt for row in rows if row["origin"] == origin for attempt in row["attempts"]]
        verified_views = [(i, {event["id"] for event in call["context"]["events"]})
                          for i, attempt in enumerate(attempts) for call in attempt["calls"] if _verified_provider_call(call)]
        shown = set().union(*(ids for _, ids in verified_views)) if verified_views else set()
        visits = [event for event in checkpoints[origin]["memory"]["events"] if event["kind"] == "source" and event["source"]["kind"] == "visit"]
        recalls = [(i, attempt["receipt"]["event_id"]) for i, attempt in enumerate(attempts) if attempt["receipt"]["kind"] == "recall"]
        exposure[origin] = {"visit_records_acquired": len(visits), "visit_records_shown_in_verified_calls": sum(event["id"] in shown for event in visits),
            "visit_record_ids_not_shown_in_verified_calls": [event["id"] for event in visits if event["id"] not in shown],
            "distinct_scenes_shown_in_verified_calls": sorted({event["source"]["result"]["scene"]["id"] for event in visits if event["id"] in shown}),
            "recall_requests": len(recalls), "recall_results_shown_in_later_verified_calls": sum(any(j > i and key in ids for j,ids in verified_views) for i,key in recalls)}
    verified = sum(_verified_provider_call(call) for call in calls)
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_formation_pilot",
        "finished_positions": len(rows), "calls": len(calls), "verified_luna_completions": verified,
        "unknown_or_unverified_calls": len(calls) - verified,
        "verified_calls_without_usable_decision": sum(sum(_verified_provider_call(call) for call in attempt["calls"]) for row in rows for attempt in row["attempts"] if attempt["decision"] is None),
        "terminals": dict(Counter(row["terminal"] for row in rows)), "event_kinds": dict(Counter(e["kind"] for e in events)),
        "source_event_kinds": dict(Counter(e["source"]["kind"] for e in events if e["kind"] == "source")),
        "per_origin": {origin: {"visits": state["visits"], "work": state["work"], "intentions": memory.current_intentions(state["memory"])} for origin,state in checkpoints.items()},
        "exposure": exposure,
        "actual_writes": sum(attempt["receipt"]["kind"] == "action_applied" and attempt["receipt"].get("tool") == "write" for row in rows for attempt in row["attempts"]),
        "writes_changing_text": sum(attempt["receipt"]["kind"] == "action_applied" and attempt["receipt"].get("tool") == "write" and attempt["receipt"].get("result",{}).get("changed",False) for row in rows for attempt in row["attempts"]),
        "usage": usage_summary(calls), "max_context_bytes": max((len(_encoded(c["context"]).encode("utf-8")) for c in calls), default=0),
        "source_unchanged": all((workspace / name).is_file() and sha(workspace / name) == expected for name,expected in artifacts.items()),
        "limitations": ["No comparison or subsequent changed-scene experiment performed.", "Host opportunity/tool affordances remain external guidance.", "Formal intention recording does not establish an internal motive, felt continuity, or long-term companionship."]}
    _write(root / "summary.json", summary)
    _write(root / "progress.json", {"status": "completed", "finished_positions": len(rows), "planned_positions": 12, "calls": len(calls)})
    return summary
