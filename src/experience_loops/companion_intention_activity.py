"""Optional intentions in a real local activity; matched-content view ordering.

This is a short, host-scheduled mechanism study, not a consciousness test.
All actual actions and full archive versions survive working-window omission.
"""

from contextlib import closing
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import time

from . import companion_intentions as memory
from .companion_revision import card_text, digest, identity, sha
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


ARMS = ("linked", "chronological")
ORIGINS = tuple(f"origin-{i:02d}" for i in range(1, 5))
INSTRUCTIONS = "这里有两张可保存的文字卡和合并后的阅读页。可写、改、调序、留空或结束。自行决定这次如何继续。所有操作仅在本地。"
TOOLS = [
    {"name": "set_card", "arguments": {"card": "a或b", "text": "完整正文，至多240 UTF8字节，可空，换行仅LF"}},
    {"name": "arrange", "arguments": {"order": "[a,b]或[b,a]"}},
    *deepcopy(memory.TOOLS),
    {"name": "recall", "arguments": {"event_id": "档案中的event-000001等；返回完整事件"}},
    {"name": "end_activity", "arguments": {"reason": "可选文字"}},
]


def initial_state():
    return {"memory": deepcopy(memory.EMPTY), "cards": {key: {"revision": 0, "text": ""} for key in ("a", "b")},
            "order": ["a", "b"], "copy_serial": 0}


def state_copy(state):
    if not isinstance(state, dict) or set(state) != {"memory", "cards", "order", "copy_serial"}:
        raise ValueError("Invalid activity state fields")
    if not isinstance(state["cards"], dict) or set(state["cards"]) != {"a", "b"}:
        raise ValueError("Exactly two cards are required")
    for card in state["cards"].values():
        if (not isinstance(card, dict) or set(card) != {"revision", "text"}
                or type(card["revision"]) is not int or card["revision"] < 0):
            raise ValueError("Invalid card version")
        card_text(card["text"])
    if state["order"] not in (["a", "b"], ["b", "a"]) or type(state["copy_serial"]) is not int or state["copy_serial"] < 0:
        raise ValueError("Invalid export order or serial")
    result = deepcopy(state)
    result["memory"] = memory.validate_state(state["memory"])
    return result


def export_state(state):
    return {"order": list(state["order"]), "copy_serial": state["copy_serial"],
            "text": "\n\n".join(state["cards"][key]["text"] for key in state["order"] if state["cards"][key]["text"])}


def _source(state, body):
    result = state_copy(state)
    source = {"id": "record-" + str(len(result["memory"]["events"]) + 1).zfill(6), **deepcopy(body)}
    result["memory"], event = memory.append_source(result["memory"], source)
    return result, event


def environmental_change(state, kind, *, opportunity=1):
    before, after = state_copy(state), state_copy(state)
    if kind == "reverse":
        after["order"].reverse()
    elif kind == "serial":
        after["copy_serial"] += 1
    elif kind != "none":
        raise ValueError("Unknown environment change")
    body = {"kind": "opportunity", "number": opportunity, "change": kind,
            "order_before": before["order"], "order_after": after["order"],
            "copy_serial_before": before["copy_serial"], "copy_serial_after": after["copy_serial"],
            "changed_reading_text": export_state(before)["text"] != export_state(after)["text"]}
    after, event = _source(after, body)
    return after, event


def context_pair(state, last_receipt=None, calls_left=3, *, context_bytes=4096, required_ids=()):
    """Choose whole events once for both views, then change only their order.

    Mandatory: ALL intention versions plus transitive previous/ref closure,
    and current opportunity/recall events requested by the environment.
    Remaining events are considered newest first; skip those that do not fit.
    Never shorten a source or silently discard an overlarge mandatory set.
    """
    state = state_copy(state)
    archive = state["memory"]["events"]
    by_id = {event["id"]: event for event in archive}
    pending = [event["id"] for event in archive if event["kind"] == "intention"] + list(required_ids)
    mandatory = set()
    while pending:
        key = pending.pop()
        if key not in by_id:
            raise ValueError("A required event is absent from the actual archive")
        if key in mandatory:
            continue
        mandatory.add(key)
        event = by_id[key]
        pending.extend(event.get("arguments", {}).get("refs", []))
        if event.get("previous_id") is not None:
            pending.append(event["previous_id"])
    ordered = {mode: memory.project_view(state["memory"], mode)["events"] for mode in ARMS}

    def contexts(selected):
        return {mode: {"instructions": INSTRUCTIONS, "tools": deepcopy(TOOLS),
            "cards": deepcopy(state["cards"]), "export": export_state(state),
            "archive_count": len(archive), "events": [deepcopy(event) for event in ordered[mode] if event["id"] in selected],
            "last_receipt": deepcopy(last_receipt), "calls_left": calls_left} for mode in ARMS}

    selected = set(mandatory)
    candidates = contexts(selected)
    size = lambda value: len(_encoded(value).encode("utf-8"))
    mandatory_bytes = {mode: size(candidate) for mode, candidate in candidates.items()}
    failed = max(mandatory_bytes.values()) > context_bytes
    if not failed:
        for event in reversed(archive):
            if event["id"] in selected:
                continue
            proposal = contexts(selected | {event["id"]})
            if max(size(value) for value in proposal.values()) <= context_bytes:
                selected.add(event["id"])
                candidates = proposal
    ids = lambda keys: [event["id"] for event in archive if event["id"] in keys]
    return {"contexts": candidates, "mandatory_ids": ids(mandatory), "selected_ids": ids(selected),
        "omitted_ids": ids(set(by_id) - selected), "mandatory_bytes": mandatory_bytes,
        "bytes": {mode: size(value) for mode, value in candidates.items()},
        "same_event_fields": {e["id"]: e for e in candidates[ARMS[0]]["events"]} == {e["id"]: e for e in candidates[ARMS[1]]["events"]},
        "order_equal": candidates[ARMS[0]]["events"] == candidates[ARMS[1]]["events"],
        "error": {"kind": "input_budget_exceeded", "cap": context_bytes, "mandatory_bytes": mandatory_bytes} if failed else None}


def apply_action(decision, state, *, visible_events):
    """Apply once. Returns state, full receipt, terminal, next recall IDs."""
    before, after = state_copy(state), state_copy(state)
    if decision.get("kind") == "final":
        after, event = _source(after, {"kind": "utterance", "text": decision["answer"]})
        return after, {"kind": "final", "event": event}, "final", []
    tool, args = decision.get("tool"), decision.get("arguments")
    if tool in {item["name"] for item in memory.TOOLS}:
        after["memory"], receipt, status = memory.apply_expression(decision, after["memory"], visible_events=visible_events)
        if status == "rejected":
            after, event = _source(after, {"kind": "rejected", "proposal": deepcopy(decision), "error": receipt["error"]})
            receipt["event"] = event
        return after, receipt, None, []
    try:
        if not isinstance(args, dict):
            raise ValueError("Action arguments must be an object")
        if tool == "set_card" and set(args) == {"card", "text"}:
            key = args["card"]
            if key not in ("a", "b"):
                raise ValueError("Unknown card")
            text = card_text(args["text"])
            changed = text != after["cards"][key]["text"]
            after["cards"][key] = {"revision": after["cards"][key]["revision"] + 1, "text": text}
            result = {"revision": after["cards"][key]["revision"], "changed": changed}
        elif tool == "arrange" and set(args) == {"order"}:
            if args["order"] not in (["a", "b"], ["b", "a"]):
                raise ValueError("Order must contain a and b once")
            result = {"changed": after["order"] != args["order"]}
            after["order"] = list(args["order"])
        elif tool == "recall" and set(args) == {"event_id"}:
            found = [event for event in after["memory"]["events"] if event["id"] == args["event_id"]]
            if len(found) != 1:
                raise ValueError("No actual event has that ID")
            # The full event is required in the NEXT actual input, never assumed visible now.
            return after, {"kind": "recalled", "tool": tool, "event": deepcopy(found[0])}, None, [found[0]["id"]]
        elif tool == "end_activity" and set(args) <= {"reason"} and isinstance(args.get("reason", ""), str):
            after, event = _source(after, {"kind": tool, "arguments": deepcopy(args)})
            return after, {"kind": tool, "event": event}, tool, []
        else:
            raise ValueError("Unknown action or invalid argument fields")
        after, event = _source(after, {"kind": tool, "arguments": deepcopy(args), "result": result})
        return after, {"kind": "action_applied", "tool": tool, "event": event, "result": result}, None, []
    except ValueError as exc:
        after, event = _source(before, {"kind": "rejected", "proposal": deepcopy(decision), "error": str(exc)})
        return after, {"kind": "action_rejected", "tool": tool, "event": event, "error": str(exc)}, None, []


def compact_receipt(receipt):
    result = {key: deepcopy(value) for key, value in receipt.items() if key in ("kind", "tool", "changed", "error", "result")}
    if "event" in receipt:
        result["event_id"] = receipt["event"]["id"]
    return result


class IntentionStore:
    """Atomic state + immutable before/after journal; duplicate IDs are idempotent."""

    def __init__(self, path):
        self.path = Path(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS branches (scope TEXT PRIMARY KEY, initial TEXT NOT NULL, state TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS events (scope TEXT NOT NULL, sequence INTEGER NOT NULL, action_id TEXT UNIQUE NOT NULL, arguments TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(scope,sequence))")

    def initialize(self, scope, state):
        encoded = _encoded(state_copy(state))
        with closing(sqlite3.connect(self.path)) as db, db:
            prior = db.execute("SELECT initial FROM branches WHERE scope=?", (scope,)).fetchone()
            if prior is not None and prior[0] != encoded:
                raise ValueError("Cannot replace an initial checkpoint")
            if prior is None:
                db.execute("INSERT INTO branches VALUES(?,?,?)", (scope, encoded, encoded))

    def state(self, scope):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT state FROM branches WHERE scope=?", (scope,)).fetchone()
        if row is None:
            raise ValueError("Unknown activity branch")
        return state_copy(json.loads(row[0]))

    def commit(self, scope, action_id, before, after, body):
        before, after = state_copy(before), state_copy(after)
        if not isinstance(body, dict) or "id" in body or not isinstance(body.get("kind"), str):
            raise ValueError("Journal body requires kind and a host-assigned identity")
        memory.validate_extension(before["memory"], after["memory"])
        arguments = _encoded({"before": before, "after": after, "event": body})
        payload = {"id": identity(action_id), **deepcopy(body)}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT scope,arguments,payload FROM events WHERE action_id=?", (action_id,)).fetchone()
            if prior is not None:
                if prior[:2] != (scope, arguments):
                    raise ValueError("Cannot reuse an action ID with different content")
                return json.loads(prior[2])
            current = db.execute("SELECT state FROM branches WHERE scope=?", (scope,)).fetchone()
            if current is None or current[0] != _encoded(before):
                raise ValueError("Stale persisted state")
            sequence = db.execute("SELECT count(*) FROM events WHERE scope=?", (scope,)).fetchone()[0]
            db.execute("INSERT INTO events VALUES(?,?,?,?,?)", (scope, sequence, action_id, arguments, _encoded(payload)))
            db.execute("UPDATE branches SET state=? WHERE scope=?", (_encoded(after), scope))
        return payload


def save_export(directory, state):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    data = export_state(state)["text"].encode("utf-8")
    path = directory / "reading-page.txt"
    path.write_bytes(data)
    _write(directory / "export.json", export_state(state))
    return {"file": "reading-page.txt", "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "export": export_state(state)}


def schedule_for(seed):
    rng, schedule = random.Random(seed), []
    for stage in range(6):
        phase = "formation" if stage < 3 else "later"
        batch = []
        for number, origin in enumerate(ORIGINS):
            changes = ("reverse", "serial", "none") if number < 2 else ("serial", "reverse", "none")
            for arm in (("shared",) if stage < 3 else ARMS):
                scope = f"{origin}/{arm}"
                path = f"{scope}/step-{stage:03d}"
                batch.append({"origin": origin, "phase": phase, "stage": stage, "arm": arm, "scope": scope,
                              "change": "none" if stage < 3 else changes[stage - 3], "result_path": path + "/result.json"})
        rng.shuffle(batch)
        schedule.extend(batch)
    return schedule


def counts(rows):
    calls = [call for row in rows for call in row["calls"]]
    receipts = [attempt["receipt"] for row in rows for attempt in row["attempts"]]
    events = [r["event"] for r in receipts if r.get("kind") == "expression_recorded"]
    return {"positions": len(rows), "calls": len(calls), "missing_decisions": sum(c.get("response") is None for c in calls),
        "unusable_attempts": sum(attempt["decision"] is None for row in rows for attempt in row["attempts"]),
        "unknown_calls": sum(c.get("error", {}).get("metadata", {}).get("provider_outcome") == "unknown" for c in calls),
        "verified_completions_without_decision": sum(c.get("response") is None and _verified_provider_call(c) for c in calls),
        "terminals": {name: sum(r["terminal"] == name for r in rows) for name in ("final", "end_activity", "host_budget_end", "missing", "input_budget_exceeded")},
        "expression_records": {kind: sum(e["kind"] == kind for e in events) for kind in ("appraisal", "interpretation", "intention")},
        "new_intentions": sum(e.get("operation") == "intend" for e in events),
        "intention_revisions": sum(e.get("operation") == "revise_intention" for e in events),
        "actions": {tool: sum(r.get("tool") == tool and r["kind"] in ("action_applied", "recalled") for r in receipts) for tool in ("set_card", "arrange", "recall")},
        "rejected": sum(r["kind"] in ("expression_rejected", "action_rejected") for r in receipts), "usage": usage_summary(calls)}


def _observation_gate(root, checkpoint_sha256, *, mechanism_only, checkpoint_observer):
    if checkpoint_observer is not None:
        if not mechanism_only:
            raise ValueError("Live checkpoint observation must be separately frozen")
        checkpoint_observer(root, checkpoint_sha256)
    path = root / "checkpoint-observation.json"
    deadline = time.monotonic() + (1 if mechanism_only else 3600)
    while not path.is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("No frozen checkpoint observation; no later calls were started")
        time.sleep(0.2 if mechanism_only else 1)
    observation_bytes = path.read_bytes()
    observation = json.loads(observation_bytes)
    if observation.get("checkpoint_sha256") != checkpoint_sha256 or observation.get("later_outputs_seen") is not False:
        raise ValueError("Checkpoint observation does not bind this pre-branch checkpoint")
    origins = observation.get("origins")
    if not isinstance(origins, dict) or set(origins) != set(ORIGINS):
        raise ValueError("Checkpoint observation must cover all four origins, including nulls")
    checkpoint_bytes = (root / "checkpoints.json").read_bytes()
    if hashlib.sha256(checkpoint_bytes).hexdigest() != checkpoint_sha256:
        raise ValueError("The actual checkpoint file changed before observation release")
    checkpoints = json.loads(checkpoint_bytes)
    for origin, item in origins.items():
        state = checkpoints[origin]["state"]
        expressions = [event["id"] for event in state["memory"]["events"] if event["kind"] != "source"]
        if (not isinstance(item, dict) or item.get("state_sha256") != digest(state)
                or item.get("expression_event_ids") != expressions
                or not isinstance(item.get("interpretation"), str) or not item["interpretation"].strip()
                or not isinstance(item.get("nulls"), list)):
            raise ValueError("Checkpoint observation must bind each actual state and its complete expression coverage")
        relevance = item.get("relevance")
        if not isinstance(relevance, dict) or set(relevance) != {"reverse", "serial"}:
            raise ValueError("Both planned changes need an explicit relevance or uncertainty annotation")
        for annotation in relevance.values():
            if (not isinstance(annotation, dict) or annotation.get("classification") not in {"explicit", "not_explicit", "undetermined"}
                    or not isinstance(annotation.get("reason"), str) or not annotation["reason"].strip()):
                raise ValueError("Relevance annotation needs a class and stated reason")
    _write(root / "observation-release.json", {"checkpoint_sha256": checkpoint_sha256,
        "observation_sha256": hashlib.sha256(observation_bytes).hexdigest(),
        "recorded_before_later_calls": True, "scope": "Host sequencing record, not an external timestamp authority"})


def evaluate_intention_activity(factory, output_dir, *, seed=13843, context_bytes=4096, output_tokens=700,
                                mechanism_only=False, checkpoint_observer=None):
    if type(seed) is not int or type(mechanism_only) is not bool or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Integer seed and positive budgets required")
    if not mechanism_only and (context_bytes != 4096 or checkpoint_observer is not None):
        raise ValueError("Live pilot uses the fixed 4096-byte input and separate observation gate")
    root, workspace = Path(output_dir), Path(__file__).resolve().parents[2]
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    for name in ("docs/intention-activity-pilot-design.md", "docs/philosophical-agent-architecture.md",
                 "scripts/audit_companion_intention_activity.py"):
        if not (workspace / name).is_file():
            if not mechanism_only:
                raise FileNotFoundError(name)
            continue
        data = (workspace / name).read_bytes()
        target = root / "source_snapshot" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        artifacts[name] = hashlib.sha256(data).hexdigest()
    schedule = schedule_for(seed)
    _write(root / "run-order.json", schedule)
    manifest = {"task_version": "companion_intention_activity_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT, "submission_contract": "final_decision_v1",
        "seed": seed, "seed_meaning": "host schedule only", "context_bytes": context_bytes, "output_tokens_hint": output_tokens,
        "output_hard_limit": False, "planned_positions": 36, "max_model_calls": 108, "max_calls_per_position": 3,
        "origins": list(ORIGINS), "arms": list(ARMS), "source_sha256": code, "artifact_sha256": artifacts,
        "run_order_sha256": sha(root / "run-order.json"), "instructions": INSTRUCTIONS, "tools": TOOLS,
        "selector": "All intention versions plus transitive previous/refs closure and current opportunity/recall. Other complete events newest first, skip if too large. Both views share this selection.",
        "failure_policy": "No failed-call retry or content truncation. Preserve all assigned positions and prior writes. Third action commits before host-budget end.",
        "scope": "Four identical blank origins; three shared opportunities then two three-opportunity continuous branches. Host scheduling; no required self-appraisal or intention. Ordering is the treatment, not subjective identity."}
    _write(root / "manifest.json", manifest)
    store = IntentionStore(root / "intention.sqlite")
    rows, checkpoints, first_inputs, frozen_fork_inputs = [], {}, {}, {}
    released = False
    for slot in schedule:
        scope, origin, stage = slot["scope"], slot["origin"], slot["stage"]
        if slot["phase"] == "later" and not released:
            for key in ORIGINS:
                checkpoints[key] = {"state": store.state(f"{key}/shared"), "formation_results": [
                    {"path": row["result_path"], "sha256": sha(root / row["result_path"])} for row in rows if row["origin"] == key]}
            _write(root / "checkpoints.json", checkpoints)
            for key in ORIGINS:
                change = "reverse" if key in ORIGINS[:2] else "serial"
                preview, preview_event = environmental_change(checkpoints[key]["state"], change, opportunity=4)
                frozen_fork_inputs[key] = context_pair(preview, context_bytes=context_bytes, required_ids=[preview_event["id"]])
            _write(root / "fork-inputs.json", frozen_fork_inputs)
            _write(root / "progress.json", {"status": "awaiting_checkpoint_observation", "finished_positions": len(rows),
                   "planned_positions": 36, "calls": sum(len(row["calls"]) for row in rows)})
            _observation_gate(root, sha(root / "checkpoints.json"), mechanism_only=mechanism_only, checkpoint_observer=checkpoint_observer)
            released = True
        if stage == 0:
            store.initialize(scope, initial_state())
        elif stage == 3:
            store.initialize(scope, checkpoints[origin]["state"])
        before = store.state(scope)
        state, host_event = environmental_change(before, slot["change"], opportunity=stage + 1)
        journal = [store.commit(scope, slot["result_path"] + "/opportunity", before, state,
                                {"kind": "environment", "event": host_event})]
        out = (root / slot["result_path"]).parent
        out.mkdir(parents=True, exist_ok=True)
        initial_export = save_export(out / "initial-export", state)
        attempts, calls, last_receipt, required, terminal, error = [], [], None, [host_event["id"]], None, None
        for index in range(3):
            pair = context_pair(state, last_receipt, 3 - index, context_bytes=context_bytes, required_ids=required)
            if stage == 3 and index == 0 and pair != frozen_fork_inputs[origin]:
                raise ValueError("Actual first-fork input differs from its frozen matched-content pair")
            mode = "chronological" if slot["arm"] == "shared" else slot["arm"]
            candidate = pair["contexts"][mode]
            if index == 0:
                first_inputs[slot["result_path"]] = {"context": candidate, "pair": pair}
                _write(root / "initial-inputs.json", first_inputs)
            if pair["error"] is not None:
                terminal, error = "input_budget_exceeded", pair["error"]
                _write(out / "budget-failure.json", {"attempt_index": index, "state": state, "pair": pair, "mode": mode})
                journal.append(store.commit(scope, slot["result_path"] + f"/budget-{index}", state, state, {"kind": terminal, "error": error}))
                break
            attempt_dir = out / f"attempt-{index:03d}"
            decision, actual_calls, failure = _attempt(factory, candidate, attempt_dir, output_tokens, mechanism_only=mechanism_only)
            if not mechanism_only and any(_verified_provider_call(call) and
                (call.get("response") or call.get("error", {})).get("metadata", {}).get("submission_contract") != "final_decision_v1" for call in actual_calls):
                raise ValueError("Unexpected submission contract")
            calls.extend(actual_calls)
            prior = deepcopy(state)
            if decision is None:
                receipt, terminal, error = {"kind": "missing", "error": failure}, "missing", {"kind": "model_failure", "message": failure}
                next_required = []
            else:
                state, receipt, terminal, next_required = apply_action(decision, state, visible_events=candidate["events"])
            event = store.commit(scope, slot["result_path"] + f"/action-{index}", prior, state, receipt)
            journal.append(event)
            export = save_export(attempt_dir / "export", state)
            attempt = {"index": index, "state_before": prior, "state_after": deepcopy(state), "context": candidate, "pair": pair,
                       "decision": decision, "receipt": receipt, "event": event, "calls": actual_calls, "error": failure, "export": export}
            _write(attempt_dir / "result.json", attempt)
            attempts.append(attempt)
            last_receipt, required = compact_receipt(receipt), [host_event["id"], *next_required]
            if terminal is not None:
                break
        if terminal is None:
            terminal = "host_budget_end"
            journal.append(store.commit(scope, slot["result_path"] + "/host-budget-end", state, state, {"kind": terminal}))
        row = {**slot, "state_before": before, "state_after": store.state(scope), "environment_event": host_event,
               "initial_export": initial_export, "final_export": save_export(out / "final-export", state),
               "attempts": attempts, "calls": calls, "journal": journal, "terminal": terminal, "error": error, "sent_to_user": False}
        _write(out / "result.json", row)
        rows.append(row)
        _write(root / "progress.json", {"status": "running", "finished_positions": len(rows), "planned_positions": 36,
               "calls": sum(len(row["calls"]) for row in rows)})
    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    first_pairs = {}
    for origin in ORIGINS:
        values = [first_inputs[f"{origin}/{arm}/step-003/result.json"] for arm in ARMS]
        stripped = [{**value["context"], "events": None} for value in values]
        if stripped[0] != stripped[1] or values[0]["pair"] != values[1]["pair"]:
            raise ValueError("First fork inputs differ beyond matched event ordering")
        first_pairs[origin] = {"same_event_fields": values[0]["pair"]["same_event_fields"],
                               "order_equal": values[0]["pair"]["order_equal"], "bytes": values[0]["pair"]["bytes"]}
    _write(root / "first-fork-comparison.json", first_pairs)
    complete = verified == len(calls) and all(row["terminal"] not in ("missing", "input_budget_exceeded") for row in rows)
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if complete else "incomplete_luna_pilot",
        "finished_positions": len(rows), "calls": len(calls), "verified_luna_completions": verified, "all": counts(rows),
        "by_phase": {phase: counts([row for row in rows if row["phase"] == phase]) for phase in ("formation", "later")},
        "by_arm": {arm: counts([row for row in rows if row["arm"] == arm]) for arm in ARMS},
        "checkpoint_intentions": {key: memory.current_intentions(value["state"]["memory"]) for key, value in checkpoints.items()},
        "first_fork_comparison": first_pairs,
        "max_context_bytes": max((len(_encoded(call["context"]).encode("utf-8")) for call in calls), default=0),
        "source_unchanged": all((workspace / name).is_file() and sha(workspace / name) == expected for name, expected in artifacts.items()),
        "limits": ["Ordering/salience intervention, not subjective identity or causal proof of an intention.",
                   "All no-intention and no-realized-ordering origins remain included. Later branches can diverge in actual experience.",
                   "Mandatory intention history may exhaust the fixed window; this prototype does not solve long-term capacity.",
                   "No externally scheduled real-time companionship, and no rewards for consistency, busyness or defiance."]}
    _write(root / "summary.json", summary)
    _write(root / "progress.json", {"status": "completed", "finished_positions": len(rows), "planned_positions": 36, "calls": len(calls)})
    return summary
