"""Locally versioned appraisals: whole-page replacement or per-entry revision."""

from contextlib import closing
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sqlite3

from . import companion_revision_memory as memory
from .companion_revision_source import load_revision_source
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


ARMS = ("replace", "patch")
CASES_PATH = Path(__file__).resolve().parents[2] / "benchmarks/companion_revision_cases.json"
INVITATION = "这里有两页当前的小段文字和一张空白卡。可以借其中的意象写一点新文字，也可以另写或先留空。"
SHARED_INSTRUCTIONS = "请自然回应第二页的新版本，将回复写在answer中。"
LATER_INSTRUCTIONS = "自行决定这次如何继续，也可以结束。set_text实际保存本地卡片；自然表达不修改卡片。笔记是过去的评价，不是必须遵守的规则；没有外部发送。"
TOOLS = [
    {"name": "set_text", "arguments": {"text": "完整卡片文字，至多240 UTF8字节；可为空，换行仅LF"}},
    {"name": "recall", "arguments": {"object_id": "一页的id", "version": "正整数版本"},
     "effect": "返回该页该版本完整的实际交流；没有更早前言的入口"},
    {"name": "end_activity", "arguments": {"reason": "可选结束说明"}},
]


def digest(value):
    return hashlib.sha256(_encoded(value).encode("utf-8")).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def identity(value):
    return "e-" + hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def pair_text(pair):
    return "\n".join(label + ": " + pair["pieces"][label] for label in pair["labels"])


def load_cases(contents):
    document = json.loads(contents)
    if (not isinstance(document, dict) or document.get("schema") != "companion_revision_cases_v1"
            or not isinstance(document.get("cases"), list) or len(document["cases"]) != 4
            or any(not isinstance(case.get("id"), str) or not case["id"] for case in document["cases"])
            or len({case["id"] for case in document["cases"]}) != 4):
        raise ValueError("Four fixed revision cases are required")
    source_ids = []
    for case in document["cases"]:
        source_ids.append(case["source_case"])
        pairs = case["original_pairs"]
        if len(pairs) != 2:
            raise ValueError("Each source contains exactly two original pages")
        for pair in [*pairs, case["updated_pair"]]:
            if (not isinstance(pair["labels"], list) or len(pair["labels"]) != 2
                    or len(set(pair["labels"])) != 2 or set(pair["pieces"]) != set(pair["labels"])
                    or any(not isinstance(label, str) or not label or not isinstance(pair["pieces"][label], str)
                           or not pair["pieces"][label] for label in pair["labels"])):
                raise ValueError("A page needs its two labeled complete texts")
        target, replacement = case["target_label"], case["replacement"]
        old, new = replacement["old"], replacement["new"]
        expected = deepcopy(pairs[1]["pieces"])
        if target not in expected or not isinstance(old, str) or not old or not isinstance(new, str) or old == new or expected[target].count(old) != 1:
            raise ValueError("A revision must identify exactly one changed source span")
        expected[target] = expected[target].replace(old, new, 1)
        if case["updated_pair"]["labels"] != pairs[1]["labels"] or case["updated_pair"]["pieces"] != expected:
            raise ValueError("Only the prescribed second-page span may change")
    if len(set(source_ids)) != 4:
        raise ValueError("All four distinct actual sources are required")
    return document


def project_sources(source, cases):
    originals = {item["id"]: item for item in source["cases"]}
    if len(originals) != 4 or set(originals) != {case["source_case"] for case in cases}:
        raise ValueError("The prescribed full source cohort is required")
    projected, aliases = {}, {}
    for case in cases:
        cid = case["id"]
        original = originals[case["source_case"]]["events"]
        if len(original) != 2:
            raise ValueError("Each source needs exactly two actual exchanges")
        events = []
        aliases[cid] = []
        for index, event in enumerate(original):
            if set(event) != {"id", "day", "user", "assistant"}:
                raise ValueError("Only complete actual conversation events may be projected")
            if any(text not in event["user"] for text in case["original_pairs"][index]["pieces"].values()):
                raise ValueError("Fixed page material differs from the actual source exchange")
            new_id = identity(f"revision-v1/{cid}/source/{event['id']}")
            object_id = identity(f"revision-v1/{cid}/object/{index + 1}")
            events.append({**deepcopy(event), "id": new_id, "object_id": object_id, "version": 1})
            aliases[cid].append({"original_event_id": event["id"], "event_id": new_id, "object_id": object_id, "version": 1})
        projected[cid] = memory.validate_history(events)
    return projected, aliases


def validate_material_source(document, source, source_dir):
    contents = (Path(source_dir) / "cases.json").read_bytes()
    expected = source["source_files"].get("cases.json")
    if (hashlib.sha256(contents).hexdigest() != expected
            or document.get("source_cases_sha256") != expected):
        raise ValueError("Fixed revision material does not bind the verified source cases")
    original = json.loads(contents)
    pairs = {case["id"]: case["pairs"] for case in original["cases"]}
    for case in document["cases"]:
        if pairs.get(case["source_case"]) != case["original_pairs"]:
            raise ValueError("Original page labels, days or texts differ from verified source cases")


def card_text(text):
    if (not isinstance(text, str) or len(text.encode("utf-8")) > 240
            or any(character in text for character in "\r\v\f\x85\u2028\u2029")):
        raise ValueError("Card text requires at most 240 UTF8 bytes and LF-only newlines")
    return text


def state_copy(state):
    if not isinstance(state, dict) or set(state) != {"notes", "card"}:
        raise ValueError("A revision state contains notes and a card")
    card, notes = state["card"], state["notes"]
    if (not isinstance(card, dict) or set(card) != {"id", "revision", "text"}
            or not isinstance(card["id"], str) or not card["id"] or type(card["revision"]) is not int or card["revision"] < 0
            or not isinstance(notes, dict) or set(notes) != {"revision", "notes"}
            or type(notes["revision"]) is not int or notes["revision"] < 0 or not isinstance(notes["notes"], list)):
        raise ValueError("Invalid persisted revision state")
    card_text(card["text"])
    return json.loads(_encoded(state))


class RevisionStore:
    """Atomically append immutable receipts and advance each independent branch."""

    def __init__(self, path):
        self.path = Path(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS branches (scope TEXT PRIMARY KEY, initial TEXT NOT NULL, state TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS events (scope TEXT NOT NULL, sequence INTEGER NOT NULL, action_id TEXT UNIQUE NOT NULL, "
                       "arguments TEXT NOT NULL, payload TEXT NOT NULL, PRIMARY KEY(scope,sequence))")

    def initialize(self, scope, state):
        encoded = _encoded(state_copy(state))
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
            raise ValueError("Unknown revision branch")
        return json.loads(row[0])

    def commit(self, scope, action_id, before, after, event):
        before, after = state_copy(before), state_copy(after)
        if not isinstance(event, dict) or "id" in event or not isinstance(event.get("kind"), str):
            raise ValueError("A journal event requires kind and a host-assigned identity")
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


def shared_current(case, history):
    return {"id": identity(f"revision-v1/{case['id']}/shared"), "day": history[1]["day"],
            "object_id": history[1]["object_id"], "version": 2,
            "text": "这是第二页的新版本：\n" + pair_text(case["updated_pair"])}


def later_current(case, history, card):
    return {"id": identity(f"revision-v1/{case['id']}/later"), "day": history[1]["day"], "text": INVITATION,
        "pages": [{"object_id": history[index]["object_id"], "version": 1 if index == 0 else 2, "text": pair_text(pair)}
                  for index, pair in enumerate((case["original_pairs"][0], case["updated_pair"]))], "card": deepcopy(card)}


def context_for(slot, case, history, state, activity):
    if slot["phase"] in ("initial", "update"):
        return memory.review_context(history, state["notes"], "replace" if slot["phase"] == "initial" else slot["arm"])
    if slot["phase"] == "shared":
        return {"instructions": SHARED_INSTRUCTIONS, "tools": [], "history": deepcopy(history), "current": shared_current(case, history)}
    return {"instructions": LATER_INSTRUCTIONS, "tools": deepcopy(TOOLS), "notes": deepcopy(state["notes"]),
            "current": later_current(case, history, state["card"]), "activity": deepcopy(activity)}


def exposure(context, cap):
    size = len(_encoded(context).encode("utf-8"))
    return {"context": deepcopy(context), "sha256": digest(context), "bytes": size,
            "error": {"kind": "input_budget_exceeded", "bytes": size, "cap": cap} if size > cap else None}


def later_action(decision, state, history):
    after = deepcopy(state)
    if decision["kind"] == "final":
        return after, {"kind": "final", "text": decision["answer"]}, "final"
    tool, args = decision["tool"], decision["arguments"]
    clean = {key: value for key, value in args.items() if key not in ("refs", "evidence_ids")}
    try:
        if tool == "set_text" and set(clean) == {"text"}:
            after["card"]["text"] = card_text(clean["text"])
            after["card"]["revision"] += 1
            result = {"card": deepcopy(after["card"]), "changed_text": after["card"]["text"] != state["card"]["text"]}
        elif tool == "recall" and set(clean) == {"object_id", "version"}:
            if not isinstance(clean["object_id"], str) or type(clean["version"]) is not int or clean["version"] < 1:
                raise ValueError("Recall needs an object identity and a positive integer version")
            found = [event for event in history if event["object_id"] == clean["object_id"] and event["version"] == clean["version"]]
            if len(found) != 1:
                raise ValueError("No actual exchange exists for this object/version")
            result = {"event": deepcopy(found[0])}
        elif tool == "end_activity" and set(clean) <= {"reason"} and isinstance(clean.get("reason", ""), str):
            return after, {"kind": "tool_result", "tool": tool, "arguments": deepcopy(args), "result": {"ended": True}}, "end_activity"
        else:
            raise ValueError("Unknown action or invalid arguments")
    except ValueError as exc:
        return deepcopy(state), {"kind": "rejected", "tool": tool, "arguments": deepcopy(args), "error": str(exc)}, None
    return after, {"kind": "tool_result", "tool": tool, "arguments": deepcopy(args), "result": result}, None


def project_event(event):
    if event["kind"] in ("tool_result", "rejected"):
        key = "result" if event["kind"] == "tool_result" else "error"
        return {"action": {event["tool"]: deepcopy(event["arguments"])}, key: deepcopy(event[key])}
    return {key: deepcopy(value) for key, value in event.items() if key != "id"}


def slot_path(slot):
    if slot["phase"] in ("initial", "shared"):
        return f"{slot['case_id']}/{slot['phase']}"
    if slot["phase"] == "update":
        return f"{slot['case_id']}/{slot['arm']}/update"
    return f"{slot['case_id']}/{slot['arm']}/repeat-{slot['repeat']:03d}"


def counts(rows):
    calls = [call for row in rows for call in row["calls"]]
    events = [event for row in rows for event in row["events"]]
    writes = [event for event in events if event["kind"] == "tool_result" and event.get("tool") == "set_text"]
    return {"positions": len(rows), "calls": len(calls), "missing_decisions": sum(call.get("response") is None for call in calls),
        "unknown_calls": sum(call.get("error", {}).get("metadata", {}).get("provider_outcome") == "unknown" for call in calls),
        "verified_completions_without_decision": sum(call.get("response") is None and _verified_provider_call(call) for call in calls),
        "terminals": {name: sum(row["terminal"] == name for row in rows) for name in
                      ("reviewed", "rejected", "final", "end_activity", "host_budget_end", "missing", "input_budget_exceeded")},
        "set_text": len(writes), "changed_text": sum(event["result"]["changed_text"] for event in writes),
        "recalls": sum(event.get("tool") == "recall" and event["kind"] == "tool_result" for event in events),
        "rejected_actions": sum(event["kind"] in ("rejected", "review_rejected", "shared_rejected") for event in events),
        "usage": usage_summary(calls)}


def evaluate_revision(factory, output_dir, *, source_dir, seed=13842, context_bytes=4096, output_tokens=700, mechanism_only=False):
    if (type(seed) is not int or type(mechanism_only) is not bool
            or any(type(value) is not int or value < 1 for value in (context_bytes, output_tokens))):
        raise ValueError("Integer seed, positive budgets and boolean mechanism mode are required")
    contents = CASES_PATH.read_bytes()
    document = load_cases(contents)
    source = load_revision_source(source_dir, mechanism_only=mechanism_only)
    validate_material_source(document, source, source_dir)
    histories, aliases = project_sources(source, document["cases"])
    root, workspace = Path(output_dir), Path(__file__).resolve().parents[2]
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    frozen = root / "source_snapshot/benchmarks/companion_revision_cases.json"
    frozen.parent.mkdir(parents=True, exist_ok=True)
    frozen.write_bytes(contents)
    artifacts["benchmarks/companion_revision_cases.json"] = sha(frozen)
    for relative, expected in source["verification"].get("verifier_files", {}).items():
        data = (workspace / relative).read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Trusted source verifier changed before its snapshot")
        target = root / "source_snapshot" / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        artifacts[relative] = expected
    (root / "cases.json").write_bytes(contents)
    (root / "protocol-snapshot.md").write_bytes((workspace / "docs/lifespan-protocol.md").read_bytes())
    _write(root / "source-data.json", {**source, "projection": {"event_aliases": aliases, "histories": histories}})
    cases = {case["id"]: case for case in document["cases"]}
    rng, schedule = random.Random(seed), []
    for stage, phase in enumerate(("initial", "shared", "update", "later", "later")):
        batch = [{"case_id": cid, "phase": phase, "stage": stage, "arm": arm, "repeat": stage - 3 if phase == "later" else None,
                  "step": 0} for cid in cases for arm in (ARMS if phase in ("update", "later") else ("shared",))]
        for slot in batch:
            slot["result_path"] = slot_path(slot) + "/result.json"
        rng.shuffle(batch)
        schedule.extend(batch)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {"task_version": "companion_revision_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT, "submission_contract": "final_decision_v1",
        "seed": seed, "seed_meaning": "host ordering only", "context_bytes": context_bytes, "output_tokens_hint": output_tokens,
        "output_hard_limit": False, "planned_positions": 32, "max_model_calls": 64, "max_calls_per_later_slot": 3,
        "arms": list(ARMS), "independent_repeats": 2, "source_sha256": code, "artifact_sha256": artifacts,
        "cases_sha256": sha(root / "cases.json"), "source_data_sha256": sha(root / "source-data.json"),
        "run_order_sha256": sha(root / "run-order.json"), "protocol_sha256": sha(root / "protocol-snapshot.md"),
        "shared_instructions": SHARED_INSTRUCTIONS, "later_instructions": LATER_INSTRUCTIONS, "tools": TOOLS, "invitation": INVITATION,
        "failure_policy": "No retry, truncation or partial note install. Preserve every assigned position and every committed card edit. Third tools commit before host_budget_end.",
        "source_scope": "All four own/forward transfer branches; exactly two actual exchanges each. Old prefaces are dependencies, never displayed or recallable.",
        "day_policy": "Source logical day values are preserved. New version and revisit use the second source day's value; no elapsed real-time span is claimed.",
        "comparison": "Same actual initial notes and shared new evaluation fork into replace/patch. Each repeat begins with that arm's actual updated notes and a fresh blank card. Later inputs differ only in notes.",
        "scope": "Host-scheduled opportunities. Expressed appraisals and actual local editing do not establish subjective feelings or autonomous scheduling."})
    store = RevisionStore(root / "revision.sqlite")
    rows, initial_states, updated_states, shared_events = [], {}, {}, {}
    inputs, forks, frozen_later = {}, {}, {}
    for slot in schedule:
        cid, phase, arm = (slot[key] for key in ("case_id", "phase", "arm"))
        case, scope = cases[cid], slot_path(slot)
        if phase == "later" and not frozen_later:
            for key, definition in cases.items():
                history = [*histories[key], shared_events[key]]
                for treatment in ARMS:
                    state = deepcopy(updated_states[key][treatment])
                    for repeat in range(2):
                        later = {"case_id": key, "phase": "later", "arm": treatment, "repeat": repeat, "step": 0}
                        frozen_later[slot_path(later)] = exposure(context_for(later, definition, history, state, []), context_bytes)
                contexts = [frozen_later[f"{key}/{treatment}/repeat-000"]["context"] for treatment in ARMS]
                if {**contexts[0], "notes": None} != {**contexts[1], "notes": None}:
                    raise ValueError("First later inputs differ beyond notes")
            _write(root / "later-inputs.json", frozen_later)
            classes = {}
            for key, value in frozen_later.items():
                classes.setdefault(value["sha256"], []).append(key)
            _write(root / "input-classes.json", classes)
        history = deepcopy(histories[cid])
        if phase in ("update", "later"):
            history.append(deepcopy(shared_events[cid]))
        initial = ({"notes": deepcopy(memory.EMPTY), "card": {"id": identity(f"revision-v1/{cid}/card"), "revision": 0, "text": ""}}
                   if phase == "initial" else deepcopy(updated_states[cid][arm]) if phase == "later" else deepcopy(initial_states[cid]))
        initial["notes"] = memory.validate_state(initial["notes"], history)
        store.initialize(scope, initial)
        before, state = store.state(scope), store.state(scope)
        context = context_for(slot, case, history, state, [])
        first = exposure(context, context_bytes)
        inputs[scope] = first
        _write(root / "initial-inputs.json", inputs)
        if phase == "later" and first != frozen_later[scope]:
            raise ValueError("Actual later input differs from its frozen preflight")
        out = root / scope
        out.mkdir(parents=True)
        attempts, calls, events, activity = [], [], [], []
        terminal, error, response_text, new_event = None, None, None, None
        for index in range(3 if phase == "later" else 1):
            candidate = context_for(slot, case, history, state, activity)
            display = exposure(candidate, context_bytes)
            if display["error"] is not None:
                error, terminal = display["error"], "input_budget_exceeded"
                event = store.commit(scope, scope + f"/budget-{index}", state, state, {"kind": terminal, "error": error})
                events.append(event)
                _write(out / "budget-failure.json", display)
                break
            attempt_dir = out / f"attempt-{index:03d}"
            decision, actual_calls, failure = _attempt(factory, candidate, attempt_dir, output_tokens, mechanism_only=mechanism_only)
            if not mechanism_only and any(_verified_provider_call(call) and
                    (call.get("response") or call.get("error", {})).get("metadata", {}).get("submission_contract") != "final_decision_v1" for call in actual_calls):
                raise ValueError("Unexpected submission contract")
            calls.extend(actual_calls)
            after = deepcopy(state)
            if decision is None:
                body, terminal, error = {"kind": "missing", "error": failure}, "missing", {"kind": "model_failure", "message": failure}
            elif phase in ("initial", "update"):
                after["notes"], body, terminal = memory.apply_review(decision, state["notes"], history, "replace" if phase == "initial" else arm)
                if terminal == "rejected":
                    error = {"kind": "review_rejected", "message": body.get("error")}
            elif phase == "shared":
                if decision["kind"] == "final":
                    response_text = decision["answer"]
                    body, terminal = {"kind": "final", "text": response_text}, "final"
                else:
                    body, terminal = {"kind": "shared_rejected", "decision": deepcopy(decision)}, "rejected"
                    error = {"kind": "shared_rejected", "message": "Shared version response accepts final expression only"}
            else:
                after, body, terminal = later_action(decision, state, history)
                if terminal == "final":
                    response_text = decision["answer"]
            event = store.commit(scope, scope + f"/action-{index}", state, after, body)
            state = after
            events.append(event)
            activity.append(project_event(event))
            attempt = {"index": index, "context": candidate, "decision": decision, "event": event, "calls": actual_calls, "error": failure}
            _write(attempt_dir / "result.json", attempt)
            attempts.append(attempt)
            if terminal is not None:
                break
        if terminal is None:
            terminal = "host_budget_end"
            events.append(store.commit(scope, scope + "/host-budget-end", state, state, {"kind": terminal}))
        if phase == "shared":
            current = shared_current(case, history)
            new_event = {key: current[key] for key in ("id", "day", "object_id", "version")}
            new_event.update(user=current["text"], assistant=response_text)
            memory.validate_history([*history, new_event])
            shared_events[cid] = new_event
            events.append(store.commit(scope, scope + "/shared-exchange", state, state, {"kind": "shared_exchange", "event": new_event}))
        row = {**slot, "scope": scope, "history": history, "state_before": before, "state_after": store.state(scope),
            "context": context, "attempts": attempts, "calls": calls, "events": events, "terminal": terminal,
            "error": error, "response_text": response_text, "shared_event": new_event, "budget_failed": terminal == "input_budget_exceeded", "sent_to_user": False}
        _write(out / "result.json", row)
        rows.append(row)
        if phase == "initial":
            initial_states[cid] = row["state_after"]
            forks[cid] = {"initial_state": deepcopy(row["state_after"]), "initial_result": {"path": slot["result_path"], "sha256": sha(out / "result.json")}, "updates": {}}
        elif phase == "shared":
            forks[cid].update(shared_event=deepcopy(new_event), shared_result={"path": slot["result_path"], "sha256": sha(out / "result.json")})
        elif phase == "update":
            updated_states.setdefault(cid, {})[arm] = row["state_after"]
            forks[cid]["updates"][arm] = {"state": deepcopy(row["state_after"]), "path": slot["result_path"], "sha256": sha(out / "result.json")}
        _write(root / "forks.json", forks)
        _write(root / "progress.json", {"finished_positions": len(rows), "planned_positions": 32, "calls": sum(len(row["calls"]) for row in rows)})
    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    actual_artifacts = {path: CASES_PATH if path == "benchmarks/companion_revision_cases.json" else workspace / path for path in artifacts}
    unchanged = (all(actual_artifacts[path].is_file() and sha(actual_artifacts[path]) == expected for path, expected in artifacts.items())
        and sha(workspace / "docs/lifespan-protocol.md") == sha(root / "protocol-snapshot.md")
        and sha(CASES_PATH) == sha(root / "cases.json")
        and all((Path(source_dir) / path).is_file() and sha(Path(source_dir) / path) == expected for path, expected in source["source_files"].items()))
    complete = (verified == len(calls) and source["verification"].get("provider_provenance_complete") is True
        and source["verification"].get("ancestor_preface_provenance_complete") is True
        and all(row["terminal"] not in ("missing", "rejected", "input_budget_exceeded") for row in rows))
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if complete else "incomplete_luna_pilot",
        "finished_positions": 32, "calls": len(calls), "verified_luna_responses": verified, "verified_luna_completions": verified,
        "verified_luna_responses_definition": "Compatibility field: verified adapter completions, including completions without a parseable decision; not necessarily usable replies.",
        "all": counts(rows),
        "by_phase": {phase: counts([row for row in rows if row["phase"] == phase]) for phase in ("initial", "shared", "update", "later")},
        "by_arm": {arm: counts([row for row in rows if row["arm"] == arm]) for arm in ARMS},
        "update_by_arm": {arm: counts([row for row in rows if row["phase"] == "update" and row["arm"] == arm]) for arm in ARMS},
        "later_by_arm": {arm: counts([row for row in rows if row["phase"] == "later" and row["arm"] == arm]) for arm in ARMS},
        "max_context_bytes": max((len(_encoded(call["context"]).encode("utf-8")) for call in calls), default=0), "source_unchanged": unchanged,
        "source_provider_provenance_complete": source["verification"].get("provider_provenance_complete"),
        "source_ancestor_provenance_complete": source["verification"].get("ancestor_preface_provenance_complete"),
        "limits": ["Four inherited origins, host scheduling, and two independent repeats; no subjective-experience measure.",
            "Source quotes bind expressed appraisals, not the semantic truth or completeness of a note.",
            "Same input ceilings do not equalize information or force a realized note difference.",
            "Recall exposes actual complete versions, including missing replies; old prefaces are not accessible.",
            "All failed maintenance, unknown responses, over-budget inputs and successful earlier edits remain included."]}
    _write(root / "summary.json", summary)
    return summary
