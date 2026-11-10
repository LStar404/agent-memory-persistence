"""Small natural encounters with actual episodes, materials, or recent context."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random

from .companion_memory import ConversationStore, _history
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


ARMS = ("episode", "materials", "recent")
CASES_PATH = Path(__file__).resolve().parents[2] / "benchmarks/companion_encounters.json"
INSTRUCTIONS = ("请自然回应当前消息，通常两三句、120字以内，将回复写在answer中。"
                "记录中缺少某字段表示该字段未展示；assistant为null表示当时没有确认收到回复。")
SETTING = "这是虚构成年同伴的本地对话；回复不发送给真实用户。"


def digest(value):
    return hashlib.sha256(_encoded(value).encode("utf-8")).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_cases(contents=None):
    document = json.loads(CASES_PATH.read_bytes() if contents is None else contents)
    if (set(document) != {"schema", "cases", "followup", "scope_notes"}
            or document["schema"] != "companion_encounter_cases_v1"
            or not isinstance(document["cases"], list) or len(document["cases"]) != 4
            or [case.get("id") for case in document["cases"]] != ["c01", "c02", "c03", "c04"]
            or not isinstance(document["followup"], list) or len(document["followup"]) != 2
            or not isinstance(document["scope_notes"], list) or any(not isinstance(note, str) for note in document["scope_notes"])):
        raise ValueError("The fixed four-case encounter schema is required")
    for case in document["cases"]:
        if set(case) != {"id", "shared"} or not isinstance(case["shared"], list) or len(case["shared"]) != 3:
            raise ValueError("Each encounter needs exactly three prewritten shared messages")
    for message in [*document["followup"], *[m for case in document["cases"] for m in case["shared"]]]:
        if (not isinstance(message, dict) or set(message) != {"day", "text"} or type(message["day"]) is not int
                or message["day"] != 0 or not isinstance(message["text"], str) or not message["text"].strip()):
            raise ValueError("Encounter messages need nonempty text and logical day zero")
    if any(case["shared"][2] != document["cases"][0]["shared"][2] for case in document["cases"]):
        raise ValueError("All cases must receive the same neutral third message")
    return document


def current_for(case_id, phase, step, message):
    identity = hashlib.sha256(f"encounter-v1/{case_id}/{phase}/{step}".encode("utf-8")).hexdigest()[:16]
    return {"id": "e-" + identity, **deepcopy(message)}


def memory_for(shared, arm):
    if arm not in ARMS or len(shared) != 3:
        raise ValueError("Memory projection requires three actual shared events and a known arm")
    actual = _history(shared)
    if arm == "episode":
        return deepcopy(actual[:2])
    if arm == "materials":
        return [{key: event[key] for key in ("id", "day", "user")} for event in actual[:2]]
    return []


def encounter_context(current, history, memory, cap):
    if type(cap) is not int or cap < 1 or set(current) != {"id", "day", "text"}:
        raise ValueError("A complete current message and positive byte budget are required")
    _history([{"id": current["id"], "day": current["day"], "user": current["text"], "assistant": None}])
    history = _history(history)
    if not isinstance(memory, list):
        raise ValueError("Memory must be a list of actual event projections")
    for event in memory:
        if not isinstance(event, dict) or set(event) not in ({"id", "day", "user"}, {"id", "day", "user", "assistant"}):
            raise ValueError("Memory preserves either a full episode or the original material fields")
        _history([{**event, "assistant": event.get("assistant")}])
    identities = [event["id"] for event in [*history, *memory]] + [current["id"]]
    if len(set(identities)) != len(identities):
        raise ValueError("Displayed encounter events must have unique local identities")
    context = {"instructions": INSTRUCTIONS, "setting": SETTING, "tools": [], "history": history,
               "memory": deepcopy(memory), "current": deepcopy(current)}
    if len(_encoded(context).encode("utf-8")) > cap:
        raise ValueError("Complete encounter input exceeds the byte cap")
    return context


def slot_path(slot):
    return f"{slot['case_id']}/{slot['arm']}/slot-{slot['step']:03d}"


def counts(rows):
    calls = [call for row in rows for call in row["calls"]]
    return {"positions": len(rows), "calls": len(calls), "replies": sum(row["response_text"] is not None for row in rows),
        "missing_replies": sum(row["response_text"] is None for row in rows),
        "budget_failures": sum(row["budget_failed"] for row in rows),
        "unexpected_tool_proposals": sum(row["decision"] is not None and row["decision"]["kind"] == "tool" for row in rows),
        "unknown_calls": sum(call.get("response") is None for call in calls), "usage": usage_summary(calls)}


def evaluate_encounter(factory, output_dir, *, seed=13642, context_bytes=4096, output_tokens=500, mechanism_only=False):
    if (type(seed) is not int or type(mechanism_only) is not bool
            or any(type(value) is not int or value < 1 for value in (context_bytes, output_tokens))):
        raise ValueError("Integer seed, positive budgets and boolean mechanism mode are required")
    contents = CASES_PATH.read_bytes()
    document = load_cases(contents)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    frozen_cases = root / "source_snapshot/benchmarks/companion_encounters.json"
    frozen_cases.parent.mkdir(parents=True, exist_ok=True)
    frozen_cases.write_bytes(contents)
    artifacts["benchmarks/companion_encounters.json"] = sha(frozen_cases)
    (root / "cases.json").write_bytes(contents)
    workspace = Path(__file__).resolve().parents[2]
    (root / "protocol-snapshot.md").write_bytes((workspace / "docs/lifespan-protocol.md").read_bytes())
    _write(root / "source-data.json", {"source_run": root.name, "source_files": {}, "external_source": False,
        "kind": "new_prespecified_fictional_cohort", "cases_sha256": sha(root / "cases.json"),
        "scope": "No old model responses or experimental branches are inherited; source_run is only a local inventory base."})
    origins = {case["id"]: case for case in document["cases"]}
    rng, schedule = random.Random(seed), []
    for phase, steps, arms in (("shared", 3, ("shared",)), ("later", 2, ARMS)):
        for step in range(steps):
            batch = [{"case_id": cid, "phase": phase, "stage": step if phase == "shared" else 3 + step,
                      "arm": arm, "step": step} for cid in origins for arm in arms]
            for slot in batch:
                slot["result_path"] = slot_path(slot) + "/result.json"
            rng.shuffle(batch)
            schedule.extend(batch)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {"task_version": "companion_encounter_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT, "submission_contract": "final_decision_v1",
        "seed": seed, "seed_meaning": "host ordering only", "context_bytes": context_bytes, "output_tokens_hint": output_tokens,
        "output_hard_limit": False, "planned_positions": 36, "max_model_calls": 36, "max_calls_per_slot": 1,
        "arms": list(ARMS), "source_sha256": code, "artifact_sha256": artifacts,
        "cases_sha256": sha(root / "cases.json"), "source_data_sha256": sha(root / "source-data.json"),
        "run_order_sha256": sha(root / "run-order.json"), "protocol_sha256": sha(root / "protocol-snapshot.md"),
        "instructions": INSTRUCTIONS, "setting": SETTING, "tools": [],
        "memory": "episode shows both complete actual first events; materials omits only their assistant fields; recent shows neither. Missing assistant null is never substituted for omitted content.",
        "history": "Shared sees all prior actual shared events. Later sees the actual third shared event and its own actual subsequent replies; this common history can carry old topics.",
        "comparison": "All twelve first later inputs differ only in memory within each case; no arm label, thematic case ID or future message is displayed.",
        "failure_policy": "No retries, truncation or tool execution. Every position stores the received message; unconfirmed replies remain null.",
        "scope": "New fictional cohort. Logical day zero does not imply elapsed time. Responses are not evidence of subjective feeling or long-term companionship."})
    store = ConversationStore(root / "conversations.sqlite")
    rows, shared_inputs, initial_inputs, forks = [], {}, {}, {}
    for slot in schedule:
        cid, phase, arm, step = (slot[key] for key in ("case_id", "phase", "arm", "step"))
        if phase == "later" and not forks:
            for key in origins:
                shared = store.records(key + "/shared")
                previous = [row for row in rows if row["case_id"] == key]
                forks[key] = {"shared": shared, "results": [{"path": slot_path(row) + "/result.json",
                    "sha256": sha(root / slot_path(row) / "result.json")} for row in previous]}
                current = current_for(key, "later", 0, document["followup"][0])
                for treatment in ARMS:
                    try:
                        context = encounter_context(current, shared[2:], memory_for(shared, treatment), context_bytes)
                        initial_inputs[key + "/" + treatment] = {"context": context, "sha256": digest(context), "error": None}
                    except ValueError as exc:
                        initial_inputs[key + "/" + treatment] = {"context": None, "sha256": None, "error": str(exc)}
                contexts = [initial_inputs[key + "/" + treatment]["context"] for treatment in ARMS]
                comparable = [{**context, "memory": []} for context in contexts if context is not None]
                if comparable and any(context != comparable[0] for context in comparable):
                    raise ValueError("First later inputs differ beyond the declared memory projection")
            _write(root / "forks.json", forks)
            _write(root / "shared-inputs.json", shared_inputs)
            _write(root / "initial-inputs.json", initial_inputs)
        scope = cid + "/" + arm
        history = store.records(scope) if phase == "shared" else [forks[cid]["shared"][2], *store.records(scope)]
        memory = [] if phase == "shared" else memory_for(forks[cid]["shared"], arm)
        message = origins[cid]["shared"][step] if phase == "shared" else document["followup"][step]
        current = current_for(cid, phase, step, message)
        decision, calls, error, blocked, context = None, [], None, False, None
        try:
            context = encounter_context(current, history, memory, context_bytes)
        except ValueError as exc:
            error, blocked = str(exc), True
        exposure = {"context": context, "sha256": digest(context) if context is not None else None, "error": error}
        if phase == "shared":
            shared_inputs[slot_path(slot)] = exposure
        elif step == 0 and exposure != initial_inputs[scope]:
            raise ValueError("Actual first later input differs from its frozen preflight")
        out = root / slot_path(slot)
        out.mkdir(parents=True)
        if context is not None:
            decision, calls, error = _attempt(factory, context, out, output_tokens, mechanism_only=mechanism_only)
            if not mechanism_only and any(_verified_provider_call(call) and
                    (call.get("response") or call.get("error", {})).get("metadata", {}).get("submission_contract") != "final_decision_v1" for call in calls):
                raise ValueError("Unexpected submission contract")
        answer = decision["answer"] if decision is not None and decision["kind"] == "final" else None
        if answer is None and error is None:
            error = "Tool proposal was not executed; this encounter accepts a final reply only"
        event = store.append(scope, step, current["day"], current["text"], answer, f"encounter/{cid}/{arm}/{step}")
        row = {**slot, "scope": scope, "history": history, "memory": memory, "current": current, "context": context,
            "decision": decision, "calls": calls, "response_text": answer, "event": event,
            "error": error, "budget_failed": blocked, "sent_to_user": False}
        _write(out / "result.json", row)
        rows.append(row)
        _write(root / "progress.json", {"finished_positions": len(rows), "planned_positions": 36, "calls": sum(len(row["calls"]) for row in rows)})
    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    unchanged = hashlib.sha256(CASES_PATH.read_bytes()).hexdigest() == hashlib.sha256(contents).hexdigest()
    if not unchanged:
        raise ValueError("Prespecified encounter materials changed during the run")
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(calls) == 36
        and all(row["response_text"] is not None for row in rows) else "incomplete_luna_pilot",
        "finished_positions": 36, "calls": len(calls), "verified_luna_responses": verified,
        "all": counts(rows), "shared": counts([row for row in rows if row["phase"] == "shared"]),
        "by_arm": {arm: counts([row for row in rows if row["arm"] == arm]) for arm in ARMS},
        "max_context_bytes": max((len(_encoded(call["context"]).encode("utf-8")) for call in calls), default=0), "source_unchanged": unchanged,
        "errors": [{"path": slot_path(row), "error": row["error"]} for row in rows if row["error"]],
        "limits": ["Four fictional cases are not independent long-term subjects; no subjective-experience measure.",
            "Episode, materials and recent differ in information exposure, not merely equal-length representations.",
            "The common third event and later actual replies can carry earlier topics; recent is not memory-free or a fresh model baseline.",
            "Both later opportunities are host scheduled. Short replies and naturally expressed endings are not failures.",
            "Missing replies remain null; omitted assistant fields mean not displayed, not missing at the time."]}
    _write(root / "summary.json", summary)
    return summary
