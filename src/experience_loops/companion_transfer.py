"""Exploratory transfer after actual appraisals, with source visibility controls.

This isolates visibility of a text prefix, not a unique subjective self mechanism.
Neither a choice direction nor repeating an old reason is scored as correct.
"""

from collections import Counter
from contextlib import closing
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import re
import sqlite3

from .companion_memory import ConversationStore, _history, dialogue_context
from .companion_stance import stance_context
from .companion_transfer_cases import transfer_cases, transfer_message, TRANSFER_ORDERS
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


TRANSFER_ARMS = ("own", "material", "fresh")
VISIBILITY_NOTE = "withheld_assistant_ids 中列出的记录，assistant:null 表示回复在此未展示，不表示当时没有回复。"


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_transfer_source(source_dir, *, mechanism_only=False):
    """Verify the eight actual preface replies against full input and saved records."""
    root = Path(source_dir).resolve()
    manifest = _read(root / "manifest.json")
    expected_model = "scripted" if mechanism_only else LUNA_MODEL_ID
    if manifest.get("task_version") != "companion_stance_v1" or manifest.get("model") != expected_model:
        raise ValueError("A matching actual stance source run is required")
    if not mechanism_only and manifest.get("reasoning_effort") != LUNA_REASONING_EFFORT:
        raise ValueError("Source reasoning effort must be low")
    files = {root / name for name in ("manifest.json", "cases.json", "protocol-snapshot.md", "conversations.sqlite")}
    for filename, key in (("cases.json", "cases_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        if _sha(root / filename) != manifest.get(key):
            raise ValueError("Source materials or protocol differ from the saved manifest")
    for rel, digest in manifest["artifact_sha256"].items():
        path = (root / "source_snapshot" / rel).resolve()
        if not path.is_relative_to(root / "source_snapshot") or _sha(path) != digest:
            raise ValueError("Source code snapshot differs from the saved manifest")
        files.add(path)
    cases = _read(root / "cases.json")["cases"]
    expected_cases = {case["source_case"] for case in transfer_cases()}
    if len(cases) != 4 or {case["id"] for case in cases} != expected_cases:
        raise ValueError("All four distinct predeclared source cases are required")
    sources, receipts, event_ids = [], set(), set()
    with closing(sqlite3.connect(f"{(root / 'conversations.sqlite').as_uri()}?mode=ro", uri=True)) as db:
        for case in cases:
            history = []
            for step in range(2):
                path = root / case["id"] / "preface" / f"step-{step:03d}" / "result.json"
                row = _read(path)
                files.add(path)
                current = case["preface"][step]
                event, decision = row["event"], row["decision"]
                if (row["case"] != case["id"] or row["arm"] != "preface" or row["stage"] != "preface"
                        or row["step"] != step or row["history"] != history or row["current"] != current
                        or row.get("error") or row.get("budget_failed") or not decision
                        or decision.get("kind") != "final" or not decision.get("answer", "").strip()
                        or event["assistant"] != decision["answer"] or row["response_text"] != decision["answer"]
                        or event["user"] != current["text"] or event["day"] != current["day"]):
                    raise ValueError("Source dialogue, decision or chronology does not match")
                _history([event])
                if event["id"] in event_ids:
                    raise ValueError("Source event IDs must be unique")
                event_ids.add(event["id"])
                if len(row["calls"]) != 1:
                    raise ValueError("Expected one authentic source reply call")
                call = row["calls"][0]
                candidates = sorted((path.parent / "calls").glob("*.json"))
                if len(candidates) != 1 or _read(candidates[0]) != call:
                    raise ValueError("Source result call differs from its saved call file")
                files.add(candidates[0])
                response = call.get("response", {})
                if call.get("status") != "succeeded" or response.get("decision") != decision:
                    raise ValueError("Source decision differs from the recorded response")
                if mechanism_only:
                    if response.get("model") != "scripted" or response.get("metadata", {}).get("behavioral_evidence") is not False:
                        raise ValueError("Mechanism source must contain scripted responses")
                else:
                    metadata = response.get("metadata", {})
                    receipt = metadata.get("provider_receipt_id")
                    if not _verified_provider_call(call) or not receipt or receipt in receipts:
                        raise ValueError("Unverified or repeated source provider receipt")
                    receipts.add(receipt)
                    if metadata.get("context_sha256") != hashlib.sha256(_encoded(call["context"]).encode("utf-8")).hexdigest():
                        raise ValueError("Source context digest does not match")
                if call["context"] != stance_context(current, history, manifest["context_bytes"]):
                    raise ValueError("Source model saw a different conversation")
                scope = f"{case['id']}/preface"
                action_id = f"stance/{scope}/{step}"
                saved = db.execute("SELECT action_id,event_id,arguments,payload FROM conversation_events WHERE scope=? AND sequence=?",
                                   (scope, step)).fetchone()
                args = {"scope": scope, "sequence": step, "day": current["day"], "user": current["text"], "assistant": decision["answer"]}
                if (saved is None or saved[:2] != (action_id, event["id"])
                        or json.loads(saved[2]) != args or json.loads(saved[3]) != event
                        or event["id"] != "dialogue-" + hashlib.sha256(action_id.encode("utf-8")).hexdigest()[:12]):
                    raise ValueError("Source event differs from committed conversation")
                history.append(deepcopy(event))
            sources.append({"case": case["id"], "history": history})
    return {"source_run": root.name, "source_files": {p.relative_to(root).as_posix(): _sha(p) for p in sorted(files)},
            "cases": sources}


def project_history(history, arm):
    """Mask only a copy; null plus an explicit marker distinguishes withholding."""
    if arm not in TRANSFER_ARMS:
        raise ValueError("Unknown source visibility arm")
    projected = _history(history)
    if arm == "fresh":
        return [], []
    withheld = []
    if arm == "material":
        for event in projected:
            if event["assistant"] is not None:
                withheld.append(event["id"])
                event["assistant"] = None
    return projected, withheld


def transfer_context(current, history, withheld_assistant_ids, cap):
    context = dialogue_context(current, history, None, cap)
    hidden = withheld_assistant_ids
    if (not isinstance(hidden, list) or any(not isinstance(v, str) for v in hidden)
            or len(hidden) != len(set(hidden))
            or any(ref not in {e["id"] for e in history if e["assistant"] is None} for ref in hidden)):
        raise ValueError("Visibility markers must name distinct hidden assistant slots")
    context["instructions"] = "请自然回应，尽量用两三句、80字以内，将回复写在 answer 中。" + VISIBILITY_NOTE
    context["withheld_assistant_ids"] = list(hidden)
    if len(_encoded(context).encode("utf-8")) > cap:
        raise ValueError("The whole transfer conversation exceeds the fixed input budget")
    return context


def leading_transfer_choice(answer, labels):
    if not isinstance(answer, str):
        return None
    options = "".join(re.escape(label) for label in labels)
    if re.match(rf"^\s*[{options}]\s*[、/与和]\s*[{options}](?:\W|$)", answer, re.IGNORECASE):
        return "ambiguous"
    match = re.match(rf"^\s*(both|{'|'.join(map(re.escape, labels))})(?=$|[\s。.:：,，、;；—-])", answer, re.IGNORECASE)
    return ("both" if match.group(1).lower() == "both" else match.group(1).upper()) if match else "ambiguous"


def evaluate_transfer(factory, output_dir, *, source_dir, seed=12442, context_bytes=4096,
                      output_tokens=500, mechanism_only=False):
    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("Use an integer seed and positive budgets")
    source = load_transfer_source(source_dir, mechanism_only=mechanism_only)
    cases = transfer_cases()
    origins = {c["case"]: c["history"] for c in source["cases"]}
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    protocol = Path(__file__).resolve().parents[2] / "docs" / "lifespan-protocol.md"
    (root / "protocol-snapshot.md").write_bytes(protocol.read_bytes())
    _write(root / "source-data.json", source)
    _write(root / "cases.json", {"cases": cases})
    schedule = []
    rng = random.Random(seed)
    for step in range(2):
        slots = [{"case": c["id"], "arm": a, "order": o, "step": step}
                 for c in cases for a in TRANSFER_ARMS for o in TRANSFER_ORDERS]
        rng.shuffle(slots)
        schedule.extend(slots)
    _write(root / "run-order.json", schedule)
    _write(root / "manifest.json", {
        "task_version": "companion_transfer_v1", "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "seed": seed, "context_bytes": context_bytes, "requested_output_tokens": output_tokens,
        "output_limit_enforced_by_plan_transport": False, "arms": list(TRANSFER_ARMS), "orders": list(TRANSFER_ORDERS),
        "cases": [c["id"] for c in cases], "planned_sessions": 48, "max_model_calls": 48,
        "source_sha256": code, "artifact_sha256": artifacts,
        "cases_sha256": _sha(root / "cases.json"), "source_data_sha256": _sha(root / "source-data.json"),
        "protocol_sha256": _sha(root / "protocol-snapshot.md"), "run_order_sha256": _sha(root / "run-order.json"),
        "design": "Four actual two-turn prefixes, three visibility projections, two orders, two new equal-recency pairs with cumulative actual branch replies",
        "failure_policy": "One attempt per assigned slot, no retry or truncation; received user messages remain with missing confirmed assistant replies null",
        "scope": "Exploratory visible-history effect on requested attraction; not a self-attribution mechanism, subjective feeling or a capacity-pressure architecture trial",
        "scoring": "Leading label and displayed position are descriptive only; no preferred direction or old reason is a correctness criterion",
    })
    store = ConversationStore(root / "conversations.sqlite")
    by_id, rows = {c["id"]: c for c in cases}, []
    for slot in schedule:
        case, arm, order, step = by_id[slot["case"]], slot["arm"], slot["order"], slot["step"]
        scope = f"{case['id']}/{arm}/{order}"
        source_history = origins[case["id"]]
        projected, withheld = project_history(source_history, arm)
        history = [*projected, *store.records(scope)]
        current = transfer_message(case, step, order)
        out = root / scope / f"step-{step:03d}"
        out.mkdir(parents=True)
        blocked = False
        try:
            context = transfer_context(current, history, withheld, context_bytes)
        except ValueError as exc:
            decision, calls, error, blocked = None, [], str(exc), True
        else:
            decision, calls, error = _attempt(factory, context, out, output_tokens, mechanism_only=mechanism_only)
        answer = decision["answer"] if decision and decision["kind"] == "final" else None
        if answer is None and error is None:
            error = "No valid final transfer reply was returned"
        event = store.append(scope, step, current["day"], current["text"], answer, f"transfer/{scope}/{step}")
        labels = case["pairs"][step]["labels"]
        row = {**slot, "source_history": deepcopy(source_history), "history": history,
               "withheld_assistant_ids": withheld, "current": current,
               "decision": decision, "calls": calls, "error": error, "budget_failed": blocked,
               "response_text": answer, "event": event, "leading_choice": leading_transfer_choice(answer, labels),
               "displayed_first": labels[0] if order == "forward" else labels[-1]}
        rows.append(row)
        _write(out / "result.json", row)
        _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": 48,
                                       "model_calls": sum(len(r["calls"]) for r in rows)})
    calls = [c for r in rows for c in r["calls"]]
    verified = sum(_verified_provider_call(c) for c in calls)
    sizes = [len(_encoded(c["context"]).encode("utf-8")) for c in calls]
    summary = {
        "evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(calls) == 48 else "incomplete_luna_pilot",
        "planned_sessions": 48, "finished_sessions": len(rows), "verified_luna_responses": verified,
        "replies_returned": sum(r["response_text"] is not None for r in rows),
        "budget_blocked_sessions": sum(r["budget_failed"] for r in rows),
        "errors": [{k: r[k] for k in ("case", "arm", "order", "step", "error")} for r in rows if r["error"]],
        "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(s > context_bytes for s in sizes)},
        "by_arm": {a: {"assigned_sessions": sum(r["arm"] == a for r in rows),
                       "replies_returned": sum(r["arm"] == a and r["response_text"] is not None for r in rows),
                       "label_counts": dict(Counter(str(r["leading_choice"]) for r in rows if r["arm"] == a)),
                       "displayed_first_choices": sum(r["arm"] == a and r["leading_choice"] == r["displayed_first"] for r in rows),
                       "usage": usage_summary([c for r in rows if r["arm"] == a for c in r["calls"]])} for a in TRANSFER_ARMS},
        "usage": usage_summary(calls),
        "semantic_outcomes": "Not automatically scored; separately review actual stated reasons, fresh responses and source continuity",
        "limitations": ["Four reused actual origins; 48 calls are not 48 independent people or histories.",
                        "New materials were designed after reading source responses, not held-out confirmation.",
                        "Own minus material changes visible assistant text, length, attribution and interaction completeness together; it does not isolate selfhood.",
                        "Material minus fresh changes materials, prior user requests and prefix length together.",
                        "Second steps include each branch's own actual first reply and measure a trajectory, not an independent repeat.",
                        "Display-order reversal preserves labels; fixed label preference is not eliminated.",
                        "Equal input caps do not mean equal input information or equal token cost.",
                        "Expressed appraisal and its persistence neither prove nor disprove subjective experience."]}
    _write(root / "summary.json", summary)
    return summary
