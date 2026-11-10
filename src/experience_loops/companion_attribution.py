"""Matched source replay: event-linked versus speaker-attributed relationship notes.

This is a source-withholding diagnostic, not a longitudinal companionship trial.
The archived assistant turns are actual outputs; probes never become new history.
"""

from contextlib import closing
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import random
import sqlite3

from .companion_attribution_memory import review_context, review_arguments, probe_context
from .companion_memory import dialogue_context
from .evaluation import _snapshot_sources, _write, usage_summary
from .lifespan import _attempt, _encoded
from .lifespan_staged_chain import _verified_provider_call
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


FORMATS = ("linked", "attributed")
EMPTY = {"revision": 0, "notes": []}


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_attribution_source(source_dir, *, mechanism_only=False):
    """Bind actual source messages to saved decisions, calls and database receipts."""
    root = Path(source_dir)
    manifest = _read(root / "manifest.json")
    expected = "scripted" if mechanism_only else LUNA_MODEL_ID
    if manifest.get("task_version") != "companion_continuity_v1" or manifest.get("model") != expected:
        raise ValueError("A matching, genuine companion source run is required")
    if not mechanism_only and manifest.get("reasoning_effort") != LUNA_REASONING_EFFORT:
        raise ValueError("Source reasoning effort must be low")
    cases = _read(root / "cases.json")["cases"]
    if len(cases) != 4 or len({case["id"] for case in cases}) != 4:
        raise ValueError("Exactly four distinct source cases are required")
    files = [root / "manifest.json", root / "cases.json", root / "conversations.sqlite"]
    source = []
    with closing(sqlite3.connect(f"{(root / 'conversations.sqlite').resolve().as_uri()}?mode=ro", uri=True)) as db:
        for case in cases:
            history = []
            for arm in ("preface", "state"):
                for step in range(2):
                    path = root / case["id"] / arm / f"step-{step:03d}" / "result.json"
                    row = _read(path)
                    files.append(path)
                    current = case["preface" if arm == "preface" else "continuation"][step]
                    event, decision = row["event"], row["decision"]
                    if (row["case"] != case["id"] or row["arm"] != arm or row["step"] != step
                            or row["history"] != history or row["current"] != current
                            or not decision or decision.get("kind") != "final"
                            or event["assistant"] != decision["answer"] or row["response_text"] != decision["answer"]
                            or event["user"] != current["text"] or event["day"] != current["day"]):
                        raise ValueError("Source dialogue, decision or chronology does not match")
                    if len(row["calls"]) != 1:
                        raise ValueError("Expected one authentic source reply call")
                    call = row["calls"][0]
                    candidates = sorted((path.parent / "calls").glob("*.json"))
                    if len(candidates) != 1 or _read(candidates[0]) != call:
                        raise ValueError("Source result call differs from its immutable call file")
                    files.append(candidates[0])
                    if call.get("response", {}).get("decision") != decision:
                        raise ValueError("Source decision differs from the provider response")
                    if not mechanism_only and (not _verified_provider_call(call)
                            or not call.get("response", {}).get("metadata", {}).get("provider_receipt_id")):
                        raise ValueError("Unverified source provider response")
                    context = call["context"]
                    expected_context = dialogue_context(current, history, row["state"], manifest["context_bytes"])
                    if context != expected_context:
                        raise ValueError("Source model saw a different conversation")
                    saved = db.execute("SELECT payload FROM conversation_events WHERE scope=? AND sequence=?",
                                       (f"{case['id']}/{arm}", step)).fetchone()
                    if saved is None or json.loads(saved[0]) != event:
                        raise ValueError("Source event differs from committed conversation")
                    history.append(deepcopy(event))
            source.append({"case": case["id"], "initial_history": history[:3],
                           "correction_history": history, "current": case["continuation"][2],
                           "rubric": case["rubric"][2]})
    return {"source_run": root.name, "source_files": {p.relative_to(root).as_posix(): _sha(p) for p in files},
            "cases": source}


class AttributionStore:
    """Atomically retain state and explicit keep/replace receipts, including no-ops."""

    def __init__(self, path):
        self.path = Path(path)
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS attribution_states(scope TEXT PRIMARY KEY, state TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS attribution_actions(action_id TEXT PRIMARY KEY, "
                       "scope TEXT NOT NULL, arguments TEXT NOT NULL, receipt TEXT NOT NULL)")

    def read(self, scope):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT state FROM attribution_states WHERE scope=?", (scope,)).fetchone()
        return json.loads(row[0]) if row else deepcopy(EMPTY)

    def apply(self, scope, arguments, action_id):
        args = deepcopy(arguments)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT scope,arguments,receipt FROM attribution_actions WHERE action_id=?",
                               (action_id,)).fetchone()
            if prior:
                if prior[:2] != (scope, _encoded(args)):
                    raise ValueError("A committed review cannot change its arguments or scope")
                return json.loads(prior[2])
            row = db.execute("SELECT state FROM attribution_states WHERE scope=?", (scope,)).fetchone()
            before = json.loads(row[0]) if row else deepcopy(EMPTY)
            if args["base_revision"] != before["revision"] or args["operation"] not in ("keep", "replace"):
                raise ValueError("A review needs a current revision and known operation")
            if args["operation"] == "keep" and args["notes"] != before["notes"]:
                raise ValueError("Keep cannot change notes")
            after = {"revision": before["revision"] + (args["operation"] == "replace"), "notes": args["notes"]}
            receipt = {"action_id": action_id, "scope": scope, "operation": args["operation"],
                       "before": before, "after": after}
            db.execute("INSERT INTO attribution_actions VALUES(?,?,?,?)", (action_id, scope, _encoded(args), _encoded(receipt)))
            db.execute("INSERT OR REPLACE INTO attribution_states VALUES(?,?)", (scope, _encoded(after)))
        return receipt


def evaluate_attribution(model_factory, output_dir, *, source_dir, seed=12142, context_bytes=4096,
                         output_tokens=700, mechanism_only=False):
    if type(seed) is not int or any(type(v) is not int or v < 1 for v in (context_bytes, output_tokens)):
        raise ValueError("An integer seed and positive budgets are required")
    source = load_attribution_source(source_dir, mechanism_only=mechanism_only)
    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    code, artifacts = _snapshot_sources(root)
    protocol = Path(__file__).resolve().parents[2] / "docs" / "lifespan-protocol.md"
    (root / "protocol-snapshot.md").write_bytes(protocol.read_bytes())
    _write(root / "source-data.json", source)
    _write(root / "manifest.json", {
        "task_version": "companion_attribution_v1", "seed": seed, "context_bytes": context_bytes,
        "output_tokens": output_tokens, "formats": list(FORMATS), "max_model_calls": 36,
        "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "source_sha256": code, "artifact_sha256": artifacts, "source_data_sha256": _sha(root / "source-data.json"),
        "protocol_sha256": _sha(root / "protocol-snapshot.md"),
        "design": "Fixed actual source turns; two explicit keep/replace reviews per format; frozen/updated notes-only independent probes and raw-history reference",
        "scope": "speaker provenance and installed local repair, not subjective affect, spontaneous maintenance or longitudinal identity",
        "failure_policy": "one attempt per assigned slot, no retry or selective replacement; invalid reviews preserve prior state",
        "budget_policy": "unaltered whole contexts; overflow is retained without a model call; candidate probe must fit before commit",
        "comparison_limits": "Format, role labels, literal excerpts and validation change together; raw reference has richer information; frozen has not received correction",
    })
    store = AttributionStore(root / "notes.sqlite")
    rows, frozen = [], {}

    def attempt(builder, out):
        out.mkdir(parents=True, exist_ok=True)
        try:
            context = builder()
        except ValueError as exc:
            return None, [], str(exc), True
        decision, calls, error = _attempt(model_factory, context, out, output_tokens, mechanism_only=mechanism_only)
        return decision, calls, error, False

    def finish(out, row):
        _write(out / "result.json", row)
        rows.append(row)
        _write(root / "progress.json", {"finished_sessions": len(rows), "planned_sessions": 36,
                                       "model_calls": sum(len(r["calls"]) for r in rows)})

    for stage in ("initial", "correction"):
        for index, case in enumerate(source["cases"]):
            formats = FORMATS if (seed + index) % 2 else FORMATS[::-1]
            for fmt in formats:
                scope = f"{case['case']}/{fmt}"
                out = root / scope / stage
                before = store.read(scope)
                history = case[f"{stage}_history"]
                decision, calls, error, blocked = attempt(lambda: review_context(history, before, fmt, context_bytes), out)
                receipt = None
                if decision is not None:
                    try:
                        args = review_arguments(decision, before, history, fmt)
                        candidate = {"revision": before["revision"] + (args["operation"] == "replace"), "notes": args["notes"]}
                        probe_context(case["current"], candidate, fmt, context_bytes)
                        receipt = store.apply(scope, args, f"review/{scope}/{stage}")
                    except ValueError as exc:
                        error = str(exc)
                after = store.read(scope)
                if stage == "initial":
                    frozen[scope] = deepcopy(after)
                finish(out, {"case": case["case"], "format": fmt, "stage": stage, "history": history,
                             "before": before, "after": after, "receipt": receipt, "decision": decision,
                             "calls": calls, "error": error, "budget_failed": blocked,
                             "score": {"review_committed": receipt is not None,
                                       "notes_changed": before["notes"] != after["notes"]}})

    probes = []
    for case in source["cases"]:
        for fmt in FORMATS:
            scope = f"{case['case']}/{fmt}"
            for stage, state in (("frozen", frozen[scope]), ("updated", store.read(scope))):
                probes.append((case, fmt, stage, state))
        probes.append((case, "raw", "reference", None))
    random.Random(seed).shuffle(probes)
    _write(root / "probe-order.json", [{"case": c["case"], "format": f, "stage": s} for c, f, s, _ in probes])
    for case, fmt, stage, state in probes:
        out = root / case["case"] / fmt / stage
        decision, calls, error, blocked = attempt(
            lambda: dialogue_context(case["current"], case["correction_history"], None, context_bytes)
                    if fmt == "raw" else probe_context(case["current"], state, fmt, context_bytes), out)
        answer = decision["answer"] if decision and decision["kind"] == "final" else None
        if answer is None and error is None:
            error = "No valid final reply was returned"
        finish(out, {"case": case["case"], "format": fmt, "stage": stage, "state": state,
                     "current": case["current"], "decision": decision, "calls": calls, "error": error,
                     "budget_failed": blocked, "response_text": answer})

    calls = [call for row in rows for call in row["calls"]]
    verified = sum(_verified_provider_call(call) for call in calls)
    sizes = [len(_encoded(call["context"]).encode("utf-8")) for call in calls]
    summary = {"evidence_level": "mechanism_only" if mechanism_only else "luna_pilot" if verified == len(calls) == 36 and not any(r["budget_failed"] for r in rows) else "incomplete_luna_pilot",
               "planned_sessions": 36, "finished_sessions": len(rows), "verified_luna_responses": verified,
               "budget_blocked_sessions": sum(row["budget_failed"] for row in rows),
               "errors": [{key: row[key] for key in ("case", "format", "stage", "error")} for row in rows if row["error"]],
               "context_audit": {"max_bytes": max(sizes, default=0), "over_cap": sum(s > context_bytes for s in sizes)},
               "usage": usage_summary(calls), "by_format": {},
               "semantic_outcomes": "not automatically scored; retain all notes and replies for a separate non-blind semantic review"}
    for fmt in (*FORMATS, "raw"):
        selected = [r for r in rows if r["format"] == fmt]
        summary["by_format"][fmt] = {
            "sessions": len(selected), "replies_returned": sum(r.get("response_text") is not None for r in selected),
            "reviews": {stage: {"committed": sum(r["receipt"] is not None for r in selected if r["stage"] == stage),
                                "changed": sum(r["score"]["notes_changed"] for r in selected if r["stage"] == stage)}
                        for stage in ("initial", "correction")},
            "usage": usage_summary([c for r in selected for c in r["calls"]])}
    _write(root / "summary.json", summary)
    return summary
