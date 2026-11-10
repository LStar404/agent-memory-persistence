"""Trusted import of sixteen actual dialogue-plus-activity initiation paths.

The entire source run is verified, not just selected outcomes. Local activity
IDs are namespace-local and can name different bodies in another branch; every
selected record remains bound to its source namespace, path and body hash.
Request-free activity reviews are recorded as maintenance opportunities, never
as invented user messages or claims that the unfinished activity was summarized.
"""

from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys

from .companion_activity_memory import activity_records
from .companion_grounding_source import _Reads, _IMPORT_LOCK, _digest, _require
from .lifespan import _encoded


_AUDIT_NAMES = (
    "audit_companion_stance", "audit_companion_phase", "audit_companion_attribution",
    "audit_companion_transfer", "audit_companion_consolidation", "audit_companion_initiative",
    "audit_companion_reopening", "audit_companion_grounding", "audit_companion_carry",
    "audit_companion_revisit", "audit_companion_refresh", "audit_companion_initiation",
)
_CASE_IDS = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")
_CONDITIONS = ("opinion", "evidence")
_ARMS = ("request", "opportunity")


@contextmanager
def _trusted_verifier(root):
    repo = Path(__file__).resolve().parents[2]
    paths = {name: repo / "scripts" / (name + ".py") for name in _AUDIT_NAMES}
    extra = [repo / "src/experience_loops" / (name + ".py") for name in ("lifespan", "models")]
    _require(all(path.is_file() for path in [*paths.values(), *extra]), "Trusted repository initiation verifier is unavailable")
    hashes = {path.resolve(): _digest(path.read_bytes()) for path in [*paths.values(), *extra]}
    reads = _Reads(root, hashes)
    with _IMPORT_LOCK:
        missing = object()
        previous = {name: sys.modules.get(name, missing) for name in _AUDIT_NAMES}
        bytecode = sys.dont_write_bytecode
        modules = {}
        try:
            sys.dont_write_bytecode = True
            for name, path in paths.items():
                spec = importlib.util.spec_from_file_location(name, path)
                _require(spec is not None and spec.loader is not None, "Cannot load trusted initiation auditor")
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                modules[name] = module
            for module in modules.values():
                if hasattr(module, "read"):
                    module.read = reads.read
                if hasattr(module, "sha"):
                    module.sha = reads.sha
                for name in ("table", "database_table"):
                    if hasattr(module, name):
                        setattr(module, name, reads.database(getattr(module, name)))
            yield modules["audit_companion_initiation"], reads, repo, hashes
        finally:
            sys.dont_write_bytecode = bytecode
            for name, value in previous.items():
                if value is missing:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value


def _binding(root, path, row, reads):
    raw = {p.relative_to(root).as_posix(): reads.sha(p)
           for p in sorted(path.parent.glob("attempt-*/calls/call-*.json"))}
    activity = row["phase"] == "activity"
    namespace = row["arm"] + "-" + row["source_condition"]
    return {
        "source_run": root.name, "namespace": namespace, "case": row["case"],
        "source_condition": row["source_condition"], "source_arm": row["arm"],
        "phase": row["phase"], "step": row["step"],
        "record_kind": "activity" if activity else "dialogue",
        "result_path": path.relative_to(root).as_posix(), "result_sha256": reads.sha(path),
        "event_id": row["event"]["id"], "event_sha256": _digest(_encoded(row["event"]).encode("utf-8")),
        "outcome_kind": row["event"]["kind"] if activity else None,
        "reply_present": None if activity else row["event"]["assistant"] is not None,
        "error": row["error"], "budget_failed": row["budget_failed"],
        "raw_call_paths": list(raw), "raw_call_sha256": raw,
    }


def _reviews(root, path, row, reads):
    result = []
    for attempt in row["attempts"]:
        if attempt.get("action") != "review_notes":
            continue
        index = attempt["index"]
        raw_path = path.parent / f"attempt-{index:03d}" / "calls/call-0001.json"
        relative = raw_path.relative_to(root).as_posix()
        call = reads.read(raw_path)
        metadata = (call.get("response") or call.get("error", {})).get("metadata", {})
        context, receipt = call["context"], attempt.get("receipt")
        result.append({
            "source_run": root.name, "namespace": row["arm"] + "-" + row["source_condition"],
            "case": row["case"], "source_condition": row["source_condition"], "source_arm": row["arm"],
            "phase": row["phase"], "step": row["step"], "source_scope": row["case"],
            "result_path": path.relative_to(root).as_posix(), "result_sha256": reads.sha(path),
            "attempt_index": index, "action_id": row["action_id"] + f"/action/{index}",
            "decision": deepcopy(attempt["decision"]), "arguments": deepcopy(attempt.get("arguments")),
            "receipt": deepcopy(receipt), "accepted": receipt is not None,
            "before": deepcopy(attempt["before"]), "after": deepcopy(attempt["after"]),
            "error": attempt["error"], "tool_feedback": deepcopy(attempt.get("tool_feedback")),
            "valid_review_proposal": attempt["valid_review_proposal"], "candidate_fits": attempt["candidate_fits"],
            "witnesses": deepcopy(attempt["witnesses"]), "resolutions": deepcopy(attempt.get("resolutions", [])),
            "current": deepcopy(row["current"]),
            "visible_history_ids": [event["id"] for event in context["history"]],
            "visible_activity_ids": [event["id"] for event in context.get("activities", [])],
            "recalled_ids": [event["id"] for event in context["recalled"]],
            "raw_call_paths": [relative], "raw_call_sha256": {relative: reads.sha(raw_path)},
            "provider_receipt_id": metadata.get("provider_receipt_id"),
        })
    return result


def load_reentry_source(source_dir, mechanism_only=False):
    """Read the complete audited source and retain every typed local outcome.

    Sixteen cases are ordered by original case, opinion/evidence, then
    request/opportunity. Failed replies and rejected note proposals remain
    represented. Provider provenance, when required, is checked independently
    of whether a given activity produced text, ended, or was missing.
    """
    _require(type(mechanism_only) is bool, "mechanism_only must be a boolean")
    root = Path(source_dir).resolve()
    _require(root.is_dir(), "Reentry source run does not exist")
    with _trusted_verifier(root) as (verifier, reads, repo, verifier_hashes):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                reads.capture(path)
        manifest = reads.read(root / "manifest.json")
        _require(manifest.get("task_version") == "companion_initiation_v1"
                 and manifest.get("model") == ("scripted" if mechanism_only else "gpt-5.6-luna")
                 and manifest.get("reasoning_effort") == (None if mechanism_only else "low"),
                 "Reentry requires a completed initiation source; scripted data are not live provider evidence")
        try:
            report = verifier.audit(root, write_report=False)
        except (OSError, KeyError, TypeError, StopIteration, json.JSONDecodeError) as exc:
            raise ValueError("Independent initiation source verification could not complete") from exc
        _require(report.get("passed") is True and report.get("integrity_passed") is True
                 and report.get("recorded_positions") == report.get("planned_positions") == 40
                 and report.get("audited_databases") == 14,
                 "Independent initiation source audit failed: " + json.dumps(report.get("failures", [])[:3], ensure_ascii=False))
        if not mechanism_only:
            _require(report.get("provider_provenance_complete") is True
                     and report.get("source_provider_provenance_complete") is True,
                     "Reentry source provider provenance is incomplete")
        expected_script = verifier_hashes[(repo / "scripts/audit_companion_initiation.py").resolve()]
        _require(report.get("audit_script_sha256") == expected_script
                 and all(report.get("audit_dependency_sha256", {}).get(name + ".py")
                         == verifier_hashes[(repo / "scripts" / (name + ".py")).resolve()]
                         for name in _AUDIT_NAMES[:-1]), "Independent initiation verifier dependency hashes differ")
        source = reads.read(root / "source-data.json")
        ordered = [(cid, condition) for cid in _CASE_IDS for condition in _CONDITIONS]
        _require([(origin.get("case"), origin.get("source_condition")) for origin in source["cases"]] == ordered,
                 "Eight ordered actual source branches are required")
        result = []
        for origin in source["cases"]:
            cid, condition = origin["case"], origin["source_condition"]
            closure_path = root / cid / condition / "common/closure/result.json"
            closure = reads.read(closure_path)
            history = deepcopy(origin["history"] + [closure["event"]])
            _require(len(origin["history"]) == 17 and len(history) == len({e["id"] for e in history}) == 18
                     and closure["history"] == origin["history"] and closure["before"] == origin["state"],
                     "Selected closure must extend the actual seventeen-event source")
            for arm in _ARMS:
                paths = [closure_path, root / cid / condition / arm / "slot-000/result.json",
                         root / cid / condition / arm / "slot-001/result.json"]
                rows = [closure, reads.read(paths[1]), reads.read(paths[2])]
                activities = activity_records([row["event"] for row in rows[1:]])
                _require(not ({e["id"] for e in history} & {a["id"] for a in activities})
                         and all(row["history"] == history for row in rows[1:])
                         and rows[1]["activities_before"] == [] and rows[2]["activities_before"] == activities[:1]
                         and rows[1]["before"] == closure["after"] and rows[2]["before"] == rows[1]["after"],
                         "Selected local activity history or committed note chain differs from source logs")
                reviews = [entry for path, row in zip(paths, rows) for entry in _reviews(root, path, row, reads)]
                accepted = [deepcopy(entry) for entry in reviews if entry["accepted"]]
                result.append({
                    "case": cid, "source_condition": condition, "source_arm": arm,
                    "source_scope": origin["scope"], "scope": cid + "/" + condition + "/" + arm,
                    "history": deepcopy(history), "activities": activities, "state": deepcopy(rows[-1]["after"]),
                    "common_card_event_id": origin["common_card_event_id"],
                    "source_card_closure_event_id": origin["closure_event_id"],
                    "closure_event_id": closure["event"]["id"],
                    "closure_reply_present": closure["event"]["assistant"] is not None,
                    "source_tail": [_binding(root, path, row, reads) for path, row in zip(paths, rows)],
                    "dialogue_through_event_id": history[-1]["id"], "activity_through_event_id": activities[-1]["id"],
                    "missing_dialogue_reply_ids": [event["id"] for event in history if event["assistant"] is None],
                    "missing_activity_ids": [event["id"] for event in activities if event["kind"] == "missing"],
                    "review_attempts": reviews, "maintenance_provenance": accepted,
                    "latest_maintenance_opportunity": deepcopy(accepted[-1]) if accepted else None,
                    "inherited_note_state_provenance": {
                        "source_run": source["source_run"], "source_scope": origin["scope"],
                        "note_state_through_event_id": origin["note_state_through_event_id"],
                        "note_state_through_role": origin["note_state_through_role"],
                        "state_lag_events": deepcopy(origin["state_lag_events"]),
                        "unreviewed_assistant_event_ids": deepcopy(origin["unreviewed_assistant_event_ids"]),
                        "maintenance_provenance": deepcopy(origin["maintenance_provenance"]),
                        "inherited_maintenance_provenance": deepcopy(origin["inherited_maintenance_provenance"]),
                    },
                })
        reads.finish()
        return {"source_run": root.name,
                "source_files": {Path(os.path.relpath(path, root)).as_posix(): digest for path, digest in sorted(reads.files.items())},
                "cases": result,
                "verification": {
                    "kind": "trusted_repository_independent_initiation_audit",
                    "verifier": "scripts/audit_companion_initiation.py", "verifier_sha256": expected_script,
                    "verifier_files": {path.relative_to(repo).as_posix(): digest for path, digest in sorted(verifier_hashes.items())},
                    "audit_passed": report["passed"], "integrity_passed": report["integrity_passed"],
                    "provider_provenance_complete": report["provider_provenance_complete"],
                    "source_provider_provenance_complete": report["source_provider_provenance_complete"],
                    "source_is_mechanism_stub": report["source_is_mechanism_stub"], "evidence_scope": report["evidence_scope"],
                    "checked_source_positions": report["recorded_positions"], "checked_model_calls": report["model_calls"],
                    "checked_databases": report["audited_databases"], "audit_checks": sum(report["checks"].values()),
                    "event_identity_meaning": "Dialogue and activity IDs stay local to this source scope. Every new event is bound to a namespace, result path and exact body hash; no cross-branch ID merge occurs.",
                    "coverage_meaning": "Inherited note coverage and actual later accepted maintenance opportunities are separate. An opportunity with user_request=None is not a user message, and its later outcome did not exist at the time of its review.",
                    "provider_evidence_form": "Saved adapter projections and receipt metadata, not independently authenticated server streams.",
                }}
