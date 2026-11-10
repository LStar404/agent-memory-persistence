"""Import eight actual revisit branches without merging namespace-local IDs.

All twenty source slots and all nine databases are independently audited using
trusted repository code. Archived code is never executed. A common opening is
shared history; each feedback/followup pair retains its own text and notes.
Maintenance coverage describes an opportunity, not semantic summary coverage.
"""

from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys

from .companion_grounding_source import _Reads, _IMPORT_LOCK, _digest, _require
from .lifespan import _encoded


_AUDIT_NAMES = (
    "audit_companion_stance", "audit_companion_phase", "audit_companion_attribution",
    "audit_companion_transfer", "audit_companion_consolidation", "audit_companion_initiative",
    "audit_companion_reopening", "audit_companion_grounding", "audit_companion_carry",
    "audit_companion_revisit",
)
_CASE_IDS = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")
_CONDITIONS = ("opinion", "evidence")


@contextmanager
def _trusted_verifier(root):
    """Keep trusted private aliases present for nested audit read tracing."""
    repo = Path(__file__).resolve().parents[2]
    paths = {name: repo / "scripts" / (name + ".py") for name in _AUDIT_NAMES}
    extra = [repo / "src/experience_loops" / (name + ".py") for name in ("lifespan", "models")]
    _require(all(path.is_file() for path in [*paths.values(), *extra]), "Trusted repository revisit verifier is unavailable")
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
                _require(spec is not None and spec.loader is not None, "Cannot load trusted revisit auditor")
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
            yield modules["audit_companion_revisit"], reads, repo, hashes
        finally:
            sys.dont_write_bytecode = bytecode
            for name, value in previous.items():
                if value is missing:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value


def _tail_record(root, path, row, reads):
    raw = {p.relative_to(root).as_posix(): reads.sha(p)
           for p in sorted(path.parent.glob("attempt-*/calls/call-*.json"))}
    return {
        "source_run": root.name, "namespace": row["namespace"], "phase": row["phase"],
        "case": row["case"], "source_condition": row["condition"],
        "result_path": path.relative_to(root).as_posix(), "result_sha256": reads.sha(path),
        "event_id": row["event"]["id"], "event_sha256": _digest(_encoded(row["event"]).encode("utf-8")),
        "reply_present": row["event"]["assistant"] is not None,
        "error": row["error"], "budget_failed": row["budget_failed"],
        "raw_call_paths": list(raw), "raw_call_sha256": raw,
    }


def _maintenance(root, path, row, reads):
    result = []
    for attempt in row["attempts"]:
        receipt = attempt.get("receipt")
        if attempt.get("action") != "review_notes" or receipt is None:
            continue
        index = attempt["index"]
        raw_path = path.parent / f"attempt-{index:03d}" / "calls/call-0001.json"
        relative = raw_path.relative_to(root).as_posix()
        call = reads.read(raw_path)
        metadata = (call.get("response") or call.get("error", {})).get("metadata", {})
        result.append({
            "source_run": root.name, "namespace": row["namespace"], "phase": row["phase"],
            "source_condition": row["condition"], "source_scope": row["case"],
            "result_path": path.relative_to(root).as_posix(), "result_sha256": reads.sha(path),
            "attempt_index": index, "action_id": receipt["action_id"], "operation": receipt["operation"],
            "before_revision": receipt["before"]["revision"], "after_revision": receipt["after"]["revision"],
            "notes_changed": receipt["before"]["notes"] != receipt["after"]["notes"],
            "receipt": deepcopy(receipt), "raw_call_paths": [relative],
            "raw_call_sha256": {relative: reads.sha(raw_path)},
            "provider_receipt_id": metadata.get("provider_receipt_id"),
            "visible_history_ids": deepcopy(attempt["exposure"]["visible_history_ids"]),
            "recalled_ids": deepcopy(attempt["exposure"]["recalled_ids"]),
            "witnesses": deepcopy(attempt["witnesses"]),
            "received_through_event_id": row["current"]["id"], "received_through_role": "user",
        })
    return result


def load_refresh_source(source_dir, mechanism_only=False):
    """Return case-major opinion/evidence branches with seventeen actual events.

    Successful note writes survive missing final replies. Failed proposals and
    recalls do not masquerade as note maintenance. Identical IDs across branch
    namespaces are permitted and remain bound to their actual source paths.
    """
    _require(type(mechanism_only) is bool, "mechanism_only must be a boolean")
    root = Path(source_dir).resolve()
    _require(root.is_dir(), "Refresh source run does not exist")
    with _trusted_verifier(root) as (verifier, reads, repo, verifier_hashes):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                reads.capture(path)
        manifest = reads.read(root / "manifest.json")
        _require(manifest.get("task_version") == "companion_revisit_v1"
                 and manifest.get("model") == ("scripted" if mechanism_only else "gpt-5.6-luna")
                 and manifest.get("reasoning_effort") == (None if mechanism_only else "low"),
                 "Refresh requires a completed revisit source; scripted data are not live provider evidence")
        try:
            report = verifier.audit(root, write_report=False)
        except (OSError, KeyError, TypeError, StopIteration, json.JSONDecodeError) as exc:
            raise ValueError("Independent revisit source verification could not complete") from exc
        _require(report.get("passed") is True and report.get("integrity_passed") is True
                 and report.get("recorded_turns") == report.get("planned_turns") == 20,
                 "Independent revisit source audit failed: " + json.dumps(report.get("failures", [])[:3], ensure_ascii=False))
        if not mechanism_only:
            _require(report.get("provider_provenance_complete") is True
                     and report.get("source_provider_provenance_complete") is True,
                     "Refresh source provider provenance is incomplete")
        expected_script = verifier_hashes[(repo / "scripts/audit_companion_revisit.py").resolve()]
        _require(report.get("audit_script_sha256") == expected_script
                 and all(report.get("audit_dependency_sha256", {}).get(name + ".py")
                         == verifier_hashes[(repo / "scripts" / (name + ".py")).resolve()]
                         for name in _AUDIT_NAMES[:-1]), "Independent revisit verifier dependency hashes differ")
        source = reads.read(root / "source-data.json")
        _require([origin.get("case") for origin in source["cases"]] == list(_CASE_IDS), "Four ordered actual origins are required")
        result = []
        for origin in source["cases"]:
            cid = origin["case"]
            common_path = root / cid / "common/opening/result.json"
            common = reads.read(common_path)
            for condition in _CONDITIONS:
                paths = [common_path, root / cid / condition / "step-000/result.json",
                         root / cid / condition / "step-001/result.json"]
                rows = [common, reads.read(paths[1]), reads.read(paths[2])]
                history = deepcopy(origin["history"] + [row["event"] for row in rows])
                _require(len(origin["history"]) == 14 and len(history) == 17
                         and len({event["id"] for event in history}) == 17,
                         "A selected refresh branch must contain fourteen original and three actual new events")
                _require(rows[0]["history"] == origin["history"]
                         and rows[1]["history"] == history[:15] and rows[2]["history"] == history[:16]
                         and rows[0]["before"] == origin["state"]
                         and rows[1]["before"] == rows[0]["after"] and rows[2]["before"] == rows[1]["after"],
                         "Selected branch history or committed note chain differs from actual source logs")
                maintenance = [entry for path, row in zip(paths, rows) for entry in _maintenance(root, path, row, reads)]
                through = maintenance[-1]["received_through_event_id"] if maintenance else origin["note_state_through_event_id"]
                role = "user" if maintenance else origin["note_state_through_role"]
                covered = next((i for i, event in enumerate(history) if event["id"] == through), None)
                _require(covered is not None and role in ("user", "assistant"), "Actual maintenance opportunity is absent from selected history")
                lag = history[covered + 1:]
                unseen = ([history[covered]] if role == "user" else []) + lag
                result.append({
                    "case": cid, "source_condition": condition, "scope": cid + "/" + condition,
                    "history": history, "state": deepcopy(rows[-1]["after"]),
                    "common_card_event_id": origin["common_card_event_id"], "closure_event_id": origin["closure_event_id"],
                    "common_card_reply_present": origin["common_card_reply_present"],
                    "closure_reply_present": origin["closure_reply_present"],
                    "opening_event_id": rows[0]["event"]["id"], "feedback_event_id": rows[1]["event"]["id"],
                    "followup_event_id": rows[2]["event"]["id"],
                    "source_tail": [_tail_record(root, path, row, reads) for path, row in zip(paths, rows)],
                    "archive_through_event_id": rows[-1]["event"]["id"],
                    "note_state_through_event_id": through, "note_state_through_role": role,
                    "state_lag_events": [event["id"] for event in lag],
                    "unreviewed_assistant_event_ids": [event["id"] for event in unseen if event["assistant"] is not None],
                    "missing_reply_event_ids": [event["id"] for event in history if event["assistant"] is None],
                    "maintenance_provenance": maintenance,
                    "inherited_maintenance_provenance": {
                        "source_run": source["source_run"], "source_condition": origin["source_condition"],
                        "note_state_through_event_id": origin["note_state_through_event_id"],
                        "note_state_through_role": origin["note_state_through_role"],
                        "maintenance_provenance": deepcopy(origin["maintenance_provenance"]),
                    },
                })
        reads.finish()
        return {"source_run": root.name,
                "source_files": {Path(os.path.relpath(path, root)).as_posix(): digest for path, digest in sorted(reads.files.items())},
                "cases": result,
                "verification": {
                    "kind": "trusted_repository_independent_revisit_audit",
                    "verifier": "scripts/audit_companion_revisit.py", "verifier_sha256": expected_script,
                    "verifier_files": {path.relative_to(repo).as_posix(): digest for path, digest in sorted(verifier_hashes.items())},
                    "audit_passed": report["passed"], "integrity_passed": report["integrity_passed"],
                    "provider_provenance_complete": report["provider_provenance_complete"],
                    "source_provider_provenance_complete": report["source_provider_provenance_complete"],
                    "source_is_mechanism_stub": report["source_is_mechanism_stub"], "evidence_scope": report["evidence_scope"],
                    "checked_source_slots": report["recorded_turns"], "checked_model_calls": report["model_calls"],
                    "audit_checks": sum(report["checks"].values()),
                    "event_identity_meaning": "Event IDs are local to the selected source namespace; source_tail binds each new event to a result path and body hash. No cross-branch ID merge is performed.",
                    "coverage_meaning": "Latest actual note-maintenance opportunity, not a claim that all earlier events were summarized. A review sees current user text before the subsequent assistant reply exists.",
                    "provider_evidence_form": "Saved adapter projections and receipt metadata, not independently authenticated server streams.",
                }}
