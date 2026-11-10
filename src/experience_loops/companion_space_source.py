"""Prospective import of all sixteen actual self_record reentry endpoints.

The current repository auditor is executed afresh; archived code and cached
audit reports are never executable authority. Incomplete provider provenance is
allowed only for retained missing responses with no installed actor content.
Every installed self-report and nonmissing activity needs its own verified
call, or an independently verified ancestor. Missing host outcomes remain typed
missing records, never reconstructed replies. Other architectures are audited
as part of source integrity, but are not imported or treated as new controls.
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
    "audit_companion_revisit", "audit_companion_refresh", "audit_companion_initiation",
    "audit_companion_reentry",
)
_SUPPORT_NAMES = ("lifespan", "models", "companion_reentry_source", "companion_grounding_source",
                  "companion_activity_memory", "companion_memory")
_CASE_IDS = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")
_CONDITIONS = ("opinion", "evidence")
_SOURCE_ARMS = ("request", "opportunity")


@contextmanager
def _trusted_verifier(root):
    repo = Path(__file__).resolve().parents[2]
    scripts = {name: repo / "scripts" / (name + ".py") for name in _AUDIT_NAMES}
    support = [repo / "src/experience_loops" / (name + ".py") for name in _SUPPORT_NAMES]
    _require(all(path.is_file() for path in [*scripts.values(), *support]), "Trusted repository reentry verifier is unavailable")
    hashes = {path.resolve(): _digest(path.read_bytes()) for path in [*scripts.values(), *support]}
    reads = _Reads(root, hashes)
    with _IMPORT_LOCK:
        missing, modules = object(), {}
        previous = {name: sys.modules.get(name, missing) for name in _AUDIT_NAMES}
        bytecode = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = True
            for name, path in scripts.items():
                spec = importlib.util.spec_from_file_location(name, path)
                _require(spec is not None and spec.loader is not None, "Cannot load trusted reentry auditor")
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
            yield modules["audit_companion_reentry"], modules["audit_companion_stance"].provider_verified, reads, repo, hashes
        finally:
            sys.dont_write_bytecode = bytecode
            for name, value in previous.items():
                if value is missing:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value


def _call_verified(call, mechanism, provider_verified):
    if not mechanism:
        return provider_verified(call)
    response = call.get("response")
    return (response is not None and response.get("model") == "scripted"
            and response.get("metadata", {}).get("behavioral_evidence") is False)


def _call_binding(root, path, reads, mechanism, provider_verified):
    call = reads.read(path)
    verified = _call_verified(call, mechanism, provider_verified)
    metadata = (call.get("response") or call.get("error", {})).get("metadata", {})
    return {"path": path.relative_to(root).as_posix(), "sha256": reads.sha(path),
            "verified": verified, "provider_receipt_id": metadata.get("provider_receipt_id"),
            "status": call.get("status"), "response_present": call.get("response") is not None}, call


def _stage(root, path, row, reads, mechanism, provider_verified):
    """Bind every installed extension to its actual creating call or missingness."""
    installed, calls, rejections = [], [], []
    for attempt in row["attempts"]:
        raw_path = path.parent / f"attempt-{attempt['index']:03d}" / "calls/call-0001.json"
        binding, call = _call_binding(root, raw_path, reads, mechanism, provider_verified)
        calls.append(binding)
        if attempt.get("tool_feedback", {}).get("status") == "rejected":
            rejections.append({"attempt_index": attempt["index"], "action": attempt["action"],
                               "error": attempt["error"], "raw_call": deepcopy(binding)})
        if not binding["verified"]:
            _require(call.get("response") is None and attempt["decision"] is None
                     and attempt.get("receipt") is None and attempt.get("authored_record") is None,
                     "An unverified response cannot install or propose actor content")
        if attempt["action"] == "remember_self" and attempt["receipt"] is not None:
            event = attempt["receipt"]
            _require(binding["verified"] and call.get("response") is not None
                     and attempt["authored_record"] == event
                     and attempt["decision"]["kind"] == "tool" and attempt["decision"]["tool"] == "remember_self",
                     "An installed self-report requires its own verified authorship call")
            installed.append(({"kind": "self_record", "event": deepcopy(event)}, {
                "origin": "verified_scripted_call" if mechanism else "verified_provider_call",
                "source_scope": row["scope"], "result_path": path.relative_to(root).as_posix(),
                "result_sha256": reads.sha(path), "attempt_index": attempt["index"], "raw_call": deepcopy(binding)}))
    event = row["event"]
    terminal = {"source_scope": row["scope"], "result_path": path.relative_to(root).as_posix(),
                "result_sha256": reads.sha(path), "error": row["error"], "budget_failed": row["budget_failed"]}
    if event["kind"] == "missing":
        _require(event["body"] is None, "A missing terminal event cannot contain invented text")
        terminal.update(origin="host_terminal_missing", raw_calls=deepcopy(calls))
    else:
        _require(bool(row["attempts"]) and calls[-1]["verified"], "An actual activity requires a verified terminal call")
        final = row["attempts"][-1]
        if event["kind"] == "text":
            _require(final["decision"]["kind"] == "final" and final["decision"]["answer"] == event["body"],
                     "Local text must be the actual verified terminal answer")
        else:
            _require(event["kind"] == "end" and final["action"] == "end_activity" and final["receipt"] is not None
                     and final["receipt"].get("reason") == event["body"], "Explicit end must be the actual verified end decision")
        terminal.update(origin="verified_scripted_call" if mechanism else "verified_provider_call", raw_call=deepcopy(calls[-1]))
    installed.append(({"kind": "activity", "event": deepcopy(event)}, terminal))
    _require(row["archive_after"] == row["archive_before"] + [item for item, _ in installed],
             "A stage archive must append exactly its verified writes and actual terminal outcome")
    events = [{"event_id": item["event"]["id"], "kind": item["kind"],
               "event_sha256": _digest(_encoded(item["event"]).encode("utf-8")), **provenance}
              for item, provenance in installed]
    return {"phase": row["phase"], "arm": row["arm"], "step": row["step"], "source_scope": row["scope"],
            "result_path": path.relative_to(root).as_posix(), "result_sha256": reads.sha(path),
            "event_id": event["id"], "outcome_kind": event["kind"], "error": row["error"],
            "budget_failed": row["budget_failed"], "calls": calls, "rejections": rejections,
            "installed_events": events}


def load_space_source(source_dir, mechanism_only=False):
    """Import every self_record endpoint without selecting for response success.

    The sixteen ``scope_key`` values omit the fixed selected architecture;
    provenance retains its exact source scope. ``source_files`` paths are
    relative to source_dir and include verified upstream siblings. Verifier
    files are repository-relative and separate from source data.
    """
    _require(type(mechanism_only) is bool, "mechanism_only must be a boolean")
    root = Path(source_dir).resolve()
    _require(root.is_dir(), "Shared-space source run does not exist")
    with _trusted_verifier(root) as (verifier, provider_verified, reads, repo, hashes):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                reads.capture(path)
        manifest = reads.read(root / "manifest.json")
        _require(manifest.get("task_version") == "companion_reentry_v1"
                 and manifest.get("model") == ("scripted" if mechanism_only else "gpt-5.6-luna")
                 and manifest.get("reasoning_effort") == (None if mechanism_only else "low"),
                 "Shared-space requires a completed reentry run; scripted records are not provider evidence")
        try:
            report = verifier.audit(root, write_report=False)
        except (OSError, KeyError, TypeError, StopIteration, json.JSONDecodeError) as exc:
            raise ValueError("Independent reentry source verification could not complete") from exc
        _require(report.get("integrity_passed") is True
                 and report.get("recorded_positions") == report.get("planned_positions") == 112
                 and report.get("audited_branches") == 64 and report.get("audited_databases") == 1,
                 "Independent reentry integrity audit failed: " + json.dumps(report.get("failures", [])[:3], ensure_ascii=False))
        if not mechanism_only:
            _require(report.get("source_provider_provenance_complete") is True,
                     "Inherited reentry ancestors require complete provider provenance")
        expected_script = hashes[(repo / "scripts/audit_companion_reentry.py").resolve()]
        _require(report.get("audit_script_sha256") == expected_script
                 and all(report.get("audit_dependency_sha256", {}).get(name + ".py") == hashes[(repo / "scripts" / (name + ".py")).resolve()]
                         for name in _AUDIT_NAMES[:-1])
                 and report.get("trusted_importer_sha256") == hashes[(repo / "src/experience_loops/companion_reentry_source.py").resolve()],
                 "Fresh reentry auditor or trusted importer hashes differ")
        missing_calls = []
        for path in sorted(root.glob("**/call-*.json")):
            binding, call = _call_binding(root, path, reads, mechanism_only, provider_verified)
            if not binding["verified"]:
                _require(call.get("response") is None and call.get("status") in ("failed", "interrupted", "in_flight"),
                         "Incomplete provider provenance is allowed only for retained missing responses")
                missing_calls.append(binding)
        data = reads.read(root / "source-data.json")
        expected_keys = [cid + "/" + condition + "/" + arm for cid in _CASE_IDS for condition in _CONDITIONS for arm in _SOURCE_ARMS]
        _require([item.get("scope") for item in data["cases"]] == expected_keys,
                 "All sixteen source trajectories are required in their original order")
        origins = {item["scope"]: item for item in data["cases"]}
        result = []
        for key in expected_keys:
            origin = origins[key]
            paths = [root / key / "formation/slot-000/result.json", root / key / "self_record/slot-000/result.json",
                     root / key / "self_record/slot-001/result.json"]
            rows = [reads.read(path) for path in paths]
            initial = [{"kind": "dialogue", "event": deepcopy(event)} for event in origin["history"]]
            initial += [{"kind": "activity", "event": deepcopy(event)} for event in origin["activities"]]
            _require(len(initial) == 20 and rows[0]["archive_before"] == initial
                     and rows[1]["archive_before"] == rows[0]["archive_after"]
                     and rows[2]["archive_before"] == rows[1]["archive_after"]
                     and all(row["notes"] == origin["state"] for row in rows),
                     "Selected self_record branch must preserve its actual ancestor and stage chain")
            stages = [_stage(root, path, row, reads, mechanism_only, provider_verified) for path, row in zip(paths, rows)]
            ancestors = [{"event_id": item["event"]["id"], "kind": item["kind"],
                          "event_sha256": _digest(_encoded(item["event"]).encode("utf-8")),
                          "origin": "verified_scripted_ancestor" if mechanism_only else "verified_provider_ancestor",
                          "source_scope": key, "source_run": data["source_run"],
                          "source_data_path": "source-data.json", "source_data_sha256": reads.sha(root / "source-data.json")}
                         for item in initial]
            archive = deepcopy(rows[-1]["archive_after"])
            event_provenance = ancestors + [event for stage in stages for event in stage["installed_events"]]
            _require([event["event_id"] for event in event_provenance] == [item["event"]["id"] for item in archive],
                     "Every selected archive event requires one ordered installation provenance entry")
            result.append({"scope_key": key, "case_id": origin["case"], "condition": origin["source_condition"],
                "source_arm": origin["source_arm"], "archive": archive, "notes": deepcopy(rows[-1]["notes"]),
                "provenance": {"selected_architecture": "self_record", "source_scope": key + "/self_record",
                    "selection_rule": "All sixteen endpoints of the prospectively selected architecture; no outcome or recorder filtering.",
                    "last_position": {field: rows[-1][field] for field in ("phase", "arm", "step", "current", "outcome_kind", "error", "budget_failed")},
                    "stages": stages, "installed_events": event_provenance,
                    "missing_activity_ids": [item["event"]["id"] for item in archive if item["kind"] == "activity" and item["event"]["kind"] == "missing"],
                    "unverified_missing_calls": [call for stage in stages for call in stage["calls"] if not call["verified"]],
                    "rejected_tools": sum(len(stage["rejections"]) for stage in stages)}})
        reads.finish()
        return {"source_run": root.name,
                "source_files": {Path(os.path.relpath(path, root)).as_posix(): digest for path, digest in sorted(reads.files.items())},
                "cases": result,
                "verification": {"kind": "trusted_repository_fresh_reentry_audit_with_event_installation_checks",
                    "verifier": "scripts/audit_companion_reentry.py", "verifier_sha256": expected_script,
                    "verifier_files": {path.relative_to(repo).as_posix(): digest for path, digest in sorted(hashes.items())},
                    "audit_passed": report["passed"], "integrity_passed": report["integrity_passed"],
                    "provider_provenance_complete": report["provider_provenance_complete"],
                    "source_provider_provenance_complete": report["source_provider_provenance_complete"],
                    "source_is_mechanism_stub": report["source_is_mechanism_stub"], "evidence_scope": report["evidence_scope"],
                    "checked_source_positions": report["recorded_positions"], "checked_model_calls": report["model_calls"],
                    "checked_databases": report["audited_databases"], "audit_checks": sum(report["checks"].values()),
                    "selected_architecture": "self_record", "selected_branches": 16,
                    "unverified_missing_calls": missing_calls, "all_installed_actor_content_verified": True,
                    "provider_evidence_form": "Saved adapter projections and receipt metadata, not independently authenticated server streams.",
                    "comparison_scope": "Other reentry architectures are verified source records, not causal controls for the shared-space study.",
                    "missingness_rule": "Missing outcomes and rejected tools remain; unavailable responses create no actor text or self-report."}}
