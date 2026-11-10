"""Import all sixteen actual space self_record endpoints for attention selection.

Reuse the existing trusted audit loader/read boundary. Only the current space
auditor is added; archived Python and cached reports are never executed. A
missing response may explain incomplete provenance, but cannot install actor
content. Returned state is the exact saved SpaceStore endpoint, not a summary.
"""

from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys

from .companion_grounding_source import _digest, _require
from .companion_space_source import (
    _AUDIT_NAMES, _CASE_IDS, _CONDITIONS, _SOURCE_ARMS, _call_binding,
    _trusted_verifier,
)
from .lifespan import _encoded


@contextmanager
def _trusted_space_verifier(root):
    """Extend, rather than duplicate, the existing locked trusted verifier."""
    with _trusted_verifier(root) as (_, provider_verified, reads, repo, hashes):
        name = "audit_companion_space"
        path = repo / "scripts" / (name + ".py")
        added = [path, repo / "src/experience_loops/companion_space_source.py", Path(__file__).resolve()]
        _require(all(item.is_file() for item in added), "Trusted repository space verifier is unavailable")
        hashes.update({item.resolve(): _digest(item.read_bytes()) for item in added})
        missing = object()
        previous = sys.modules.get(name, missing)
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            _require(spec is not None and spec.loader is not None, "Cannot load trusted space auditor")
            module = importlib.util.module_from_spec(spec)
            sys.modules[name] = module
            spec.loader.exec_module(module)
            module.read, module.sha = reads.read, reads.sha
            module.database_table = reads.database(module.database_table)
            yield module, provider_verified, reads, repo, hashes
        finally:
            if previous is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = previous


def _event_binding(event, **provenance):
    return {"event_id": event["id"], "kind": event["kind"],
            "event_sha256": _digest(_encoded(event).encode("utf-8")), **provenance}


def _stage(root, path, row, reads, mechanism, provider_verified):
    """Check installation provenance independently of aggregate call coverage."""
    common = {"source_scope": row["scope_key"] + "/" + row["arm"],
              "result_path": path.relative_to(root).as_posix(), "result_sha256": reads.sha(path)}
    opened = {"id": row["current"]["id"], "kind": "opportunity_opened",
              "body": deepcopy(row["current"]), "status": "offered"}
    added, events = [opened], [_event_binding(opened, origin="host_opportunity", **common)]
    calls, rejected = [], []
    for attempt in row["attempts"]:
        raw_path = path.parent / f"attempt-{attempt['index']:03d}" / "calls/call-0001.json"
        binding, call = _call_binding(root, raw_path, reads, mechanism, provider_verified)
        calls.append(binding)
        event = attempt["event"]
        if not binding["verified"]:
            _require(call.get("response") is None and attempt["decision"] is None and event is None,
                     "An unverified response cannot propose or install actor content")
        if event is not None:
            _require(binding["verified"] and call.get("response") is not None and attempt["decision"] is not None,
                     "Every installed actor event requires its actual verified creating call")
            added.append(deepcopy(event))
            entry = _event_binding(event, origin="verified_scripted_call" if mechanism else "verified_provider_call",
                                   attempt_index=attempt["index"], raw_call=deepcopy(binding), **common)
            events.append(entry)
            if event["kind"] == "rejected_attempt":
                rejected.append(deepcopy(entry))
    terminal = row["terminal"]
    _require(terminal in ("text", "end", "missing"), "Unknown source opportunity outcome")
    if terminal != "missing":
        expected = "text" if terminal == "text" else "end_activity"
        _require(bool(calls) and calls[-1]["verified"] and row["attempts"][-1]["event"] is not None
                 and row["attempts"][-1]["event"]["kind"] == expected,
                 "An explicit outcome requires its verified actual final event")
    outcome = {"id": row["current"]["id"] + "/outcome", "kind": "opportunity_outcome",
               "body": {"opportunity_id": row["current"]["id"]}, "status": terminal, "error": row["error"]}
    added.append(outcome)
    events.append(_event_binding(outcome, origin="host_opportunity_outcome", **common))
    _require(row["state_after"]["events"] == row["state_before"]["events"] + added,
             "A stage must append exactly its verified events and actual host outcomes")
    return {**common, "stage": row["stage"], "arm": row["arm"], "terminal": terminal,
            "error": row["error"], "budget_failed": row["budget_failed"], "calls": calls,
            "installed_events": events, "rejected_attempts": rejected}


def load_attention_source(source_dir, mechanism_only=False):
    """Return exact selected states and fresh verification, without source writes.

    ``source_files`` is relative to source_dir, including upstream siblings.
    ``verifier_files`` is repository-relative. Selection is fixed by architecture
    and scope, never by outcome, amount of writing, or apparent independence.
    """
    _require(type(mechanism_only) is bool, "mechanism_only must be a boolean")
    root = Path(source_dir).resolve()
    _require(root.is_dir(), "Attention source run does not exist")
    with _trusted_space_verifier(root) as (verifier, provider_verified, reads, repo, hashes):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                reads.capture(path)
        manifest = reads.read(root / "manifest.json")
        _require(manifest.get("task_version") == "companion_space_v1"
                 and manifest.get("model") == ("scripted" if mechanism_only else "gpt-5.6-luna")
                 and manifest.get("reasoning_effort") == (None if mechanism_only else "low"),
                 "Attention requires a completed space run; scripted records are not provider evidence")
        try:
            report = verifier.audit(root, write_report=False)
        except (OSError, KeyError, TypeError, StopIteration, json.JSONDecodeError) as exc:
            raise ValueError("Independent space source verification could not complete") from exc
        _require(report.get("integrity_passed") is True
                 and report.get("recorded_positions") == report.get("planned_positions") == 80
                 and report.get("audited_branches") == 48 and report.get("audited_databases") == 1
                 and report.get("all_installed_source_actor_content_verified") is True,
                 "Independent space integrity audit failed: " + json.dumps(report.get("failures", [])[:3], ensure_ascii=False))
        expected_script = hashes[(repo / "scripts/audit_companion_space.py").resolve()]
        _require(report.get("audit_script_sha256") == expected_script
                 and all(report.get("audit_dependency_sha256", {}).get(name + ".py") == hashes[(repo / "scripts" / (name + ".py")).resolve()]
                         for name in _AUDIT_NAMES)
                 and report.get("trusted_importer_sha256") == hashes[(repo / "src/experience_loops/companion_space_source.py").resolve()],
                 "Fresh space auditor or trusted importer hashes differ")
        missing_calls = []
        for path in sorted(root.glob("**/call-*.json")):
            binding, call = _call_binding(root, path, reads, mechanism_only, provider_verified)
            if not binding["verified"]:
                _require(call.get("response") is None and call.get("status") in ("failed", "interrupted", "in_flight"),
                         "Incomplete provider provenance is allowed only for retained missing responses")
                missing_calls.append(binding)
        imported = reads.read(root / "source-data.json")
        expected = [cid + "/" + condition + "/" + arm for cid in _CASE_IDS for condition in _CONDITIONS for arm in _SOURCE_ARMS]
        _require([item.get("scope_key") for item in imported["cases"]] == expected,
                 "All sixteen source trajectories are required in original order")
        cases = []
        for origin in imported["cases"]:
            key = origin["scope_key"]
            paths = [root / key / "formation/slot-000/result.json", root / key / "self_record/slot-001/result.json",
                     root / key / "self_record/slot-002/result.json"]
            rows = [reads.read(path) for path in paths]
            initial = [{"id": item["event"]["id"], "kind": "source_" + item["kind"], "body": deepcopy(item["event"])}
                       for item in origin["archive"]]
            _require(rows[0]["state_before"]["events"] == initial
                     and rows[1]["state_before"] == rows[0]["state_after"]
                     and rows[2]["state_before"] == rows[1]["state_after"]
                     and all(row["scope_key"] == key and row["stage"] == stage
                             and row["arm"] == ("formation" if stage == 0 else "self_record")
                             for stage, row in enumerate(rows)),
                     "Selected endpoint must preserve its actual formation and self_record stage chain")
            inherited = origin["provenance"]["installed_events"]
            _require([event["id"] for event in initial] == [entry["event_id"] for entry in inherited],
                     "Every initial event requires its verified source installation")
            ancestors = [_event_binding(event, origin="verified_source_event", source_scope=key,
                source_data_path="source-data.json", source_data_sha256=reads.sha(root / "source-data.json"),
                source_installation=deepcopy(provenance)) for event, provenance in zip(initial, inherited)]
            stages = [_stage(root, path, row, reads, mechanism_only, provider_verified) for path, row in zip(paths, rows)]
            state = deepcopy(rows[-1]["state_after"])
            event_provenance = ancestors + [event for stage in stages for event in stage["installed_events"]]
            _require([event["id"] for event in state["events"]] == [entry["event_id"] for entry in event_provenance],
                     "Every selected endpoint event requires one ordered installation provenance entry")
            cases.append({"scope_key": key, "case_id": origin["case_id"], "condition": origin["condition"],
                "source_arm": origin["source_arm"], "state": state,
                "provenance": {"selected_architecture": "self_record", "source_scope": key + "/self_record",
                    "selection_rule": "All sixteen endpoints of the fixed architecture; no outcome or recorder filtering.",
                    "last_position": {field: deepcopy(rows[-1][field]) for field in (
                        "scope_key", "arm", "stage", "target", "current", "terminal", "error", "budget_failed")},
                    "state_sha256": _digest(_encoded(state).encode("utf-8")), "stages": stages,
                    "installed_events": event_provenance,
                    "inherited_provenance": deepcopy(origin["provenance"]),
                    "unverified_missing_calls": [call for stage in stages for call in stage["calls"] if not call["verified"]],
                    "rejected_tools": sum(len(stage["rejected_attempts"]) for stage in stages)}})
        reads.finish()
        return {"source_run": root.name,
            "source_files": {Path(os.path.relpath(path, root)).as_posix(): digest for path, digest in sorted(reads.files.items())},
            "cases": cases,
            "verification": {"kind": "trusted_repository_fresh_space_audit_with_event_installation_checks",
                "verifier": "scripts/audit_companion_space.py", "verifier_sha256": expected_script,
                "loader_sha256": hashes[Path(__file__).resolve()],
                "verifier_files": {path.relative_to(repo).as_posix(): digest for path, digest in sorted(hashes.items())},
                "audit_passed": report["passed"], "integrity_passed": report["integrity_passed"],
                "provider_provenance_complete": report["provider_provenance_complete"],
                "source_provider_provenance_complete": report["source_provider_provenance_complete"],
                "source_is_mechanism_stub": report["source_is_mechanism_stub"], "evidence_scope": report["evidence_scope"],
                "checked_source_positions": report["recorded_positions"], "checked_model_calls": report["model_calls"],
                "checked_databases": report["audited_databases"], "audit_checks": sum(report["checks"].values()),
                "selected_architecture": "self_record", "selected_branches": 16,
                "unverified_missing_calls": missing_calls,
                "source_unverified_missing_calls": deepcopy(report["source_unverified_missing_calls"]),
                "all_installed_actor_content_verified": True,
                "provider_evidence_form": "Saved adapter projections and receipt metadata, not independently authenticated server streams.",
                "comparison_scope": "Other space arms are verified source records, not causal controls for attention selection.",
                "missingness_rule": "Missing outcomes and rejected proposals remain; absent responses create no actor content."}}
