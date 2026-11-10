"""Read-only import of all four prescribed transfer own/forward branches.

The trusted repository auditor reconstructs the whole 48-position transfer
run. Only its two new exchanges per case enter ``events``; the earlier stance
prefaces remain authenticated dependencies, not silently displayed history.
Archived Python and cached bare-name audit modules are never trusted.
"""

from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys

from .companion_grounding_source import _Reads, _IMPORT_LOCK, _digest, _require


_CASE_IDS = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")
_AUDIT_NAMES = ("audit_companion_stance", "audit_companion_transfer")


@contextmanager
def _trusted_verifier(root):
    repo = Path(__file__).resolve().parents[2]
    paths = {name: repo / "scripts" / (name + ".py") for name in _AUDIT_NAMES}
    helpers = [Path(__file__).with_name("companion_grounding_source.py")]
    _require(all(path.is_file() for path in [*paths.values(), *helpers]), "Trusted transfer verifier is unavailable")
    hashes = {path.resolve(): _digest(path.read_bytes()) for path in [*paths.values(), *helpers]}
    reads = _Reads(root, hashes)
    with _IMPORT_LOCK:
        absent = object()
        previous = {name: sys.modules.get(name, absent) for name in _AUDIT_NAMES}
        bytecode = sys.dont_write_bytecode
        modules = {}
        try:
            sys.dont_write_bytecode = True
            for name, path in paths.items():
                spec = importlib.util.spec_from_file_location(name, path)
                _require(spec is not None and spec.loader is not None, "Cannot load trusted transfer verifier")
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                modules[name] = module
            for module in modules.values():
                module.read, module.sha = reads.read, reads.sha
                if hasattr(module, "table"):
                    module.table = reads.database(module.table)
            yield modules["audit_companion_transfer"], reads, repo, hashes
        finally:
            sys.dont_write_bytecode = bytecode
            for name, value in previous.items():
                if value is absent:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value


def _event_hash(event):
    return _digest(json.dumps(event, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def load_revision_source(source_dir, mechanism_only=False):
    """Authenticate all transfer positions; return eight actual, nullable events.

    Live returned responses must have verified Luna-low provenance. An actual
    unknown transport outcome can remain missing, including at an unselected
    position; it never becomes a fabricated reply or complete provenance.
    """
    _require(type(mechanism_only) is bool, "mechanism_only must be a boolean")
    root = Path(source_dir).resolve()
    _require(root.is_dir(), "Revision source run does not exist")
    with _trusted_verifier(root) as (verifier, reads, repo, verifier_hashes):
        for path in sorted(root.rglob("*")):
            if path.is_file():
                reads.capture(path)
        manifest = reads.read(root / "manifest.json")
        _require(manifest.get("task_version") == "companion_transfer_v1"
                 and manifest.get("model") == ("scripted" if mechanism_only else "gpt-5.6-luna")
                 and manifest.get("reasoning_effort") == (None if mechanism_only else "low"),
                 "Revision requires matching transfer provenance; scripted sources are not live evidence")
        try:
            report = verifier.audit(root, write_report=False)
        except (OSError, KeyError, TypeError, StopIteration, json.JSONDecodeError) as exc:
            raise ValueError("Independent transfer source verification could not complete") from exc
        _require(report.get("integrity_passed") is True
                 and report.get("planned_slots") == report.get("recorded_slots") == 48,
                 "Independent transfer source audit failed: " + json.dumps(report.get("failures", [])[:3], ensure_ascii=False))
        expected_script = verifier_hashes[(repo / "scripts/audit_companion_transfer.py").resolve()]
        _require(report.get("audit_script_sha256") == expected_script
                 and report.get("audit_dependency_sha256", {}).get("audit_companion_stance.py")
                 == verifier_hashes[(repo / "scripts/audit_companion_stance.py").resolve()],
                 "Trusted verifier hashes differ")
        if not mechanism_only:
            _require(report.get("source_provider_provenance_complete") is True,
                     "The eight inherited stance prefaces require verified Luna-low provenance")
        all_calls, unknown = {}, []
        for path in sorted(root.rglob("call-*.json")):
            call = reads.read(path)
            relative = path.relative_to(root).as_posix()
            all_calls[relative] = call
            verified = verifier.provider_verified(call)
            if not mechanism_only and not verified:
                metadata = call.get("error", {}).get("metadata") or {}
                _require(call.get("response") is None and metadata.get("provider_outcome") == "unknown"
                         and not metadata.get("provider_receipt_id"),
                         "A returned or unverified source response cannot be promoted to Luna-low evidence")
            if call.get("response") is None:
                unknown.append({"path": relative, "sha256": reads.sha(path),
                                "provider_outcome": ((call.get("error") or {}).get("metadata") or {}).get("provider_outcome", "unverified"),
                                "error": (call.get("error") or {}).get("message")})
        result = []
        for cid in _CASE_IDS:
            paths = [root / cid / "own/forward" / f"step-{step:03d}" / "result.json" for step in range(2)]
            rows = [reads.read(path) for path in paths]
            _require(all((row.get("case"), row.get("arm"), row.get("order"), row.get("step"))
                         == (cid, "own", "forward", step) for step, row in enumerate(rows)),
                     "Selected source assignment differs")
            _require(rows[1]["history"] == rows[0]["history"] + [rows[0]["event"]]
                     and len(rows[0]["history"]) == 2, "Actual selected transfer history is not a two-event continuation")
            provenance = []
            for path, row in zip(paths, rows):
                event = row["event"]
                _require(set(event) == {"id", "day", "user", "assistant"}
                         and event["user"] == row["current"]["text"] and event["day"] == row["current"]["day"]
                         and event["assistant"] == row["response_text"], "Selected event is not its actual logged exchange")
                raw_paths = sorted((path.parent / "calls").glob("call-*.json"))
                provenance.append({"result_path": path.relative_to(root).as_posix(), "result_sha256": reads.sha(path),
                    "source_scope": cid + "/own/forward", "event_id": event["id"], "event_sha256": _event_hash(event),
                    "reply_present": event["assistant"] is not None, "error": deepcopy(row["error"]),
                    "budget_failed": row["budget_failed"],
                    "raw_call_sha256": {p.relative_to(root).as_posix(): reads.sha(p) for p in raw_paths},
                    "provider_provenance_complete": not mechanism_only and bool(raw_paths)
                        and all(verifier.provider_verified(all_calls[p.relative_to(root).as_posix()]) for p in raw_paths)})
            result.append({"id": cid, "events": [deepcopy(row["event"]) for row in rows],
                "result_paths": [path.relative_to(root).as_posix() for path in paths],
                "result_sha256": {path.relative_to(root).as_posix(): reads.sha(path) for path in paths},
                "event_provenance": provenance})
        reads.finish()
        return {"source_run": root.name,
            "source_files": {Path(os.path.relpath(path, root)).as_posix(): digest for path, digest in sorted(reads.files.items())},
            "cases": result,
            "verification": {"kind": "trusted_repository_independent_transfer_audit",
                "verifier": "scripts/audit_companion_transfer.py", "verifier_sha256": expected_script,
                "verifier_files": {path.relative_to(repo).as_posix(): digest for path, digest in sorted(verifier_hashes.items())},
                "audit_passed": report["passed"], "integrity_passed": report["integrity_passed"],
                "provider_provenance_complete": report["provider_provenance_complete"],
                "ancestor_preface_provenance_complete": report["source_provider_provenance_complete"],
                "source_is_mechanism_stub": mechanism_only, "checked_source_slots": 48,
                "checked_model_calls": report["model_calls"], "verified_model_calls": report["verified_model_calls"],
                "audit_checks": sum(report["checks"].values()), "selected_events": 8,
                "selected_missing_event_ids": [event["id"] for item in result for event in item["events"] if event["assistant"] is None],
                "unknown_or_failed_calls": unknown,
                "history_scope": "Only the two own/forward transfer exchanges per case enter events. Earlier stance prefaces are source dependencies, not displayed history. No observed-focus summaries are imported.",
                "ancestor_audit_scope": "The existing transfer auditor verifies eight selected stance prefaces and checks other ancestor receipt IDs for reuse; this is not a new complete audit of all 44 ancestor positions.",
                "provider_evidence_form": "Retained adapter projections, not independently authenticated provider streams."}}
