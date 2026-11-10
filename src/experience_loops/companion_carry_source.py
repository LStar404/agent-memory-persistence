"""Import actual first-turn archive experience and only accepted recall results.

The entire grounding run is independently verified, including second-turn
outputs that are excluded from the selected history, notes and recall cache.
Cached records retain their original event text; this is a host cache of actual
tool results, not model-authored memory. Null replies are never synthesized.
"""

from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import sys

from .companion_grounding_source import _Reads, _IMPORT_LOCK, _digest, _require


_AUDIT_NAMES = (
    "audit_companion_stance", "audit_companion_phase", "audit_companion_attribution",
    "audit_companion_transfer", "audit_companion_consolidation", "audit_companion_initiative",
    "audit_companion_reopening", "audit_companion_grounding",
)
_CASE_IDS = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")


@contextmanager
def _trusted_verifier(root):
    """Keep private trusted module aliases available for nested audit tracing."""
    repo = Path(__file__).resolve().parents[2]
    paths = {name: repo / "scripts" / (name + ".py") for name in _AUDIT_NAMES}
    extra = [repo / "src/experience_loops" / (name + ".py") for name in ("lifespan", "models")]
    _require(all(p.is_file() for p in [*paths.values(), *extra]), "Trusted repository grounding verifier is unavailable")
    hashes = {p.resolve(): _digest(p.read_bytes()) for p in [*paths.values(), *extra]}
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
                _require(spec is not None and spec.loader is not None, "Cannot load trusted grounding auditor")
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
            yield modules["audit_companion_grounding"], reads, repo, hashes
        finally:
            sys.dont_write_bytecode = bytecode
            for name, value in previous.items():
                if value is missing:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value


def _provenance(root, path, row, attempt, reads):
    index = attempt["index"]
    raw = path.parent / f"attempt-{index:03d}" / "calls/call-0001.json"
    relative = raw.relative_to(root).as_posix()
    call = reads.read(raw)
    metadata = (call.get("response") or call.get("error", {})).get("metadata", {})
    return {
        "source_run": root.name, "source_condition": "archive", "source_step": 0,
        "result_path": path.relative_to(root).as_posix(), "result_sha256": reads.sha(path),
        "attempt_index": index, "action_id": row["action_id"] + f"/action/{index}",
        "receipt": deepcopy(attempt["receipt"]), "raw_call_paths": [relative],
        "raw_call_sha256": {relative: reads.sha(raw)},
        "provider_receipt_id": metadata.get("provider_receipt_id"),
        "visible_history_ids": deepcopy(attempt["exposure"]["visible_history_ids"]),
        "recalled_ids": deepcopy(attempt["exposure"]["recalled_ids"]),
    }


def load_carry_source(source_dir, mechanism_only=False):
    """Return fifteen actual events and accepted first-turn recall per origin.

    A failed final answer does not erase an earlier successful recall or write.
    A candidate match rejected by the byte guard is not a returned result. Live
    sources require complete provider provenance, but need not have all replies.
    Every source slot must exist; mechanism fixtures remain explicitly marked.
    """
    _require(type(mechanism_only) is bool, "mechanism_only must be a boolean")
    root = Path(source_dir).resolve()
    _require(root.is_dir(), "Carry source run does not exist")
    with _trusted_verifier(root) as (verifier, reads, repo, verifier_hashes):
        # Include all current source artifacts, even ancillary reports; the
        # auditor additionally traces every transitive source dependency.
        for path in sorted(root.rglob("*")):
            if path.is_file():
                reads.capture(path)
        manifest = reads.read(root / "manifest.json")
        _require(manifest.get("task_version") == "companion_grounding_v1"
                 and manifest.get("model") == ("scripted" if mechanism_only else "gpt-5.6-luna")
                 and manifest.get("reasoning_effort") == (None if mechanism_only else "low"),
                 "Carry requires a completed grounding source; scripted data are not live provider evidence")
        try:
            report = verifier.audit(root, write_report=False)
        except (OSError, KeyError, TypeError, StopIteration, json.JSONDecodeError) as exc:
            raise ValueError("Independent grounding source verification could not complete") from exc
        _require(report.get("passed") is True and report.get("integrity_passed") is True
                 and report.get("recorded_turns") == report.get("planned_turns") == 24,
                 "Independent grounding source audit failed: " + json.dumps(report.get("failures", [])[:3], ensure_ascii=False))
        if not mechanism_only:
            _require(report.get("provider_provenance_complete") is True
                     and report.get("source_provider_provenance_complete") is True,
                     "Carry source provider provenance is incomplete")
        expected_script = verifier_hashes[(repo / "scripts/audit_companion_grounding.py").resolve()]
        _require(report.get("audit_script_sha256") == expected_script
                 and all(report.get("audit_dependency_sha256", {}).get(name + ".py")
                         == verifier_hashes[(repo / "scripts" / (name + ".py")).resolve()]
                         for name in _AUDIT_NAMES[:-1]), "Independent grounding verifier dependency hashes differ")
        data = reads.read(root / "source-data.json")
        _require([case.get("case") for case in data["cases"]] == list(_CASE_IDS), "Four ordered actual origins are required")
        result = []
        for origin in data["cases"]:
            cid = origin["case"]
            path = root / cid / "archive/step-000/result.json"
            row = reads.read(path)
            replay_path = root / cid / "archive/step-001/result.json"
            replay = reads.read(replay_path)["current"]
            history = deepcopy(origin["history"] + [row["event"]])
            _require(len(origin["history"]) == 14 and len(history) == 15
                     and len({event["id"] for event in history}) == 15
                     and row["history"] == origin["history"],
                     "Carry selection requires fourteen original events and the actual first archive event")
            archive = {event["id"]: event for event in origin["history"]}
            cached, cache_provenance, maintenance = {}, [], []
            for attempt in row["attempts"]:
                receipt = attempt.get("receipt")
                if receipt is None:
                    continue
                if attempt.get("action") == "recall_events":
                    _require(receipt.get("status") == "accepted" and receipt.get("tool") == "recall_events"
                             and receipt.get("returned_ids") == [e["id"] for e in attempt["matched_events"]],
                             "Recall cache requires an accepted actual return receipt")
                    matches = attempt["matched_events"]
                    _require(all(archive.get(e["id"]) == e for e in matches), "Cached recall must be exact original events")
                    cached.update((e["id"], deepcopy(e)) for e in matches)
                    provenance = _provenance(root, path, row, attempt, reads)
                    provenance.update(query=receipt["query"], returned_ids=deepcopy(receipt["returned_ids"]))
                    cache_provenance.append(provenance)
                elif attempt.get("action") == "review_notes":
                    provenance = _provenance(root, path, row, attempt, reads)
                    provenance.update(operation=receipt["operation"], before_revision=receipt["before"]["revision"],
                                      after_revision=receipt["after"]["revision"],
                                      notes_changed=receipt["before"]["notes"] != receipt["after"]["notes"],
                                      received_through_event_id=row["current"]["id"], received_through_role="user")
                    maintenance.append(provenance)
            through = row["current"]["id"] if maintenance else origin["note_state_through_event_id"]
            role = "user" if maintenance else origin["note_state_through_role"]
            covered = next((i for i, event in enumerate(history) if event["id"] == through), None)
            _require(covered is not None and role in ("user", "assistant"), "Actual maintenance opportunity is absent")
            lag = history[covered + 1:]
            unseen = ([history[covered]] if role == "user" else []) + lag
            prior_raw = {p.relative_to(root).as_posix(): reads.sha(p)
                         for p in sorted(path.parent.glob("attempt-*/calls/call-*.json"))}
            result.append({
                "case": cid, "source_condition": "archive", "source_step": 0,
                "history": history, "state": deepcopy(row["after"]),
                "prior_event_id": row["event"]["id"], "prior_reply_present": row["event"]["assistant"] is not None,
                "prior_error": row["error"], "prior_budget_failed": row["budget_failed"],
                "prior_result_path": path.relative_to(root).as_posix(), "prior_result_sha256": reads.sha(path),
                "prior_raw_call_sha256": prior_raw,
                "replay_message": {"day": replay["day"], "text": replay["user"]},
                "replay_message_source": {"result_path": replay_path.relative_to(root).as_posix(),
                                          "result_sha256": reads.sha(replay_path), "field": "current.user/current.day"},
                "common_card_event_id": origin["common_card_event_id"], "closure_event_id": origin["closure_event_id"],
                "common_card_reply_present": origin["common_card_reply_present"],
                "closure_reply_present": origin["closure_reply_present"],
                "cached_events": list(cached.values()),
                "cache_provenance": cache_provenance,
                "archive_through_event_id": row["event"]["id"],
                "note_state_through_event_id": through, "note_state_through_role": role,
                "note_state_excludes_prior_reply": True,
                "state_lag_events": [e["id"] for e in lag],
                "unreviewed_assistant_event_ids": [e["id"] for e in unseen if e["assistant"] is not None],
                "maintenance_provenance": maintenance,
                "inherited_maintenance_provenance": {
                    "source_run": data["source_run"], "source_condition": origin["source_condition"],
                    "note_state_through_event_id": origin["note_state_through_event_id"],
                    "note_state_through_role": origin["note_state_through_role"],
                    "maintenance_provenance": deepcopy(origin["maintenance_provenance"]),
                },
            })
        reads.finish()
        return {"source_run": root.name,
                "source_files": {Path(os.path.relpath(p, root)).as_posix(): digest for p, digest in sorted(reads.files.items())},
                "cases": result,
                "verification": {
                    "kind": "trusted_repository_independent_grounding_audit",
                    "verifier": "scripts/audit_companion_grounding.py", "verifier_sha256": expected_script,
                    "verifier_files": {p.relative_to(repo).as_posix(): digest for p, digest in sorted(verifier_hashes.items())},
                    "audit_passed": report["passed"], "integrity_passed": report["integrity_passed"],
                    "provider_provenance_complete": report["provider_provenance_complete"],
                    "source_provider_provenance_complete": report["source_provider_provenance_complete"],
                    "source_is_mechanism_stub": report["source_is_mechanism_stub"], "evidence_scope": report["evidence_scope"],
                    "checked_source_slots": report["recorded_turns"], "checked_model_calls": report["model_calls"],
                    "audit_checks": sum(report["checks"].values()),
                    "cache_meaning": "Unique original events in actual first-accepted return order, using insertion-order merge across first-turn archive recalls; rejected candidates and subsequent turns are excluded.",
                    "coverage_meaning": "Latest actual note-maintenance opportunity, not a claim that all earlier events were summarized. Current user precedes its later assistant reply.",
                    "provider_evidence_form": "Saved adapter projections and receipt metadata, not independently authenticated server streams.",
                }}
