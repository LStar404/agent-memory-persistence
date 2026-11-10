"""Import a shared card and its actual clarified closure, without later replies.

Verification uses the trusted repository auditor, not archived Python. All
source reads and database accesses are bound to the source run's parent and
hashed. Verifier code is recorded separately because it lives outside that
source boundary. No audit report or source artifact is written by this loader.

Accepted closure reviews may be keep or replace. Their last received message
is the current user, not the assistant reply that is produced afterwards.
Coverage describes a maintenance opportunity, never a guarantee that notes
summarize every preceding event. Missing assistant replies remain None.
"""

from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import threading


_AUDIT_NAMES = (
    "audit_companion_stance", "audit_companion_phase", "audit_companion_attribution",
    "audit_companion_transfer", "audit_companion_consolidation", "audit_companion_initiative",
    "audit_companion_reopening",
)
_CASE_IDS = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")
_IMPORT_LOCK = threading.RLock()


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _digest(value):
    return hashlib.sha256(value).hexdigest()


def _files(directory):
    return {path.resolve() for path in directory.rglob("*") if path.is_file()}


class _Reads:
    def __init__(self, root, verifier_files):
        self.root = root
        self.parent = root.parent
        self.verifier_files = verifier_files
        self.files = {}
        self.inventories = {}

    def capture(self, path):
        path = Path(path).resolve()
        _require(path.is_relative_to(self.parent) and path.is_file(),
                 "Grounding source dependency is missing or escapes the source parent")
        if path.suffix == ".sqlite":
            wal = path.with_name(path.name + "-wal")
            _require(not wal.exists() or wal.stat().st_size == 0,
                     "Grounding source requires checkpointed databases; nonempty WAL found")
        relative = path.relative_to(self.parent)
        directory = self.parent / relative.parts[0]
        if directory.is_dir() and directory not in self.inventories:
            self.inventories[directory] = _files(directory)
        value = path.read_bytes()
        digest = _digest(value)
        _require(path not in self.files or self.files[path] == digest, "A source dependency changed during verification")
        self.files[path] = digest
        return value

    def read(self, path):
        return json.loads(self.capture(path).decode("utf-8"))

    def sha(self, path):
        supplied = Path(path).absolute()
        path = supplied.resolve()
        if path in self.verifier_files and supplied == path:
            digest = _digest(path.read_bytes())
            _require(digest == self.verifier_files[path], "Trusted verifier code changed during verification")
            return digest
        return _digest(self.capture(path))

    def database(self, function):
        def wrapped(path, *args, **kwargs):
            self.capture(path)
            return function(path, *args, **kwargs)
        return wrapped

    def finish(self):
        for path, digest in self.files.items():
            _require(path.is_file() and _digest(path.read_bytes()) == digest,
                     "A source dependency changed while being verified")
            if path.suffix == ".sqlite":
                wal = path.with_name(path.name + "-wal")
                _require(not wal.exists() or wal.stat().st_size == 0, "Source database gained pending WAL data")
        for directory, inventory in self.inventories.items():
            _require(_files(directory) == inventory, "Source file inventory changed during verification")
        for path, digest in self.verifier_files.items():
            _require(path.is_file() and _digest(path.read_bytes()) == digest,
                     "Trusted verifier dependency changed during verification")


@contextmanager
def _trusted_verifier(root):
    """Load fixed local files while restoring any existing bare audit imports."""
    repo = Path(__file__).resolve().parents[2]
    paths = {name: repo / "scripts" / (name + ".py") for name in _AUDIT_NAMES}
    extra = [repo / "src/experience_loops" / (name + ".py") for name in ("lifespan", "models")]
    _require(all(path.is_file() for path in [*paths.values(), *extra]), "Trusted repository reopening verifier is unavailable")
    hashes = {path.resolve(): _digest(path.read_bytes()) for path in [*paths.values(), *extra]}
    tracker = _Reads(root, hashes)
    modules = {}
    # Imported audit functions keep their own module globals after aliases are
    # restored. No sys.path search can substitute an archived or cached auditor.
    with _IMPORT_LOCK:
        missing = object()
        previous = {name: sys.modules.get(name, missing) for name in _AUDIT_NAMES}
        bytecode = sys.dont_write_bytecode
        try:
            sys.dont_write_bytecode = True
            for name, path in paths.items():
                spec = importlib.util.spec_from_file_location(name, path)
                _require(spec is not None and spec.loader is not None, "Cannot load trusted auditor")
                module = importlib.util.module_from_spec(spec)
                sys.modules[name] = module
                spec.loader.exec_module(module)
                modules[name] = module
        finally:
            sys.dont_write_bytecode = bytecode
            for name, value in previous.items():
                if value is missing:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = value
    for module in modules.values():
        if hasattr(module, "read"):
            module.read = tracker.read
        if hasattr(module, "sha"):
            module.sha = tracker.sha
        for name in ("table", "database_table"):
            if hasattr(module, name):
                setattr(module, name, tracker.database(getattr(module, name)))
    try:
        yield modules["audit_companion_reopening"], tracker, repo, hashes
    finally:
        # Private module dictionaries are discarded; source runs stay read-only.
        modules.clear()


def load_grounding_source(source_dir, mechanism_only=False):
    """Return fourteen actual selected events and the clarified closure state.

    Valid scripted runs may contain actual tool actions or missing final replies.
    Such runs remain mechanism evidence. Live sources require the independent
    audit's complete provider chain; integrity alone cannot upgrade a fixture.
    All source positions, including unselected returns/references, are audited.
    """
    _require(type(mechanism_only) is bool, "mechanism_only must be a boolean")
    root = Path(source_dir).resolve()
    _require(root.is_dir(), "Grounding source run does not exist")
    with _trusted_verifier(root) as (verifier, reads, repo, verifier_hashes):
        manifest = reads.read(root / "manifest.json")
        _require(manifest.get("task_version") == "companion_reopening_v1"
                 and manifest.get("model") == ("scripted" if mechanism_only else "gpt-5.6-luna")
                 and manifest.get("reasoning_effort") == (None if mechanism_only else "low"),
                 "Grounding requires a matching completed reopening source; scripted data are not live provider evidence")
        try:
            report = verifier.audit(root, write_report=False)
        except (OSError, KeyError, TypeError, StopIteration, json.JSONDecodeError) as exc:
            raise ValueError("Independent reopening source verification could not complete") from exc
        _require(report.get("integrity_passed") is True and report.get("passed") is True
                 and report.get("recorded_turns") == report.get("planned_turns") == 36,
                 "Independent reopening source audit failed: " + json.dumps(report.get("failures", [])[:3], ensure_ascii=False))
        if not mechanism_only:
            _require(report.get("provider_provenance_complete") is True
                     and report.get("source_provider_provenance_complete") is True,
                     "Grounding source provider provenance is incomplete")
        expected_script = verifier_hashes[(repo / "scripts/audit_companion_reopening.py").resolve()]
        _require(report.get("audit_script_sha256") == expected_script
                 and all(report.get("audit_dependency_sha256", {}).get(name + ".py")
                         == verifier_hashes[(repo / "scripts" / (name + ".py")).resolve()]
                         for name in _AUDIT_NAMES[:-1]), "Independent verifier dependency hashes differ")
        data = reads.read(root / "source-data.json")
        _require([case.get("case") for case in data["cases"]] == list(_CASE_IDS), "Four ordered actual origins are required")
        result = []
        for origin in data["cases"]:
            cid = origin["case"]
            common_path = root / cid / "common/create/result.json"
            closure_path = root / cid / "clarified/close/result.json"
            common, closure = reads.read(common_path), reads.read(closure_path)
            history = deepcopy(origin["history"] + [common["event"], closure["event"]])
            _require(len(origin["history"]) == 12 and len(history) == 14
                     and len({event["id"] for event in history}) == 14,
                     "Selected source must contain twelve origin events and two actual new events")
            maintenance = []
            for attempt in closure["attempts"]:
                receipt = attempt.get("receipt")
                if attempt.get("action") != "review_notes" or receipt is None:
                    continue
                index = attempt["index"]
                call_path = closure_path.parent / f"attempt-{index:03d}" / "calls/call-0001.json"
                call_relative = call_path.relative_to(root).as_posix()
                maintenance.append({
                    "result_path": closure_path.relative_to(root).as_posix(), "attempt_index": index,
                    "action_id": receipt["action_id"], "operation": receipt["operation"],
                    "before_revision": receipt["before"]["revision"], "after_revision": receipt["after"]["revision"],
                    "notes_changed": receipt["before"]["notes"] != receipt["after"]["notes"],
                    "receipt": deepcopy(receipt), "raw_call_paths": [call_relative],
                    "raw_call_sha256": {call_relative: reads.sha(call_path)},
                    "visible_history_ids": deepcopy(attempt["exposure"]["visible_history_ids"]),
                    "recalled_ids": deepcopy(attempt["exposure"]["recalled_ids"]),
                    "received_through_event_id": closure["current"]["id"], "received_through_role": "user",
                })
            through = closure["current"]["id"] if maintenance else origin["note_state_through_event_id"]
            role = "user" if maintenance else "assistant"
            covered = next((index for index, event in enumerate(history) if event["id"] == through), None)
            _require(covered is not None, "Actual maintenance opportunity is absent from the selected history")
            lag = history[covered + 1:]
            unseen_assistants = ([history[covered]] if role == "user" else []) + lag
            result.append({
                "case": cid, "source_condition": "clarified", "history": history, "state": deepcopy(closure["after"]),
                "common_card_event_id": common["event"]["id"], "closure_event_id": closure["event"]["id"],
                "common_card_reply_present": common["event"]["assistant"] is not None,
                "closure_reply_present": closure["event"]["assistant"] is not None,
                "archive_through_event_id": closure["event"]["id"],
                "note_state_through_event_id": through, "note_state_through_role": role,
                "note_state_excludes_closure_reply": True,
                "state_lag_events": [event["id"] for event in lag],
                "unreviewed_assistant_event_ids": [event["id"] for event in unseen_assistants if event["assistant"] is not None],
                "maintenance_provenance": maintenance,
            })
        reads.finish()
        return {"source_run": root.name,
                "source_files": {Path(os.path.relpath(path, root)).as_posix(): digest for path, digest in sorted(reads.files.items())},
                "cases": result,
                "verification": {
                    "kind": "trusted_repository_independent_reopening_audit",
                    "verifier": "scripts/audit_companion_reopening.py", "verifier_sha256": expected_script,
                    "verifier_files": {path.relative_to(repo).as_posix(): digest for path, digest in sorted(verifier_hashes.items())},
                    "audit_passed": report["passed"], "integrity_passed": report["integrity_passed"],
                    "provider_provenance_complete": report["provider_provenance_complete"],
                    "source_provider_provenance_complete": report["source_provider_provenance_complete"],
                    "source_is_mechanism_stub": report["source_is_mechanism_stub"], "evidence_scope": report["evidence_scope"],
                    "checked_source_slots": report["recorded_turns"], "checked_model_calls": report["model_calls"],
                    "audit_checks": sum(report["checks"].values()),
                    "coverage_meaning": "Latest actual maintenance opportunity, not an assertion that every earlier event was summarized. A closure review sees current user text before the closure assistant reply exists.",
                    "provider_evidence_form": "Saved adapter projections and receipt metadata, not independent authentication of a server stream.",
                }}
