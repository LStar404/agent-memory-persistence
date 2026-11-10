"""Prepare a path-allowlisted publication inventory; never upload or delete.

This reads completed-study metadata and computes file sizes/hashes. It does not
run audits, inspect raw content for privacy, infer a license, or package files.
Default execution only prints a small summary; --output explicitly writes JSON.
"""

from datetime import datetime, timezone
import argparse
import hashlib
import json
import os
from pathlib import Path, PureWindowsPath


CORE_DIRS = ("src/experience_loops", "scripts", "tests")
CORE_FILES = ("README.md", "pyproject.toml", "requirements-lock.txt", "benchmarks/cases.json", "benchmarks/companion_encounters.json", "benchmarks/companion_revision_cases.json",
              "docs/lifespan-protocol.md", "docs/sources.json", "docs/implementation-contract.md", "docs/integration.md",
              "docs/research-findings.md", "docs/constructive-memory-reference-notes.json", "docs/attention-reference-notes.json",
              "docs/openai-memory-reference-notes.json", "docs/philosophical-agent-architecture.md",
              "docs/philosophical-architecture-reference-notes.json", "docs/intention-activity-pilot-design.md",
              "docs/research-paper.md", "docs/memory-theory-reference-notes.json", "docs/next-self-continuity-design.md",
              "docs/research-conclusion-report.md", "docs/handoff-to-codex.md")
LICENSE_FILES = ("LICENSE", "LICENSE.md", "LICENSE.txt", "COPYING", "NOTICE")
# Post-audit interpretation and preparation artifacts are explicit indexed
# evidence. They need not (and often cannot) occur in the earlier audit closure.
# Do not follow arbitrary protocol links or include unrelated run-directory files.
PAPER_ROLES = {"summary", "manifest", "independent_audit", "protocol", "protocol_snapshot", "frozen_protocol",
               "protocol_provenance", "validation", "interaction_diagnostics", "realized_treatment_check",
               "reference_notes", "source_diagnostic", "preparation_validation", "auditor_validation",
               "interface_diagnostics", "post_run_diagnostics", "paired_probe_analysis", "sources", "bindings", "early_observation",
               "publication_bindings"}
EXCLUDED_DIRS = {".chatgpt-plan-local", ".venv", "venv", ".git", ".codex", ".agents", "__pycache__",
                 "temp", "tmp", "ref", "node_modules", "model-tmp", "_model_tmp"}
EXCLUDED_PREFIXES = (".pytest", "pytest-of-", "practice-audit-", ".test-tmp", ".env")


def exclusion(relative):
    for part in relative.parts:
        lower = part.casefold()
        if lower in EXCLUDED_DIRS or lower.startswith(EXCLUDED_PREFIXES):
            return "excluded directory or private environment path"
        if "host-id" in lower or "host_id" in lower or "credential" in lower or "token-cache" in lower:
            return "excluded host identity or credential path"
        if lower.endswith((".pyc", ".pyo", ".sqlite-wal", ".sqlite-shm")):
            return "excluded cache or live database sidecar"
        if Path(lower).suffix not in (".py", ".md") and any(word in lower for word in (
                "account", "authorization", "auth-config", "auth_config", "oauth", "access-token", "refresh-token")):
            return "excluded account or authorization configuration"
        if lower in ("auth.json", "auth.toml", "auth.yaml", "tokens.json", "settings.json"):
            return "excluded private runtime configuration"
    return None


class Inventory:
    def __init__(self, workspace):
        self.workspace = Path(workspace).resolve()
        self.files, self.rejected, self.missing, self.errors, self.skipped_core_directories = {}, [], [], [], []

    def safe(self, supplied, *, purpose):
        original = Path(supplied)
        if not original.is_absolute():
            original = self.workspace / original
        # Retain .. lexically until after exclusion checks, then resolve for
        # boundary checking. Any symlink/junction component is refused.
        try:
            lexical = original.relative_to(self.workspace)
        except ValueError:
            self.rejected.append({"path": "<absolute path outside workspace>", "purpose": purpose, "reason": "outside workspace"})
            return None
        label = lexical.as_posix()
        reason = exclusion(lexical)
        if reason:
            self.rejected.append({"path": label, "purpose": purpose, "reason": reason})
            return None
        # Collapse lexical parent traversal before inspecting any component;
        # an escaping dependency must not even be statted outside the workspace.
        normalized = Path(os.path.abspath(original))
        if not normalized.is_relative_to(self.workspace):
            self.rejected.append({"path": label, "purpose": purpose, "reason": "resolved path escapes workspace"})
            return None
        cursor = self.workspace
        for part in lexical.parts:
            cursor = cursor / part
            if cursor.is_symlink() or getattr(cursor, "is_junction", lambda: False)():
                reason = "symlink or directory junction is not followed"
                break
        if reason:
            self.rejected.append({"path": label, "purpose": purpose, "reason": reason})
            return None
        resolved = original.resolve()
        if not resolved.is_relative_to(self.workspace):
            reason = "resolved path escapes workspace"
        elif reason is None:
            reason = exclusion(resolved.relative_to(self.workspace))
        if reason:
            self.rejected.append({"path": label, "purpose": purpose, "reason": reason})
            return None
        return resolved

    def add(self, supplied, group, expected=None):
        path = self.safe(supplied, purpose=group)
        if path is None:
            return None
        relative = path.relative_to(self.workspace).as_posix()
        if not path.is_file():
            self.missing.append({"path": relative, "purpose": group})
            return None
        if relative not in self.files:
            before = path.stat()
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            after = path.stat()
            if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                self.errors.append({"path": relative, "reason": "file changed while hashing"})
                return None
            self.files[relative] = {"path": relative, "bytes": after.st_size, "sha256": digest.hexdigest(), "groups": []}
        entry = self.files[relative]
        if group not in entry["groups"]:
            entry["groups"].append(group)
        if expected is not None and expected != entry["sha256"]:
            self.errors.append({"path": relative, "reason": "recorded hash differs from actual bytes", "recorded_sha256": expected,
                                "actual_sha256": entry["sha256"]})
        return path

    def read_json(self, supplied, group, expected=None):
        path = self.add(supplied, group, expected)
        if path is None:
            return None
        if expected is not None and self.files[path.relative_to(self.workspace).as_posix()]["sha256"] != expected:
            return None
        try:
            content = path.read_bytes()
            relative = path.relative_to(self.workspace).as_posix()
            if hashlib.sha256(content).hexdigest() != self.files[relative]["sha256"]:
                self.errors.append({"path": relative, "reason": "JSON changed after hashing"})
                return None
            return json.loads(content.decode("utf-8"))
        except (ValueError, UnicodeError) as exc:
            self.errors.append({"path": path.relative_to(self.workspace).as_posix(), "reason": "invalid JSON", "error_type": type(exc).__name__})
            return None


def build_inventory(workspace, *, index="docs/research-evidence-index.json", latest_run=None):
    inventory = Inventory(workspace)
    document = inventory.read_json(index, "core")
    if not isinstance(document, dict) or not isinstance(document.get("records"), list):
        raise ValueError("An accessible evidence index with a records list is required")
    extras = document.get("publication_extra_files", {})
    if not isinstance(extras, dict):
        inventory.errors.append({"field": "publication_extra_files", "reason": "publication_extra_files must be a relative-path to SHA-256 object"})
        extras = {}
    for relative, expected in extras.items():
        if (not isinstance(relative, str) or not relative.strip() or "\x00" in relative
                or Path(relative).anchor or PureWindowsPath(relative).anchor):
            inventory.errors.append({"field": "publication_extra_files", "reason": "publication extra file paths must be nonempty relative paths"})
            continue
        if (not isinstance(expected, str) or len(expected) != 64
                or any(character not in "0123456789abcdef" for character in expected)):
            inventory.errors.append({"field": "publication_extra_files", "path": relative,
                                     "reason": "publication extra files require a 64-character lowercase hexadecimal SHA-256"})
            continue
        # Only this exact file is authorized; add applies the shared path guard
        # and hash binding, and never traverses a supplied directory.
        inventory.add(relative, "paper_evidence", expected)
    for relative in CORE_FILES:
        inventory.add(relative, "core")
    for relative in CORE_DIRS:
        directory = inventory.safe(relative, purpose="core")
        if directory is None or not directory.is_dir():
            continue
        for current, directories, files in os.walk(directory, followlinks=False):
            kept = []
            for name in directories:
                child = Path(current) / name
                reason = exclusion(child.relative_to(inventory.workspace))
                if reason:
                    inventory.skipped_core_directories.append({"path": child.relative_to(inventory.workspace).as_posix(), "reason": reason})
                elif inventory.safe(child, purpose="core directory") is not None:
                    kept.append(name)
            directories[:] = kept
            for name in files:
                if name.endswith(".py"):
                    inventory.add(Path(current) / name, "core")
    licenses = []
    for name in LICENSE_FILES:
        path = inventory.safe(name, purpose="license")
        if path is not None and path.is_file():
            inventory.add(path, "core")
            licenses.append(name)
    completed, ignored = [], []
    for record in document["records"]:
        if not str(record.get("status", "")).startswith("finished"):
            ignored.append({"id": record.get("id"), "status_as_indexed": record.get("status")})
            continue
        completed.append(record)
        for role, relative in record.get("paths", {}).items():
            if role in PAPER_ROLES or role.startswith("semantic"):
                inventory.add(relative, "paper_evidence", record.get("hashes", {}).get(role + "_sha256"))
    def include_completed_run(record, group):
        paths = record.get("paths", {})
        manifest_path = paths.get("manifest", "runs/" + str(record.get("id")) + "/manifest.json")
        summary_path = paths.get("summary", "runs/" + str(record.get("id")) + "/summary.json")
        manifest = inventory.read_json(manifest_path, "paper_evidence")
        summary = inventory.read_json(summary_path, "paper_evidence")
        audit_path = paths.get("independent_audit", "runs/" + str(record.get("id")) + "/independent-audit.json")
        audit = inventory.read_json(audit_path, "paper_evidence")
        planned = manifest.get("planned_positions") if isinstance(manifest, dict) else None
        closure, closure_source = audit, "independent_audit"
        closure_fields = {"planned_positions", "recorded_positions", "audited_run_file_sha256", "source_dependency_sha256"}
        if isinstance(audit, dict) and not closure_fields <= set(audit):
            # This is an explicitly indexed file inventory, not a replacement
            # independent audit. Existing complete-schema audits cannot be
            # rescued or overridden by supplying this compatibility sidecar.
            path = paths.get("publication_bindings")
            expected = record.get("hashes", {}).get("publication_bindings_sha256")
            if not isinstance(path, str) or not isinstance(expected, str) or len(expected) != 64:
                inventory.errors.append({"id": record.get("id"), "reason": "publication bindings require an indexed path and SHA-256 for the reduced audit schema"})
                return None, "reduced audit has no indexed publication bindings"
            closure = inventory.read_json(path, "paper_evidence", expected)
            bound_paths = {role: inventory.safe(value, purpose="publication binding") for role, value in (
                ("manifest", manifest_path), ("summary", summary_path), ("independent_audit", audit_path))}
            valid_maps = isinstance(closure, dict) and all(isinstance(closure.get(field), dict) and all(
                isinstance(name, str) and bool(name) and isinstance(value, str) and len(value) == 64
                and all(character in "0123456789abcdef" for character in value)
                for name, value in closure[field].items()) for field in ("audited_run_file_sha256", "source_dependency_sha256"))
            bound = isinstance(closure, dict) and all(value is not None and isinstance(closure.get(role + "_sha256"), str)
                and closure.get(role + "_sha256") == inventory.files.get(value.relative_to(inventory.workspace).as_posix(), {}).get("sha256")
                for role, value in bound_paths.items())
            if (not isinstance(closure, dict) or closure.get("schema") != "recorded_run_bindings_v1" or not bound or not valid_maps
                    or type(audit.get("positions")) is not int or audit.get("positions") != planned
                    or audit.get("retained_all_positions") is not True
                    or any(type(closure.get(field)) is not int or closure[field] != planned for field in ("planned_positions", "recorded_positions"))):
                inventory.errors.append({"id": record.get("id"), "reason": "publication bindings fail schema, three-file hash binding, or original audit position checks"})
                return None, "invalid publication bindings for reduced audit"
            closure_source = "indexed_publication_bindings_not_a_new_audit"
        complete = (type(planned) is int and planned > 0 and isinstance(summary, dict)
                    and type(summary.get("finished_positions")) is int and summary.get("finished_positions") == planned
                    and isinstance(audit, dict) and audit.get("integrity_passed") is True
                    and isinstance(closure, dict) and type(closure.get("planned_positions")) is int and type(closure.get("recorded_positions")) is int
                    and closure.get("planned_positions") == closure.get("recorded_positions") == planned
                    and isinstance(closure.get("audited_run_file_sha256"), dict)
                    and isinstance(closure.get("source_dependency_sha256"), dict))
        if not complete:
            return None, "complete summary and independent-audit position inventory not available"
        safe_audit = inventory.safe(audit_path, purpose=group + " audit")
        if safe_audit is None:
            return None, "independent audit path is not allowed"
        run_root = safe_audit.parent
        if not run_root.is_relative_to(inventory.workspace / "runs"):
            inventory.errors.append({"reason": "completed run must be under the explicit runs directory"})
            return None, "completed run is outside workspace/runs"
        source_base = None
        source_path = run_root / "source-data.json"
        # A fresh run can have a complete audited closure and no inherited
        # source dependencies. Do not invent a source-data file for that case.
        # Nonempty dependency maps still require their explicit, guarded base.
        if closure["source_dependency_sha256"] or source_path.exists():
            source_data = inventory.read_json(source_path, group)
            if not isinstance(source_data, dict) or not isinstance(source_data.get("source_run"), str):
                return None, "source dependency base is missing"
            source_base = inventory.safe(run_root.parent / source_data["source_run"], purpose="source dependency base")
            if source_base is None or not source_base.is_relative_to(inventory.workspace / "runs"):
                inventory.errors.append({"reason": "source dependency base must stay in workspace/runs"})
                return None, "source dependency base is not allowed"
        for relative, expected in closure["audited_run_file_sha256"].items():
            inventory.add(run_root / relative, group, expected)
        for relative, expected in closure["source_dependency_sha256"].items():
            inventory.add(source_base / relative, "source_dependency", expected)
        return {"id": record["id"], "status_as_indexed": record["status"], "planned_positions": planned,
                  "evidence_level_as_recorded": summary.get("evidence_level"),
                  "audit_passed_as_recorded": audit.get("passed"), "integrity_passed_as_recorded": audit.get("integrity_passed"),
                  "provider_provenance_complete_as_recorded": audit.get("provider_provenance_complete"),
                  "source_provider_provenance_complete_as_recorded": audit.get("source_provider_provenance_complete"),
                  "file_inventory_source": closure_source,
                  "source_dependency_base": source_base.relative_to(inventory.workspace).as_posix() if source_base is not None else None}, None

    candidates = [record for record in reversed(completed) if latest_run is None or record.get("id") == latest_run]
    latest, ineligible = None, []
    for record in candidates:
        latest, reason = include_completed_run(record, "latest_run")
        if latest is not None:
            break
        ineligible.append({"id": record.get("id"), "reason": reason})
    if latest_run is not None and not candidates:
        ineligible.append({"id": latest_run, "reason": "not an indexed finished study; no completion inferred from directory contents"})
    anchors = document.get("publication_anchor_runs", [])
    supporting = []
    if (not isinstance(anchors, list) or any(not isinstance(value, str) or not value.strip() for value in anchors)
            or len(set(anchors)) != len(anchors)):
        inventory.errors.append({"reason": "publication_anchor_runs must contain unique nonempty indexed study IDs"})
        anchors = []
    for identity in anchors:
        matches = [record for record in document["records"] if record.get("id") == identity]
        if len(matches) != 1 or not str(matches[0].get("status", "")).startswith("finished"):
            inventory.errors.append({"id": identity, "reason": "publication anchor must name one indexed finished study; no fallback"})
            continue
        record = matches[0]
        if any(not isinstance(record.get("paths", {}).get(role), str)
               or not isinstance(record.get("hashes", {}).get(role + "_sha256"), str)
               or len(record["hashes"][role + "_sha256"]) != 64
               for role in ("manifest", "summary", "independent_audit")):
            inventory.errors.append({"id": identity, "reason": "publication anchor requires indexed manifest, summary and independent-audit paths and hashes"})
            continue
        if latest is not None and identity == latest["id"]:
            continue  # The latest closure already supplies this explicitly named anchor.
        included, reason = include_completed_run(record, "supporting_run")
        if included is None:
            inventory.errors.append({"id": identity, "reason": "publication anchor incomplete; no fallback: " + reason})
        else:
            supporting.append(included)
    files = sorted(inventory.files.values(), key=lambda entry: entry["path"])
    groups = {group: {"file_count": sum(group in entry["groups"] for entry in files),
                      "uncompressed_bytes": sum(entry["bytes"] for entry in files if group in entry["groups"])}
              for group in ("core", "paper_evidence", "latest_run", "supporting_run", "source_dependency")}
    return {"inventory_version": 3, "captured_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "planning_only_not_published", "index": inventory.safe(index, purpose="index label").relative_to(inventory.workspace).as_posix(),
            "method": "Explicit allowlist, latest completed study plus indexed publication anchors, and recorded audit dependency maps. Sizes and SHA-256 recomputed; no audits rerun or raw content privacy review performed.",
            "completed_study_count": len(completed), "completed_studies": [{"id": record["id"], "status_as_indexed": record["status"],
                "limitations_source": "Original evidence-index record; preserve its complete limitations and scope notes unchanged."} for record in completed],
            "uncompleted_index_records": ignored, "latest_completed_run": latest, "ineligible_latest_candidates": ineligible,
            "publication_anchor_runs": document.get("publication_anchor_runs", []), "supporting_completed_runs": supporting,
            "file_count": len(files), "uncompressed_bytes": sum(entry["bytes"] for entry in files), "groups": groups, "files": files,
            "missing": inventory.missing, "rejected_paths": inventory.rejected, "hash_or_metadata_errors": inventory.errors,
            "excluded_core_directories": inventory.skipped_core_directories,
            "candidate_paths_complete": latest is not None and not inventory.missing and not inventory.rejected and not inventory.errors,
            "privacy_content_review_completed": False, "license_files_present": licenses,
            "caveats": ["Metadata and hashes do not establish absence of account IDs or other private content; proposed files need a bounded content review before upload.",
                "No upload, deletion, credential access, packaging or inference is performed. Existing excluded directories, including practice-audit-8datktgh, are left untouched.",
                "No license is invented when license files are absent.",
                "Original indexed disclaimers, missing results, provider incompleteness and source provenance remain attached; source branches must not be pooled as independent samples.",
                "Latest and explicitly anchored closures do not imply complete raw-data reproduction for every older indexed study.",
                "Public-copy redaction changes hashes; preserve originals and mark any derivative/redaction manifest explicitly.",
                "Core and optional live-provider environment pinning require separate review; a host schedule seed is not a provider sampling seed."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--index", default="docs/research-evidence-index.json")
    parser.add_argument("--latest-run")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = build_inventory(args.workspace, index=args.index, latest_run=args.latest_run)
    if args.output is not None:
        guard = Inventory(args.workspace)
        output = guard.safe(args.output, purpose="inventory output")
        selected = {entry["path"] for entry in report["files"]}
        if output is None or not output.is_relative_to(guard.workspace / "docs") or output.relative_to(guard.workspace).as_posix() in selected:
            raise ValueError("Inventory output must be an unselected JSON path under workspace/docs")
        if output.suffix != ".json":
            raise ValueError("Inventory output must be JSON")
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "completed_study_count", "latest_completed_run", "supporting_completed_runs", "file_count",
        "uncompressed_bytes", "groups", "candidate_paths_complete", "missing", "rejected_paths", "hash_or_metadata_errors")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
