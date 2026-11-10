"""Prepare a local derivative from an exactly bound inventory/privacy report.

Default operation is read-only preflight. --write requires a new or empty
directory beneath this workspace's publication/. No upload, deletion or move.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import stat

MANIFEST = "derivative-manifest.json"
PROTECTED = {"README.md", "docs/research-paper.md"}
SYNTHETIC_TEST_SOURCE_PATHS = {"runs/publication-delivery-preflight-v1/test_prepare_delivery.py"}
JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"', re.DOTALL)
SHA = re.compile(r"[0-9a-f]{64}\Z")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def strict_json(data):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "Duplicate JSON object key")
            result[key] = value
        return result
    return json.loads(data, object_pairs_hook=pairs)


def relative_name(value):
    require(isinstance(value, str) and bool(value) and "\x00" not in value,
            "A nonempty relative path is required")
    p = PurePosixPath(value)
    require(not p.is_absolute() and not PureWindowsPath(value).anchor
            and "\\" not in value and all(part not in ("", ".", "..") for part in value.split("/"))
            and p.as_posix() == value and ":" not in value,
            "Noncanonical or escaping relative path")
    return p


def reject_links(path):
    # lstat checks reparse points as well as Python's symlink/junction helpers.
    for item in reversed((path, *path.parents)):
        try:
            info = item.lstat()
        except FileNotFoundError:
            continue
        require(not stat.S_ISLNK(info.st_mode)
                and not (getattr(info, "st_file_attributes", 0) & getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 1024))
                and not getattr(item, "is_junction", lambda: False)(),
                "Symlinks, junctions and reparse points are not allowed")


def workspace_root(value):
    path = Path(os.path.abspath(value))
    reject_links(path)
    require(path.is_dir(), "Workspace must be an existing directory")
    require(path.resolve() == path, "Workspace must resolve to its own absolute path")
    return path


def source_path(workspace, name):
    p = relative_name(name)
    path = workspace.joinpath(*p.parts)
    reject_links(path)
    require(path.resolve().is_relative_to(workspace) and path.is_file(),
            "Selected source must be a regular file inside the workspace")
    require(stat.S_ISREG(path.stat().st_mode), "Selected source is not a regular file")
    return path


def output_path(workspace, supplied):
    original = Path(supplied)
    path = Path(os.path.abspath(original if original.is_absolute() else workspace / original))
    publication = workspace / "publication"
    require(path != publication and path.is_relative_to(publication),
            "Output must be a child directory of workspace/publication")
    require(".." not in original.parts, "Output cannot contain parent traversal")
    reject_links(path)
    require(path.resolve().is_relative_to(publication) and path.resolve() != publication,
            "Resolved output escapes publication")
    if path.exists():
        require(path.is_dir() and not any(path.iterdir()), "Output must be new or empty")
    return path


def home_pattern(home_prefix):
    require(isinstance(home_prefix, str) and bool(home_prefix), "Local home prefix is required")
    windows = bool(PureWindowsPath(home_prefix).drive)
    value = home_prefix.replace("\\", "/").rstrip("/")
    require((windows or value.startswith("/")) and len(value.split("/")) >= 3,
            "Local home prefix must be an absolute user-home path")
    expression = r"[\\/]+".join(re.escape(part) for part in value.split("/"))
    return re.compile(expression + r"(?=$|[\\/\s\"'<>`)])", re.IGNORECASE if windows else 0)


def token_spans(token):
    """Map each decoded JSON character back to its exact raw-token span."""
    chars, spans = [], []
    index = 1
    while index < len(token) - 1:
        end = index + 1
        if token[index] == "\\":
            end = index + (6 if token[index + 1] == "u" else 2)
            if (token[index:index + 2] == "\\u" and 0xD800 <= int(token[index + 2:end], 16) <= 0xDBFF
                    and token[end:end + 2] == "\\u" and 0xDC00 <= int(token[end + 2:end + 6], 16) <= 0xDFFF):
                end += 6
            char = json.loads('"' + token[index:end] + '"')
        else:
            char = token[index:end]
        require(len(char) == 1, "Unmappable JSON character")
        chars.append(char)
        spans.append((index, end))
        index = end
    decoded = "".join(chars)
    require(decoded == json.loads(token), "JSON token decoding mismatch")
    return decoded, spans


def redact(data, suffix, pattern):
    """Replace only the matched prefix; preserve every other original byte."""
    text = data.decode("utf-8")
    if suffix.lower() != ".json":
        require(suffix.lower() in {".md", ".txt"}, "Only reviewed JSON/Markdown/text redactions are supported")
        changed, count = pattern.subn("<LOCAL_HOME>", text)
        return changed.encode("utf-8"), count
    original = strict_json(text)
    count = 0

    def token_replace(match):
        nonlocal count
        token = match.group()
        decoded, spans = token_spans(token)
        matches = list(pattern.finditer(decoded))
        for found in reversed(matches):
            token = token[:spans[found.start()][0]] + "<LOCAL_HOME>" + token[spans[found.end() - 1][1]:]
        count += len(matches)
        return token

    changed = JSON_STRING.sub(token_replace, text)

    def expected(value):
        if isinstance(value, str):
            return pattern.sub("<LOCAL_HOME>", value)
        if isinstance(value, list):
            return [expected(item) for item in value]
        if isinstance(value, dict):
            result = {expected(key): expected(item) for key, item in value.items()}
            require(len(result) == len(value), "Redaction would collide JSON keys")
            return result
        return value

    require(strict_json(changed) == expected(original), "Redaction changed JSON beyond approved prefixes")
    return changed.encode("utf-8"), count


def reviewed_false_positive(item, selected):
    """Allow only known, explicit lexical-review classifications bound to bytes.

    A zero count of confirmed credentials is not clearance of an unresolved
    identifier, email or token finding. Unknown/missing classifications fail.
    """
    name = item.get("path")
    if name not in selected:
        return False
    expected = selected[name]["sha256"]
    hashes = [item[key] for key in ("sha256", "current_sha256", "prior_checked_sha256", "classification_source_sha256")
              if key in item]
    if not hashes or any(value != expected for value in hashes):
        return False
    if "current_sha256" in item and not (item.get("present_in_current_inventory") is True
                                         and item.get("same_sha_as_prior_check") is True):
        return False
    if (item.get("classification") == "false_positive_synthetic_test_literal"
            and item.get("resolution_status") == "reviewed_synthetic_fixture_not_private_value"
            and item.get("context_kind") == "test_source"
            and name.endswith(".py")
            and ("tests" in PurePosixPath(name).parts or name in SYNTHETIC_TEST_SOURCE_PATHS)):
        return True
    category = item.get("category")
    if item.get("resolution_status") == "prior_static_fixture_or_example_assessment_retained_not_new_clearance":
        return ((category == "credential_field_value"
                 and item.get("review_status") == "static_unit_test_literals_not_live_credential_read")
                or (category == "email_address" and item.get("review_status") == "example_domain_test_fixture"))
    if category != "literal_bearer_value":
        return False
    if item.get("classification") == "false_positive_natural_language_module_docstring":
        return (item.get("resolution_status") == "reviewed_lexical_false_positive_not_a_credential"
                and item.get("classification_source_sha256") == expected
                and isinstance(item.get("classification_review_sha256"), str)
                and bool(SHA.fullmatch(item["classification_review_sha256"])))
    return (item.get("classification") == "false_positive_natural_language_module_docstring_same_bytes_as_reviewed_source"
            and item.get("resolution_status") in (None, "reviewed_lexical_false_positive_not_a_credential")
            and item.get("present_in_current_inventory") is True
            and item.get("same_sha_as_prior_check") is True
            and item.get("prior_checked_sha256") == expected)


def prepare_copy(workspace, output, *, inventory="docs/publication-readiness.json",
                 privacy="runs/publication-review-v4/privacy-precheck.json", write=False,
                 expected_files=20, expected_occurrences=28, home_prefix=None):
    workspace = workspace_root(workspace)
    destination = output_path(workspace, output)
    inventory_path, privacy_path = source_path(workspace, inventory), source_path(workspace, privacy)
    inventory_bytes, privacy_bytes = inventory_path.read_bytes(), privacy_path.read_bytes()
    listing, report = strict_json(inventory_bytes), strict_json(privacy_bytes)
    require(listing.get("inventory_version") == 3 and listing.get("candidate_paths_complete") is True,
            "A complete version-3 frozen inventory is required")
    require(not any(listing.get(key) for key in ("missing", "rejected_paths", "hash_or_metadata_errors")),
            "Inventory contains unresolved errors")
    require(report.get("schema") == "publication_incremental_privacy_precheck_v1",
            "Unsupported privacy report schema")
    require(report["scope"]["inventory"] == inventory
            and report["scope"]["inventory_sha256"] == digest(inventory_bytes),
            "Privacy report is not bound to these inventory bytes")
    require(not any(report.get(key) for key in ("path_or_read_failures", "inventory_hash_or_metadata_drift", "unexamined_content")),
            "Privacy screening has unresolved coverage/errors")
    assessment = report["assessment"]
    require(assessment.get("inventory_changed_during_check") is False
            and assessment.get("new_confirmed_credential_values", 0) == 0,
            "Privacy assessment is not stable or has a credential finding")
    require(type(expected_files) is int and expected_files > 0 and type(expected_occurrences) is int
            and expected_occurrences >= expected_files, "Invalid expected replacement totals")
    require(assessment["total_known_local_home_path_files_unresolved"] == expected_files
            and assessment["total_known_local_home_path_occurrences_unresolved"] == expected_occurrences,
            "Privacy finding totals differ from explicit expected totals")

    entries = listing["files"]
    require(isinstance(entries, list) and len(entries) == listing["file_count"] == report["scope"]["candidate_files"],
            "Candidate denominator mismatch")
    selected = {}
    for entry in entries:
        name = relative_name(entry["path"]).as_posix()
        require(name != MANIFEST and name not in selected and not name.startswith("publication/"),
                "Duplicate, reserved or recursive publication candidate")
        require(isinstance(entry.get("sha256"), str) and SHA.fullmatch(entry["sha256"])
                and type(entry.get("bytes")) is int and entry["bytes"] >= 0, "Malformed candidate binding")
        selected[name] = entry
    require({k: v["sha256"] for k, v in selected.items()} == report["checked_file_sha256"],
            "Privacy hash map does not cover exactly the candidate bytes")

    approved = {}
    for item in report["new_findings"] + report["prior_findings_carried_forward"]:
        if reviewed_false_positive(item, selected):
            continue
        if item.get("category") != "local_home_path":
            raise ValueError("Non-home privacy finding lacks an explicit hash-bound lexical false-positive review")
        name = item["path"]
        require(name in selected and name not in approved and name not in PROTECTED,
                "Redaction finding is duplicate, unselected or in a protected document")
        require(item.get("resolution_status") == "unresolved_publication_copy_redaction_required",
                "Home-path finding lacks explicit derivative-redaction classification")
        bound = item.get("sha256", item.get("current_sha256"))
        require(bound == selected[name]["sha256"], "Finding is not bound to current candidate bytes")
        require(type(item.get("occurrences")) is int and item["occurrences"] > 0,
                "Invalid per-file replacement count")
        if "current_sha256" in item:
            require(item.get("present_in_current_inventory") is True and item.get("same_sha_as_prior_check") is True,
                    "Prior finding is not confirmed unchanged/present")
        approved[name] = item["occurrences"]
    require(len(approved) == expected_files and sum(approved.values()) == expected_occurrences,
            "Per-file findings disagree with expected totals")
    pattern = home_pattern(str(Path.home()) if home_prefix is None else home_prefix)

    # Every source is checked before creating any output. Planned transformed
    # hashes are then rechecked when copying; drift leaves no ready manifest.
    planned = []
    for name, entry in selected.items():
        path = source_path(workspace, name)
        original = path.read_bytes()
        require(len(original) == entry["bytes"] and digest(original) == entry["sha256"],
                "Candidate original hash/size mismatch: " + name)
        copied, count = redact(original, path.suffix, pattern) if name in approved else (original, 0)
        require(count == approved.get(name, 0), "Exact replacement count mismatch: " + name)
        planned.append({"path": name, "original_sha256": entry["sha256"], "derivative_sha256": digest(copied),
                        "original_bytes": len(original), "derivative_bytes": len(copied),
                        "redacted": bool(count), "replacement_count": count})
    require(inventory_path.read_bytes() == inventory_bytes and privacy_path.read_bytes() == privacy_bytes,
            "Frozen control files changed during preflight")
    result = {
        "schema": "publication_derivative_manifest_v1", "status": "preflight_only" if not write else "local_derivative_prepared",
        "inventory": {"path": inventory, "sha256": digest(inventory_bytes)},
        "privacy_report": {"path": privacy, "sha256": digest(privacy_bytes)},
        "output": destination.relative_to(workspace).as_posix(), "file_count": len(planned),
        "redacted_file_count": len(approved), "replacement_count": sum(approved.values()),
        "replacement_marker": "<LOCAL_HOME>", "files": planned,
        "source_files_unchanged": True, "uploaded": False, "ready_to_publish": False,
        "meaning": "Only a local derivative with exactly reported home-prefix redactions; no comprehensive privacy, license or publication approval.",
        "hash_policy": "Original audit hashes refer to original bytes. First verify every copied file against this derivative map. Redacted files do not match their original hashes; this manifest does not rewrite old audit claims.",
        "protected_documents_copied_verbatim": sorted(PROTECTED & selected.keys()),
    }
    if not write:
        return result
    destination = output_path(workspace, output)  # Recheck immediately before mutation.
    destination.mkdir(parents=True, exist_ok=True)
    for item in planned:
        source = source_path(workspace, item["path"])
        original = source.read_bytes()
        require(digest(original) == item["original_sha256"], "Source changed after preflight: " + item["path"])
        copied, count = redact(original, source.suffix, pattern) if item["redacted"] else (original, 0)
        require(digest(copied) == item["derivative_sha256"] and count == item["replacement_count"],
                "Derivative differs from preflight: " + item["path"])
        target = destination / item["path"]
        reject_links(target)
        require(target.resolve().is_relative_to(destination), "Copy target escaped destination")
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as stream:
            stream.write(copied)
    for item in planned:
        require(digest(source_path(workspace, item["path"]).read_bytes()) == item["original_sha256"],
                "Source changed during copying: " + item["path"])
        target = destination / item["path"]
        reject_links(target)
        require(digest(target.read_bytes()) == item["derivative_sha256"], "Copied file verification failed")
    require(inventory_path.read_bytes() == inventory_bytes and privacy_path.read_bytes() == privacy_bytes,
            "Frozen control files changed during copying")
    manifest_path = destination / MANIFEST
    with manifest_path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--inventory", default="docs/publication-readiness.json")
    parser.add_argument("--privacy", default="runs/publication-review-v4/privacy-precheck.json")
    parser.add_argument("--expected-files", type=int, default=20)
    parser.add_argument("--expected-occurrences", type=int, default=28)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    try:
        result = prepare_copy(Path(__file__).resolve().parents[1], args.output, inventory=args.inventory,
                              privacy=args.privacy, expected_files=args.expected_files,
                              expected_occurrences=args.expected_occurrences, write=args.write)
    except (ValueError, KeyError, TypeError, OSError, UnicodeError) as exc:
        # Never emit exception values: decoding/filesystem exceptions may contain
        # a local path or matched text. No success manifest is written on failure.
        print(json.dumps({"status": "failed_closed", "error_type": type(exc).__name__}))
        return 1
    print(json.dumps({k: result[k] for k in ("status", "output", "file_count", "redacted_file_count", "replacement_count", "uploaded", "ready_to_publish")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
