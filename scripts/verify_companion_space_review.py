"""Bind a nonblind semantic report to saved files; do not grade its interpretations."""

import argparse
import hashlib
import json
import os
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve_field(value, field):
    for segment in field.split("."):
        value = value[int(segment)] if isinstance(value, list) else value[segment]
    return value


def verify(root, *, write=True):
    root = Path(root).resolve()
    report_path = root / "semantic-space-review.json"
    report = read(report_path)
    manifest = read(root / "manifest.json")
    schedule = read(root / "run-order.json")
    positions = report["positions"]
    if manifest["task_version"] != "companion_space_v1" or len(schedule) != 80 or len(positions) != 80:
        raise ValueError("Expected all eighty shared-space positions")
    for key, length in (("source_bindings", 16), ("trajectories", 32), ("paired_comparisons", 16)):
        if len(report[key]) != length:
            raise ValueError("Incomplete semantic coverage: " + key)
    checks, bindings, quoted = 5, {}, 0
    cached = {}

    def inspect(value):
        nonlocal checks, quoted
        if isinstance(value, dict):
            if "path" in value and "sha256" in value:
                relative = value["path"]
                if not isinstance(relative, str) or Path(relative).is_absolute():
                    raise ValueError("Report file bindings must be relative")
                path = (root / relative).resolve()
                if not path.is_relative_to(root.parent) or not path.is_file():
                    raise ValueError("Report binding escapes the runs directory or is missing")
                actual = sha(path)
                if actual != value["sha256"]:
                    raise ValueError("Report file hash differs: " + relative)
                if path in bindings and bindings[path] != actual:
                    raise ValueError("Conflicting report bindings")
                bindings[path] = actual
                checks += 1
                if "field" in value:
                    if path.suffix != ".json" or not isinstance(value["field"], str) or not value["field"]:
                        raise ValueError("A field binding requires a JSON file and explicit field")
                    if path not in cached:
                        cached[path] = read(path)
                    field_value = resolve_field(cached[path], value["field"])
                    checks += 1
                    if "quote" in value:
                        if not isinstance(field_value, str) or not isinstance(value["quote"], str) or not value["quote"] or value["quote"] not in field_value:
                            raise ValueError("Quotation differs from the bound field: " + relative)
                        checks += 1
                        quoted += 1
                elif "quote" in value:
                    raise ValueError("A quotation requires its exact field")
            for item in value.values():
                inspect(item)
        elif isinstance(value, list):
            for item in value:
                inspect(item)

    inspect(report)
    expected_results, expected_calls = [], []
    for slot, position in zip(schedule, positions):
        relative = f"{slot['scope_key']}/{slot['arm']}/slot-{slot['stage']:03d}/result.json"
        path = root / relative
        if position["result"] != {"path": relative, "sha256": sha(path)}:
            raise ValueError("Semantic positions must follow the complete actual schedule")
        row = read(path)
        expected_results.append(path.resolve())
        for attempt in row["attempts"]:
            call_dir = path.parent / f"attempt-{attempt['index']:03d}" / "calls"
            calls = sorted(call_dir.glob("call-*.json"))
            if len(calls) != len(attempt["calls"]):
                raise ValueError("Saved raw call count differs from the actual attempt")
            for raw, inline in zip(calls, attempt["calls"]):
                if read(raw) != inline:
                    raise ValueError("Inline and saved provider records differ")
                expected_calls.append(raw.resolve())
                checks += 1
        checks += 1
    if not set(expected_calls + expected_results).issubset(bindings):
        raise ValueError("Semantic report omits a position or raw-call binding")
    checks += 1
    validation = {"passed": True, "checks": checks, "positions": len(expected_results),
        "calls": len(expected_calls), "source_branches": 16, "trajectories": 32, "paired_comparisons": 16,
        "quote_bindings": quoted, "bound_files": len(bindings), "semantic_report_sha256": sha(report_path),
        "verifier_sha256": sha(Path(__file__)),
        "bound_file_sha256": {Path(os.path.relpath(path, root)).as_posix(): digest for path, digest in sorted(bindings.items())},
        "scope": "File identity, complete scheduled position/call coverage and literal quotations only; semantic interpretations and subjective experience are not certified."}
    if write:
        target = root / "semantic-binding-validation.json"
        if target.exists():
            raise FileExistsError("Do not overwrite a prior binding validation")
        target.write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    result = verify(args.run, write=not args.no_write)
    print(json.dumps({key: result[key] for key in ("passed", "checks", "positions", "calls", "quote_bindings", "bound_files")}, ensure_ascii=False))
