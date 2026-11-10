"""Check semantic-report file/quote bindings and coverage, not interpretations."""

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
    for part in field.split("."):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def verify(root, *, write=True):
    root = Path(root).resolve()
    report_path = root / "semantic-attention-review.json"
    report, manifest, schedule = read(report_path), read(root / "manifest.json"), read(root / "run-order.json")
    if manifest["task_version"] != "companion_attention_v1" or len(schedule) != 48:
        raise ValueError("Expected a complete attention study")
    for key, expected in (("positions", 48), ("source_bindings", 16), ("trajectories", 32), ("paired_comparisons", 16)):
        if len(report[key]) != expected:
            raise ValueError("Incomplete semantic coverage: " + key)
    checks, quoted, bindings, cache = 5, 0, {}, {}

    def inspect(value):
        nonlocal checks, quoted
        if isinstance(value, dict):
            if "path" in value and "sha256" in value:
                relative = value["path"]
                if not isinstance(relative, str) or Path(relative).is_absolute():
                    raise ValueError("Bindings must use relative paths")
                path = (root / relative).resolve()
                if not path.is_relative_to(root.parent) or not path.is_file():
                    raise ValueError("Binding escapes the runs directory or is missing")
                actual = sha(path)
                if actual != value["sha256"]:
                    raise ValueError("Bound file has changed: " + relative)
                if path in bindings and bindings[path] != actual:
                    raise ValueError("Conflicting bindings")
                bindings[path] = actual
                checks += 1
                if "field" in value:
                    if path.suffix != ".json" or not isinstance(value["field"], str) or not value["field"]:
                        raise ValueError("Field bindings require explicit JSON fields")
                    if path not in cache:
                        cache[path] = read(path)
                    field_value = resolve_field(cache[path], value["field"])
                    checks += 1
                    if "quote" in value:
                        quote = value["quote"]
                        if not isinstance(field_value, str) or not isinstance(quote, str) or not quote or quote not in field_value:
                            raise ValueError("Quotation differs from the bound field: " + relative)
                        quoted += 1
                        checks += 1
                elif "quote" in value:
                    raise ValueError("A quotation requires its exact field")
            for item in value.values():
                inspect(item)
        elif isinstance(value, list):
            for item in value:
                inspect(item)

    inspect(report)
    results, raw_calls = [], []
    for slot, position in zip(schedule, report["positions"]):
        relative = f"{slot['scope_key']}/{slot['arm']}/slot-{slot['stage']:03d}/result.json"
        path = root / relative
        if position["result"] != {"path": relative, "sha256": sha(path)}:
            raise ValueError("Position bindings must follow the complete actual schedule")
        row = read(path)
        results.append(path.resolve())
        for attempt in row["attempts"]:
            actual = sorted((path.parent / f"attempt-{attempt['index']:03d}" / "calls").glob("call-*.json"))
            if len(actual) != len(attempt["calls"]):
                raise ValueError("Raw-call coverage differs")
            for saved, inline in zip(actual, attempt["calls"]):
                if read(saved) != inline:
                    raise ValueError("Raw and inline calls differ")
                raw_calls.append(saved.resolve())
                checks += 1
        checks += 1
    if not set(results + raw_calls).issubset(bindings):
        raise ValueError("Report omits a position or raw call")
    checks += 1
    validation = {"passed": True, "checks": checks, "positions": len(results), "calls": len(raw_calls),
        "source_branches": 16, "trajectories": 32, "paired_comparisons": 16, "quote_bindings": quoted,
        "bound_files": len(bindings), "semantic_report_sha256": sha(report_path), "verifier_sha256": sha(Path(__file__)),
        "bound_file_sha256": {Path(os.path.relpath(path, root)).as_posix(): digest for path, digest in sorted(bindings.items())},
        "scope": "File identity, complete schedule and raw-call coverage, and literal quotation matching. These do not certify semantic judgments or subjective experience."}
    if write:
        path = root / "semantic-binding-validation.json"
        if path.exists():
            raise FileExistsError("Do not overwrite an existing binding validation")
        path.write_text(json.dumps(validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    result = verify(args.run, write=not args.no_write)
    print(json.dumps({key: result[key] for key in ("passed", "checks", "positions", "calls", "quote_bindings", "bound_files")}))
