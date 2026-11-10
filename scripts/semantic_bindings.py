"""Reusable read-only checks for report bindings; no semantic grading."""

import hashlib
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def field(value, pointer):
    for part in pointer.split("."):
        value = value[int(part)] if isinstance(value, list) else value[part]
    return value


def inspect_bindings(root, report):
    root = Path(root).resolve()
    files, cached = {}, {}
    counts = {"checks": 0, "quotes": 0}

    def inspect(value):
        if isinstance(value, dict):
            if "path" in value and "sha256" in value:
                relative = value["path"]
                if not isinstance(relative, str) or Path(relative).is_absolute():
                    raise ValueError("File bindings require relative paths")
                path = (root / relative).resolve()
                if not path.is_relative_to(root.parent) or not path.is_file():
                    raise ValueError("A bound file is missing or escapes the runs directory")
                digest = sha(path)
                if digest != value["sha256"] or (path in files and files[path] != digest):
                    raise ValueError("A bound file hash differs: " + relative)
                files[path] = digest
                counts["checks"] += 1
                if "field" in value:
                    if path.suffix != ".json" or not isinstance(value["field"], str) or not value["field"]:
                        raise ValueError("A field binding requires an explicit JSON pointer")
                    if path not in cached:
                        cached[path] = read(path)
                    actual = field(cached[path], value["field"])
                    counts["checks"] += 1
                    if "quote" in value:
                        quote = value["quote"]
                        if not isinstance(actual, str) or not isinstance(quote, str) or not quote or quote not in actual:
                            raise ValueError("A quotation differs from its bound field: " + relative)
                        counts["checks"] += 1
                        counts["quotes"] += 1
                elif "quote" in value:
                    raise ValueError("Quotations need their exact field")
            for item in value.values():
                inspect(item)
        elif isinstance(value, list):
            for item in value:
                inspect(item)

    inspect(report)
    return files, counts


def inspect_positions(root, positions, expected_paths, bindings):
    root = Path(root).resolve()
    if len(positions) != len(expected_paths):
        raise ValueError("Incomplete position coverage")
    expected_files, raw_calls, checks = [], [], 1
    for position, relative in zip(positions, expected_paths):
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or position["result"] != {"path": relative, "sha256": sha(path)}:
            raise ValueError("Position bindings differ from the complete scheduled order")
        row = read(path)
        calls = sorted(path.parent.glob("**/call-*.json"))
        if len(calls) != len(row["calls"]):
            raise ValueError("Raw-call count differs from its position")
        for saved, inline in zip(calls, row["calls"]):
            if read(saved) != inline:
                raise ValueError("Inline and saved calls differ")
            raw_calls.append(saved.resolve())
            checks += 1
        expected_files.append(path)
        checks += 1
    if not set(expected_files + raw_calls).issubset(bindings):
        raise ValueError("The report omits a position or raw-call binding")
    return {"checks": checks + 1, "positions": len(expected_files), "calls": len(raw_calls)}
