"""Verify complete encounter-review coverage and literal evidence bindings."""

import argparse
import json
import os
from pathlib import Path
from semantic_bindings import inspect_bindings, inspect_positions, read, sha


def verify(root, *, write=True):
    root = Path(root).resolve()
    report_path = root / "semantic-encounter-review.json"
    report, manifest, schedule = read(report_path), read(root / "manifest.json"), read(root / "run-order.json")
    if manifest["task_version"] != "companion_encounter_v1" or len(schedule) != 36:
        raise ValueError("A complete natural-encounter study is required")
    for key, count in (("source_bindings", 4), ("trajectories", 12), ("comparisons", 4)):
        if len(report[key]) != count:
            raise ValueError("Incomplete semantic coverage: " + key)
    bindings, counts = inspect_bindings(root, report)
    coverage = inspect_positions(root, report["positions"], [slot["result_path"] for slot in schedule], bindings)
    early_path = root / "early-observation.json"
    if early_path.resolve() not in bindings:
        raise ValueError("The final report must bind the frozen early observations")
    early = read(early_path)
    if len(early["cases"]) != 4 or early["later_outputs_read_before_coding"] is not False:
        raise ValueError("Early observation coverage or declared reading order differs")
    early_files, early_counts = inspect_bindings(root, early)
    permitted = {root / "cases.json"}
    for slot in schedule:
        if slot["phase"] == "shared":
            path = root / slot["result_path"]
            permitted.add(path)
            permitted.update(path.parent.glob("**/call-*.json"))
    if not set(early_files).issubset(permitted):
        raise ValueError("Early observation cites files outside its declared shared-only scope")
    bindings.update(early_files)
    result = {"passed": True, "checks": 6 + counts["checks"] + coverage["checks"] + early_counts["checks"],
        "positions": coverage["positions"], "calls": coverage["calls"], "source_branches": 4,
        "trajectories": 12, "comparisons": 4, "quote_bindings": counts["quotes"] + early_counts["quotes"],
        "bound_files": len(bindings), "semantic_report_sha256": sha(report_path), "early_observation_sha256": sha(early_path),
        "verifier_sha256": sha(Path(__file__)), "binding_library_sha256": sha(Path(__file__).with_name("semantic_bindings.py")),
        "bound_file_sha256": {Path(os.path.relpath(path, root)).as_posix(): digest for path, digest in sorted(bindings.items())},
        "scope": "File identity, complete position/call coverage, quote matching and early-observation citation scope. Reading-order declaration and semantic interpretations are not mechanically proved; no subjective-experience certification."}
    if write:
        target = root / "semantic-binding-validation.json"
        if target.exists():
            raise FileExistsError("Do not overwrite an existing binding validation")
        target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    result = verify(args.run, write=not args.no_write)
    print(json.dumps({key: result[key] for key in ("passed", "checks", "positions", "calls", "quote_bindings", "bound_files")}))
