"""Read-only coverage and evidence checks for the typesetting semantic review.

This verifies files, fields and literal quotations, not semantic judgments or
the reviewer's declared reading order. It does not call a model or modify runs
unless the caller explicitly requests a new validation artifact.
"""

import argparse
import json
import os
from pathlib import Path
from semantic_bindings import inspect_bindings, inspect_positions, read, sha


def verify(root, *, write=True):
    root = Path(root).resolve()
    report_path = root / "semantic-typesetting-review.json"
    report, manifest, schedule = read(report_path), read(root / "manifest.json"), read(root / "run-order.json")
    if manifest["task_version"] != "companion_typesetting_v1" or len(schedule) != 24:
        raise ValueError("A complete 24-position typesetting study is required")
    for key, count in (("source_bindings", 4), ("revisits", 16), ("comparisons", 4), ("matched_pairs", 8), ("repeat_groups", 8)):
        if len(report[key]) != count:
            raise ValueError("Incomplete semantic coverage: " + key)
    bindings, counts = inspect_bindings(root, report)
    coverage = inspect_positions(root, report["positions"], [slot["result_path"] for slot in schedule], bindings)
    keys = [(slot["case_id"], slot["arm"], slot["repeat"]) for slot in schedule if slot["phase"] == "later"]
    if [(item["case_id"], item["arm"], item["repeat"]) for item in report["revisits"]] != keys:
        raise ValueError("Independent revisit assignment or ordering differs")
    cases = ["c01", "c02", "c03", "c04"]
    if any([item["case_id"] for item in report[key]] != cases for key in ("source_bindings", "comparisons")):
        raise ValueError("All four actual formation origins must be retained")
    if {(item["case_id"], item["repeat"]) for item in report["matched_pairs"]} != {(cid, repeat) for cid in cases for repeat in range(2)}:
        raise ValueError("Incomplete paired process/artifact comparison")
    if {(item["case_id"], item["arm"]) for item in report["repeat_groups"]} != {(cid, arm) for cid in cases for arm in ("process", "artifact")}:
        raise ValueError("Independent repeats are missing or collapsed")
    early_path = root / "early-observation.json"
    if early_path.resolve() not in bindings:
        raise ValueError("The final report must bind the unchanged early observations")
    early = read(early_path)
    if len(early["cases"]) != 4 or len(early["positions"]) != 8 or early["later_outputs_read_before_coding"] is not False:
        raise ValueError("The declared early-observation scope differs")
    early_files, early_counts = inspect_bindings(root, early)
    permitted = {root / "cases.json", root / "protocol-snapshot.md"}
    shared_paths = []
    for cid in cases:
        for step in range(2):
            path = root / f"{cid}/shared/slot-{step:03d}/result.json"
            shared_paths.append(path.relative_to(root).as_posix())
            permitted.add(path)
            permitted.update(path.parent.glob("**/call-*.json"))
    if not set(early_files).issubset(permitted):
        raise ValueError("Early observations cite content outside the shared-only scope")
    early_coverage = inspect_positions(root, early["positions"], shared_paths, early_files)
    bindings.update(early_files)
    result = {"passed": True, "checks": 12 + counts["checks"] + coverage["checks"] + early_counts["checks"] + early_coverage["checks"],
        "positions": coverage["positions"], "calls": coverage["calls"], "source_branches": 4,
        "independent_revisits": 16, "comparisons": 4, "matched_pairs": 8, "repeat_groups": 8,
        "quote_bindings": counts["quotes"] + early_counts["quotes"], "bound_files": len(bindings),
        "semantic_report_sha256": sha(report_path), "early_observation_sha256": sha(early_path),
        "verifier_sha256": sha(Path(__file__)), "binding_library_sha256": sha(Path(__file__).with_name("semantic_bindings.py")),
        "bound_file_sha256": {Path(os.path.relpath(path, root)).as_posix(): digest for path, digest in sorted(bindings.items())},
        "scope": "Exact file/field/quote identity, all positions/calls and independent-repeat coverage. Reading-order declarations, semantic interpretations and subjective experience are not mechanically certified."}
    if write:
        target = root / "semantic-binding-validation.json"
        if target.exists():
            raise FileExistsError("Do not overwrite an existing binding validation")
        with target.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    outcome = verify(args.run, write=not args.no_write)
    print(json.dumps({key: outcome[key] for key in ("passed", "checks", "positions", "calls", "quote_bindings", "bound_files")}))
