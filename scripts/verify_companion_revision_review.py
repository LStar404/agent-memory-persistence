"""Verify revision-review coverage and literal bindings without semantic scoring."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from semantic_bindings import inspect_bindings, inspect_positions, read, sha


CASES = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")


def contexts(root, positions):
    checks = 0
    for position in positions:
        path = root / position["result"]["path"]
        actual = sorted(path.parent.glob("**/call-*.json"))
        given = position["raw_calls"]
        if len(given) != len(actual):
            raise ValueError("Per-position raw-call coverage differs")
        for item, raw in zip(given, actual):
            relative = raw.relative_to(root).as_posix()
            context = read(raw)["context"]
            encoded = json.dumps(context, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
            if (item["raw"] != {"path": relative, "sha256": sha(raw)}
                    or item["context"] != {"path": relative, "sha256": sha(raw), "field": "context"}
                    or item["context_sha256"] != hashlib.sha256(encoded.encode("utf-8")).hexdigest()):
                raise ValueError("A context binding or digest differs")
            checks += 3
    return checks


def verify(root, *, write=True):
    root = Path(root).resolve()
    report_path, early_path = root / "semantic-revision-review.json", root / "early-observation.json"
    report, early = read(report_path), read(early_path)
    schedule, manifest = read(root / "run-order.json"), read(root / "manifest.json")
    if manifest["task_version"] != "companion_revision_v1" or len(schedule) != 32:
        raise ValueError("A complete 32-position revision run is required")
    for key, count in (("source_bindings", 4), ("revisits", 16), ("comparisons", 4), ("matched_pairs", 8), ("repeat_groups", 8)):
        if len(report[key]) != count:
            raise ValueError("Incomplete semantic coverage: " + key)
    bindings, counts = inspect_bindings(root, report)
    coverage = inspect_positions(root, report["positions"], [slot["result_path"] for slot in schedule], bindings)
    context_checks = contexts(root, report["positions"])
    keys = [(slot["case_id"], slot["arm"], slot["repeat"]) for slot in schedule if slot["phase"] == "later"]
    if [(item["case_id"], item["arm"], item["repeat"]) for item in report["revisits"]] != keys:
        raise ValueError("Independent revisit assignment or ordering differs")
    if any([item["case_id"] for item in report[key]] != list(CASES) for key in ("source_bindings", "comparisons")):
        raise ValueError("All four origins must be retained")
    if {(item["case_id"], item["repeat"]) for item in report["matched_pairs"]} != {(cid, repeat) for cid in CASES for repeat in range(2)}:
        raise ValueError("A paired comparison is missing")
    if {(item["case_id"], item["arm"]) for item in report["repeat_groups"]} != {(cid, arm) for cid in CASES for arm in ("replace", "patch")}:
        raise ValueError("Independent repeats are missing or collapsed")
    if early_path not in bindings or early.get("later_outputs_read_before_coding") is not False or len(early["cases"]) != 4:
        raise ValueError("The unchanged early observations and reading declaration must be bound")
    early_files, early_counts = inspect_bindings(root, early)
    early_slots = [slot["result_path"] for slot in schedule if slot["phase"] != "later"]
    early_coverage = inspect_positions(root, early["positions"], early_slots, early_files)
    context_checks += contexts(root, early["positions"])
    permitted = {root / "cases.json", root / "protocol-snapshot.md", root.parent / "revision-preflight-v1/source-appraisal-observation.json"}
    for relative in early_slots:
        path = root / relative
        permitted.add(path)
        permitted.update(path.parent.glob("**/call-*.json"))
    if not set(early_files).issubset(permitted):
        raise ValueError("Early report bindings escape the declared pre-later scope")
    bindings.update(early_files)
    result = {"passed": True, "checks": 14 + context_checks + counts["checks"] + coverage["checks"] + early_counts["checks"] + early_coverage["checks"],
              "positions": 32, "calls": coverage["calls"], "source_branches": 4, "early_positions": 16,
              "independent_revisits": 16, "comparisons": 4, "matched_pairs": 8, "repeat_groups": 8,
              "quote_bindings": counts["quotes"] + early_counts["quotes"], "bound_files": len(bindings),
              "semantic_report_sha256": sha(report_path), "early_observation_sha256": sha(early_path),
              "verifier_sha256": sha(Path(__file__)), "binding_library_sha256": sha(Path(__file__).with_name("semantic_bindings.py")),
              "bound_file_sha256": {Path(os.path.relpath(path, root)).as_posix(): value for path, value in sorted(bindings.items())},
              "scope": "Files, contexts, literal quotations and complete assignment/repeat coverage only; reading chronology, semantic interpretation and subjective experience are not mechanically certified."}
    if write:
        with (root / "semantic-binding-validation.json").open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    result = verify(args.run, write=not args.no_write)
    print(json.dumps({key: result[key] for key in ("passed", "checks", "positions", "calls", "quote_bindings", "bound_files")}))
