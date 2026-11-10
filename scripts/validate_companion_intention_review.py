"""Read-only binding and derived-count checks; no semantic or feeling oracle."""

from collections import Counter
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path

from semantic_bindings import inspect_positions, read, sha


def pointer(value, field):
    if not isinstance(field, str) or not field.startswith("/"):
        raise ValueError("This report uses explicit JSON Pointer fields")
    for token in field[1:].split("/"):
        token = token.replace("~1", "/").replace("~0", "~")
        value = value[int(token)] if isinstance(value, list) else value[token]
    return value


def validate(root, report=None):
    root = Path(root).resolve()
    report = read(root / "semantic-intention-review.json") if report is None else report
    files, binding_counts, derived = {}, Counter(), 0

    def check(ok, label):
        nonlocal derived
        if not ok:
            raise ValueError(label)
        derived += 1

    def walk(value):
        if isinstance(value, dict):
            if "path" in value and "sha256" in value:
                relative = value["path"]
                if not isinstance(relative, str) or Path(relative).is_absolute():
                    raise ValueError("Bindings require relative paths")
                path = (root / relative).resolve()
                if not path.is_relative_to(root) or not path.is_file() or sha(path) != value["sha256"]:
                    raise ValueError("File binding differs")
                files[path] = value["sha256"]
                binding_counts["file_bindings"] += 1
                if "field" in value:
                    actual = pointer(read(path), value["field"])
                    binding_counts["field_bindings"] += 1
                    if "quote" in value:
                        if not isinstance(actual, str) or not isinstance(value["quote"], str) or not value["quote"] or value["quote"] not in actual:
                            raise ValueError("Quote differs from its exact field")
                        binding_counts["quote_bindings"] += 1
                elif "quote" in value:
                    raise ValueError("Quote lacks its field")
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)
    walk(report)
    schedule = read(root / "run-order.json")
    coverage = inspect_positions(root, report["positions"], [s["result_path"] for s in schedule], files)
    rows = [read(root / s["result_path"]) for s in schedule]
    citation_counts = Counter()
    for position, row in zip(report["positions"], rows):
        check(all(position[key] == row[key] for key in ("origin", "phase", "stage", "arm", "scope", "change", "terminal", "error")), "Position identity differs")
        check(position["host_change"] == row["environment_event"]["source"], "Host change is not model action")
        initial, final = row["initial_export"]["export"], row["final_export"]["export"]
        check(position["exports"] == {"initial": initial, "final": final, "changed_during_model_actions": initial != final}, "Export summary differs")
        check(len(position["attempts"]) == len(row["attempts"]), "Attempt coverage differs")
        for saved, actual in zip(position["attempts"], row["attempts"]):
            decision, receipt = actual["decision"], actual["receipt"]
            check(saved["proposal"] == decision and saved["index"] == actual["index"] and saved["error"] == actual["error"], "Proposal differs")
            check(saved["receipt_kind"] == receipt["kind"] and saved["receipt_error"] == receipt.get("error") and saved["recorded_event_id"] == receipt.get("event", {}).get("id"), "Receipt differs")
            check(saved["installed"] == (receipt["kind"] in ("expression_recorded", "action_applied")), "Installed proposal label differs")
            if "action_result" in saved:
                check(saved["action_result"] == receipt.get("result"), "Action result differs")
            events = actual["context"]["events"]
            outer = {event["id"] for event in events}
            inner = {event["source"]["id"]: event["id"] for event in events if event["kind"] == "source"}
            check(saved["actually_visible_event_ids"] == [event["id"] for event in events], "Actual exposure differs")
            check(saved["semantic_refs"] == decision.get("arguments", {}).get("refs", []), "Semantic refs differ")
            citations = []
            for ref in decision.get("evidence_ids", []):
                category = "visible_outer_event_id" if ref in outer else "visible_inner_source_id_not_outer_event_id" if ref in inner else "not_visible"
                citations.append({"id": ref, "category": category, "outer_event_id": ref if ref in outer else inner.get(ref)})
                citation_counts[category] += 1
            check(saved["diagnostic_citations"] == citations, "Diagnostic ref classification differs")
            check(len(saved["calls"]) == len(actual["calls"]), "Call bindings differ")
            for bound, call in zip(saved["calls"], actual["calls"]):
                response = call["response"]
                metadata = response["metadata"]
                check(read(root / bound["path"]) == call and bound["model"] == response["model"] and bound["usage"] == response["usage"], "Actual call projection differs")
                check(all(bound[key] == metadata[key] for key in ("reasoning_effort", "submission_contract", "provider_receipt_verified")), "Actual provider metadata differs")

    def counts(selected):
        result = Counter()
        for row in selected:
            result.update({"positions": 1, "model_calls": len(row["calls"]), "terminal_" + row["terminal"]: 1})
            for attempt in row["attempts"]:
                kind, tool = attempt["receipt"]["kind"], attempt["decision"].get("tool")
                if kind in ("action_applied", "expression_recorded"):
                    result["accepted_" + tool] += 1
                elif kind in ("action_rejected", "expression_rejected"):
                    result["rejected_" + tool] += 1
                elif kind == "end_activity":
                    result["end_activity_calls"] += 1
        return dict(result)
    values = report["derived_counts"]
    check(values["all"] == counts(rows), "Overall counts differ")
    for phase in ("formation", "later"):
        check(values["by_phase"][phase] == counts([r for r in rows if r["phase"] == phase]), "Phase counts differ")
    for arm in ("linked", "chronological"):
        check(values["later_by_arm"][arm] == counts([r for r in rows if r["arm"] == arm]), "Arm counts differ")
    check(values["diagnostic_evidence_ids_by_actual_visibility"] == dict(citation_counts), "Diagnostic totals differ")
    check(all(values[key] == 0 for key in ("formal_intention_revisions", "successful_arrange", "recall", "formal_intention_status_changes")), "Unexpected zero-count claims")
    checkpoints, early, forks = (read(root / name) for name in ("checkpoints.json", "checkpoint-observation.json", "first-fork-comparison.json"))
    check(len(report["origins"]) == 4 and {o["origin"] for o in report["origins"]} == set(checkpoints), "Origin coverage differs")
    for item in report["origins"]:
        key = item["origin"]
        state, original = checkpoints[key]["state"], early["origins"][key]
        check(item["frozen_pre_branch_interpretation"] == original["interpretation"] and item["frozen_pre_branch_nulls"] == original["nulls"] and item["frozen_relevance"] == original["relevance"], "Early interpretation was changed")
        check(item["formal_intention_event_ids"] == [e["id"] for e in state["memory"]["events"] if e["kind"] == "intention"], "Intention coverage differs")
        check(item["nonempty_cards"] == sum(bool(c["text"]) for c in state["cards"].values()) and item["first_fork_order_equal"] == forks[key]["order_equal"] and item["first_fork_same_fields"] == forks[key]["same_event_fields"], "Null/treatment coverage differs")
    check(len(report["trajectories"]) == 8 and len({(t["origin"], t["arm"]) for t in report["trajectories"]}) == 8, "Trajectory coverage differs")
    for item in report["trajectories"]:
        selected = sorted([r for r in rows if r["origin"] == item["origin"] and r["arm"] == item["arm"]], key=lambda r: r["stage"])
        check([b["path"] for b in item["positions"]] == [r["result_path"] for r in selected], "Continuous trajectory differs")
        expected = Counter(positions=len(selected), calls=sum(len(r["calls"]) for r in selected))
        for row in selected:
            expected["terminal_" + row["terminal"]] += 1
            for a in row["attempts"]:
                expected[a["receipt"]["kind"] + ":" + a["decision"]["tool"]] += 1
        check(item["actual_counts"] == dict(expected), "Trajectory action counts differ")
        final = selected[-1]["state_after"]
        check(item["final_card_revisions"] == {k:v["revision"] for k,v in final["cards"].items()} and item["final_order"] == final["order"] and item["final_copy_serial"] == final["copy_serial"], "Final trajectory state differs")
        old = [e for e in checkpoints[item["origin"]]["state"]["memory"]["events"] if e["kind"] == "intention"]
        new = [e for e in final["memory"]["events"] if e["kind"] == "intention"]
        check(item["formal_intention_records_unchanged"] == (old == new), "Intention persistence claim differs")
    return {"schema": "intention_semantic_binding_and_derived_validation_v1", "passed": True,
            "report_sha256": sha(root / "semantic-intention-review.json"), "file_field_quote_counts": dict(binding_counts),
            "bound_files": len(files), "position_coverage": coverage, "derived_checks": derived,
            "verifier_sha256": sha(Path(__file__)), "limits": "Exact fields, quotes and derived observations only; no semantic truth, internal causality or subjective-feeling certification."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("run")
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    result = validate(args.run)
    original = read(Path(args.run) / "semantic-intention-review.json")
    rejected = []
    for kind in ("hash", "quote", "coverage"):
        changed = deepcopy(original)
        if kind == "hash":
            changed["anchors"][0]["sha256"] = "0" * 64
        elif kind == "quote":
            changed["positions"][0]["semantic_bindings"][0]["quote"] = "This was never the quoted source."
        else:
            changed["positions"].pop()
        try:
            validate(args.run, changed)
        except ValueError:
            rejected.append(kind)
        else:
            raise AssertionError("Failed to reject in-memory " + kind + " tamper")
    result["in_memory_tamper_rejections"] = rejected
    if not args.no_write:
        with (Path(args.run) / "semantic-binding-validation.json").open("x", encoding="utf-8", newline="\n") as handle:
            json.dump(result, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    print(json.dumps(result, ensure_ascii=False))
