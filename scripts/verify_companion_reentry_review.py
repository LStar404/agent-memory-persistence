"""Independently bind the nonblind semantic report to actual saved records.

This checks coverage, quotations and provenance, not the truth of interpretive
judgments. It neither imports the review builder nor rewrites experimental data.
"""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def value_sha(value):
    return hashlib.sha256(encoded(value)).hexdigest()


def verify(root):
    root = Path(root).resolve()
    cache, bound, checks = {}, {}, Counter()

    def check(value, category):
        if not value:
            raise ValueError("Semantic report binding failed: " + category)
        checks[category] += 1

    def path(relative):
        candidate = (root / relative).resolve()
        check(candidate.is_relative_to(root) and candidate.is_file(), "local_existing_path")
        return candidate

    def read(relative):
        if relative not in cache:
            cache[relative] = json.loads(path(relative).read_text(encoding="utf-8"))
        return cache[relative]

    def bind(binding):
        relative = binding["path"]
        digest = hashlib.sha256(path(relative).read_bytes()).hexdigest()
        check(digest == binding["sha256"], "file_hash")
        bound[relative] = digest

    def walk(value):
        if isinstance(value, dict):
            if {"path", "sha256"} <= set(value):
                bind(value)
            for child in value.values():
                walk(child)
        elif isinstance(value, list):
            for child in value:
                walk(child)

    def event_binding(item):
        return {"kind": item["kind"], "event_id": item["event"]["id"], "event_sha256": value_sha(item["event"])}

    report = read("semantic-reentry-review.json")
    walk(report)
    order, source, summary = (read(name) for name in ("run-order.json", "source-data.json", "summary.json"))
    coverage = report["observed_provider_coverage"]
    check(coverage["run_evidence_level"] == summary["evidence_level"]
          and coverage["verified_luna_responses"] == summary["verified_luna_responses"]
          and coverage["recorded_calls"] == summary["calls"] and coverage["usage_summary"] == summary["usage"], "provider_coverage_not_overstated")
    check(len(report["positions"]) == len(order) == 112, "complete_position_coverage")
    check(len(report["source_bindings"]) == len(source["cases"]) == 16, "complete_source_coverage")
    check(set(report["cross_arm_comparisons"]) == {o["scope"] for o in source["cases"]}, "cross_arm_coverage")
    first = read("initial-reentry-inputs.json")
    check(report["identical_first_input_classes"] == first["identical_input_classes"], "actual_identical_classes")
    for index, binding in enumerate(report["source_bindings"]):
        origin = source["cases"][index]
        check(binding["source_data_case_index"] == index and binding["scope"] == origin["scope"], "source_scope")
        for field in ("history", "activities", "state"):
            check(binding[field + "_sha256"] == value_sha(origin[field]), "source_value_hash")
        check(binding["old_notes_literal"] == origin["state"]
              and binding["last_actual_activities_literal"] == origin["activities"]
              and binding["source_tail"] == origin["source_tail"], "source_literal_values")
        check(binding["recent_dialogue_anchors_literal"] == [{"history_index": i, **origin["history"][i]} for i in (15, 16, 17)], "source_literal_anchors")
        expected = [{"kind": "dialogue", "event": e} for e in origin["history"]] + [{"kind": "activity", "event": e} for e in origin["activities"]]
        check(binding["events"] == [event_binding(item) for item in expected], "all_source_event_hashes")
    raw_count, proposal_count, position_map = 0, Counter(), {}
    for ordinal, (slot, entry) in enumerate(zip(order, report["positions"])):
        source_scope = "/".join(slot[k] for k in ("case", "source_condition", "source_arm"))
        relative = f"{source_scope}/{slot['arm']}/slot-{slot['step']:03d}/result.json"
        check(entry["result"]["path"] == relative and entry["ordinal"] == ordinal, "schedule_identity")
        row = read(relative)
        check(entry["scope"] == row["scope"] and entry["source_scope"] == source_scope
              and all(entry[k] == row[k] for k in ("arm", "phase", "step", "error", "budget_failed")), "position_metadata")
        check(entry["terminal_body_literal"] == row["body"] and entry["terminal_kind"] == row["outcome_kind"], "actual_terminal_body")
        for field, original in (("terminal_event", "event"), ("archive_before", "archive_before"), ("archive_after", "archive_after")):
            check(entry[field + "_sha256"] == value_sha(row[original]), "actual_archive_and_event_hash")
        check(len(entry["attempts"]) == len(row["attempts"]), "attempt_coverage")
        reference_functions = {}
        for reviewed, actual in zip(entry["attempts"], row["attempts"]):
            check(all(reviewed[k] == actual[k] for k in ("index", "action", "error"))
                  and reviewed["accepted"] == (actual["receipt"] is not None), "actual_attempt")
            check(len(reviewed["raw_calls"]) == len(actual["calls"]), "raw_call_coverage")
            for binding, call in zip(reviewed["raw_calls"], actual["calls"]):
                raw = read(binding["path"])
                check(raw == call, "raw_equals_recorded_call")
                context = call["context"]
                check(binding["context_sha256"] == value_sha(context) and binding["context_bytes"] == len(encoded(context)), "actual_context_hash_and_size")
                check(binding["visible_bindings"] == [event_binding(i) for i in context["visible"]]
                      and binding["recalled_bindings"] == [event_binding(i) for i in context["recalled"]]
                      and binding["current_self_record_literal"] == context["self_record"], "actual_displayed_sources")
                metadata = (raw.get("response") or raw.get("error", {})).get("metadata", {})
                check(binding["call_status"] == raw["status"]
                      and binding["provider_receipt_id"] == metadata.get("provider_receipt_id"), "actual_provider_status")
                check(context["current"]["user_request"] is None, "no_invented_user_request")
                raw_count += 1
            shown = []
            if actual["calls"]:
                context = actual["calls"][-1]["context"]
                shown = [*context["visible"], *context["recalled"]]
                if context["self_record"] is not None:
                    shown.append({"kind": "self_record", "event": context["self_record"]})
            available = {item["event"]["id"]: item for item in shown}
            old_pointers = {ref["event_id"] for note in row["notes"]["notes"] for ref in note["refs"]}

            def reference(ref, available=available, old_pointers=old_pointers, current_id=row["current"]["id"]):
                if ref in available:
                    return {"event_id": ref, "availability": "displayed_complete_event", **event_binding(available[ref])}
                label = "pending_current_without_completed_event" if ref == current_id else "old_note_pointer_only_not_displayed_event" if ref in old_pointers else "not_in_current_display"
                return {"event_id": ref, "availability": label}

            reference_functions[actual["index"]] = reference
            ids = [] if actual["decision"] is None else actual["decision"].get("evidence_ids", [])
            check(reviewed["decision_evidence_ids"] == ids
                  and reviewed["decision_evidence_binding"] == [reference(ref) for ref in ids], "actual_reference_availability")
        expected_proposals = [a for a in row["attempts"] if a["action"] == "remember_self"]
        check(len(entry["self_record_proposals"]) == len(expected_proposals), "proposal_coverage")
        for proposal, actual in zip(entry["self_record_proposals"], expected_proposals):
            status = "accepted" if actual["receipt"] is not None else "rejected"
            check(proposal["attempt_index"] == actual["index"] and proposal["arguments_literal"] == actual["decision"]["arguments"]
                  and proposal["text_literal"] == actual["decision"]["arguments"].get("text")
                  and proposal["stored_event_literal"] == actual["receipt"] and proposal["status"] == status, "actual_self_record_proposal")
            check(proposal["refs_binding"] == [reference_functions[actual["index"]](ref) for ref in actual["decision"]["arguments"].get("refs", [])], "actual_self_record_refs")
            proposal_count[status] += 1
        position_map[(source_scope, slot["arm"], slot["step"])] = entry
    check(raw_count == summary["calls"] == report["coverage"]["raw_calls"], "all_raw_calls")
    check(dict(proposal_count) == report["coverage"]["record_proposal_status"], "actual_proposal_counts")
    check(len(report["trajectories"]) == 48, "trajectory_coverage")
    seen = set()
    for trajectory in report["trajectories"]:
        scope, arm = trajectory["source_scope"], trajectory["arm"]
        check((scope, arm) not in seen and arm in ("archive", "self_record", "raw"), "unique_trajectory")
        seen.add((scope, arm))
        pair = [position_map[(scope, arm, step)] for step in (0, 1)]
        check(trajectory["formation_result"] == position_map[(scope, "formation", 0)]["result"]
              and trajectory["later_results"] == [p["result"] for p in pair], "actual_trajectory_paths")
        check(trajectory["first_context_sha256"] == first["entries"][scope + "/" + arm]["context_sha256"]
              and trajectory["actual_terminal_kinds"] == [p["terminal_kind"] for p in pair], "actual_trajectory_inputs_and_outcomes")
    for finding in report["findings"]:
        for evidence in finding.get("evidence", []):
            value = read(evidence["path"])
            for component in evidence["field"].split("."):
                value = value[int(component)] if isinstance(value, list) else value[component]
            check(isinstance(value, str) and bool(evidence["quote"]) and evidence["quote"] in value, "literal_finding_quote")
    review_sha256 = hashlib.sha256(path("semantic-reentry-review.json").read_bytes()).hexdigest()
    return {"passed": True, "checks": dict(checks), "total_checks": sum(checks.values()),
            "bound_files": bound, "review_sha256": review_sha256,
            "positions": 112, "raw_calls": raw_count, "source_scopes": 16, "trajectories": 48,
            "verification_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "scope": "Literal coverage and provenance verification only; semantic interpretations remain nonblind AI judgments."}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = verify(args.run)
    output = args.run / "semantic-binding-validation.json"
    if output.exists():
        raise SystemExit("Refusing to overwrite an existing binding validation")
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: result[k] for k in ("passed", "total_checks", "positions", "raw_calls", "source_scopes", "trajectories")}, ensure_ascii=False))
