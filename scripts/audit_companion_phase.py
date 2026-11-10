"""Independently audit the eight-slot visible-phase replay, without model calls.

This checks archived fields and frozen-file integrity. The provider stream was
not retained, so assistant role, terminal origin and omission of reasoning are
transport attestations, not independently reconstructed provider evidence.
"""

from collections import Counter
import argparse
import hashlib
import json
from pathlib import Path
import random


FORMATS = ("linked", "attributed")
EMPTY = {"revision": 0, "notes": []}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def text_sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def file_hashes(root):
    return {path.relative_to(root).as_posix(): sha(path) for path in root.rglob("*") if path.is_file()}


def child(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("An archived relative path escapes its run directory")
    return path


def payload(call):
    return call.get("response") or call.get("error", {})


def normalize(value):
    """Independent decision-envelope parser; no evaluator/model parser import."""
    if not isinstance(value, dict) or set(value) - {"kind", "tool", "arguments", "answer", "evidence_ids"}:
        return None
    kind, tool = value.get("kind"), value.get("tool", "")
    args, answer, refs = value.get("arguments", {}), value.get("answer", ""), value.get("evidence_ids", [])
    if (kind not in ("tool", "final") or not isinstance(tool, str) or not isinstance(args, dict)
            or not isinstance(answer, str) or not isinstance(refs, list)
            or any(not isinstance(ref, str) or not ref for ref in refs)):
        return None
    if kind == "tool" and not tool.strip():
        return None
    if kind == "final" and (tool or args or not answer.strip()):
        return None
    result = {"kind": kind, "tool": tool, "arguments": args, "answer": answer, "evidence_ids": refs}
    try:
        encoded(result)
    except (TypeError, ValueError):
        return None
    return result


def decode(text):
    try:
        value = json.loads(text)
        if not isinstance(value, dict) or "arguments" in value or not isinstance(value.get("arguments_json"), str):
            return None
        value["arguments"] = json.loads(value.pop("arguments_json"))
        return normalize(value)
    except (TypeError, ValueError):
        return None


def valid_notes(notes, fmt, history):
    if not isinstance(notes, list) or len(notes) > 6:
        return False
    events, keys = {event["id"]: event for event in history}, set()
    for note in notes:
        fields = {"key", "text", "source_ids"} if fmt == "linked" else {"key", "text", "owner", "refs"}
        if (not isinstance(note, dict) or set(note) != fields
                or not isinstance(note["key"], str) or not note["key"].strip() or note["key"] in keys
                or not isinstance(note["text"], str) or not note["text"].strip()):
            return False
        keys.add(note["key"])
        if fmt == "linked":
            refs = note["source_ids"]
            if (not isinstance(refs, list) or not refs
                    or any(not isinstance(ref, str) or not ref.strip() or ref not in events for ref in refs)
                    or len(refs) != len(set(refs))):
                return False
        else:
            owner, refs = note["owner"], note["refs"]
            if not isinstance(owner, str) or owner not in ("user", "assistant", "inference") or not isinstance(refs, list) or not refs:
                return False
            for ref in refs:
                if not isinstance(ref, dict) or set(ref) != {"event_id", "role", "quote"}:
                    return False
                event, role, quote = ref["event_id"], ref["role"], ref["quote"]
                if (not isinstance(event, str) or event not in events or role not in ("user", "assistant")
                        or not isinstance(quote, str) or not quote.strip()
                        or (owner != "inference" and role != owner)):
                    return False
                actual = events[event][role]
                if not isinstance(actual, str) or quote not in actual:
                    return False
    return True


def review(decision, source):
    if not decision or decision["kind"] != "tool" or decision["tool"] != "review_notes":
        return None
    top, raw = decision["evidence_ids"], decision["arguments"]
    if any(not ref.strip() for ref in top):
        return None
    if "evidence_ids" in raw:
        duplicate = raw["evidence_ids"]
        if (not isinstance(duplicate, list) or any(not isinstance(ref, str) or not ref.strip() for ref in duplicate)
                or set(duplicate) != set(top)):
            return None
        raw = {key: value for key, value in raw.items() if key != "evidence_ids"}
    before, fmt, history = source["before"], source["format"], source["history"]
    if (set(raw) != {"base_revision", "operation", "notes"} or type(raw["base_revision"]) is not int
            or raw["base_revision"] != before["revision"] or raw["operation"] not in ("keep", "replace")
            or not valid_notes(raw["notes"], fmt, history)):
        return None
    if raw["operation"] == "keep" and raw["notes"] != before["notes"]:
        return None
    refs = ({ref for note in raw["notes"] for ref in note["source_ids"]} if fmt == "linked"
            else {ref["event_id"] for note in raw["notes"] for ref in note["refs"]})
    return raw if not top or set(top) == refs else None


def candidate(message, source):
    decision = decode(message["text"])
    args = review(decision, source)
    result = {"phase": message["phase"], "valid_review_proposal": args is not None}
    if decision is not None:
        result["decision_kind"] = decision["kind"]
    if args is not None:
        result["proposed_operation"] = args["operation"]
    return result


def provider_verified(call):
    response, meta = call.get("response"), payload(call).get("metadata") or {}
    return (meta.get("model_identity_verified") is True and meta.get("provider_receipt_verified") is True
            and meta.get("reasoning_effort") == "low" and meta.get("billing_transport") == "chatgpt_plan_oauth"
            and meta.get("model_identity_basis") == "OpenAI Responses SSE model field"
            and meta.get("context_sha256") == text_sha(encoded(call["context"]))
            and isinstance(meta.get("provider_receipt_id"), str) and bool(meta["provider_receipt_id"].strip())
            and (response is None or response.get("model") == "gpt-5.6-luna"))


def usage_counts(calls):
    reported = scripted = partial = unknown = 0
    totals = {"input_tokens": 0, "output_tokens": 0}
    for call in calls:
        usage = payload(call).get("usage") or {}
        if usage.get("source") == "scripted":
            scripted += 1
        elif usage.get("source") == "reported":
            known = [type(usage.get(key)) is int and usage[key] >= 0 for key in totals]
            for key, valid in zip(totals, known):
                if valid:
                    totals[key] += usage[key]
            reported += int(all(known))
            partial += int(any(known) and not all(known))
            unknown += int(not all(known))
        else:
            unknown += 1
    complete = bool(calls) and reported == len(calls)
    return {"model_calls": len(calls), "reported_calls": reported, "scripted_calls": scripted,
            "partially_reported_calls": partial, "unknown_usage_calls": unknown,
            "reported_input_tokens_subtotal": totals["input_tokens"], "reported_output_tokens_subtotal": totals["output_tokens"],
            "total_input_tokens": totals["input_tokens"] if complete else None,
            "total_output_tokens": totals["output_tokens"] if complete else None}


def audit(root, *, source_dir=None, write_report=True):
    root = Path(root).resolve()
    manifest, sources = read(root / "manifest.json"), read(root / "sources.json")
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    source_root = Path(source_dir).resolve() if source_dir is not None else root.parent / manifest["source_run"]
    source_hashes_before = file_hashes(source_root)
    source_manifest, source_data = read(source_root / "manifest.json"), read(source_root / "source-data.json")
    mechanism, budget = manifest.get("model") == "scripted", manifest["context_bytes"]
    checks, failures = Counter(), []

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    check(manifest.get("task_version") == "companion_visible_phase_v1"
          and manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and manifest.get("planned_sessions") == 8 and type(budget) is int and budget > 0
          and type(manifest.get("requested_output_tokens")) is int and manifest["requested_output_tokens"] > 0
          and manifest.get("output_limit_enforced_by_plan_transport") is False,
          "design_and_model", "Eight fixed initial slots; exact Luna low or explicit mechanism fixture")
    check(sha(root / "sources.json") == manifest.get("sources_sha256"), "sources_digest", "Pre-dispatch imported sources")
    protocol = root / "protocol-snapshot.md"
    check(protocol.is_file() and sha(protocol) == manifest.get("protocol_sha256"), "frozen_protocol", "Frozen protocol bytes")
    artifacts = manifest.get("artifact_sha256", {})
    check(bool(artifacts), "frozen_code", "Code snapshot is present")
    for relative, digest in artifacts.items():
        path = child(root / "source_snapshot", relative)
        check(path.is_file() and sha(path) == digest, "frozen_code", relative)
    for name, digest in manifest.get("source_sha256", {}).items():
        check(artifacts.get(f"src/experience_loops/{name}") == digest, "source_code_digest_consistency", name)
    baseline = manifest.get("source_files_sha256")
    check(isinstance(baseline, dict) and baseline == source_hashes_before, "original_source_files_unchanged",
          "Exact source file inventory and hashes match the pre-dispatch baseline")
    check(source_manifest.get("task_version") == "companion_attribution_v1"
          and source_manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and sha(source_root / "source-data.json") == source_manifest.get("source_data_sha256"),
          "source_design", "Original attribution manifest and source-data bytes")
    cases = source_data["cases"]
    expected_keys = [(case["case"], fmt) for case in cases for fmt in FORMATS]
    source_keys = [(item["case"], item["format"]) for item in sources]
    check(len(cases) == len({case["case"] for case in cases}) == 4
          and source_keys == expected_keys and len(sources) == len(set(source_keys)) == 8,
          "all_initial_positions", "All four cases in both formats, without old-success filtering")
    case_map = {case["case"]: case for case in cases}
    source_statuses, source_receipts = [], set()
    for path in source_root.rglob("call-*.json"):
        receipt = payload(read(path)).get("metadata", {}).get("provider_receipt_id")
        if receipt:
            source_receipts.add(receipt)
    for item in sources:
        label = f"{item['case']}/{item['format']}/initial"
        result_path, call_path = child(source_root, item["source_result"]), child(source_root, item["source_call"])
        check(item["source_result"] == f"{label}/result.json"
              and item["source_call"] == f"{label}/calls/call-0001.json", "source_slot_paths", label)
        check(result_path.is_file() and sha(result_path) == item["source_result_sha256"], "source_result_digest", label)
        check(call_path.is_file() and sha(call_path) == item["source_call_sha256"], "source_call_digest", label)
        old, call = read(result_path), read(call_path)
        check(old.get("calls") == [call] and list(result_path.parent.glob("calls/*.json")) == [call_path],
              "source_raw_call_copy", label)
        check(old.get("case") == item["case"] and old.get("format") == item["format"] and old.get("stage") == "initial"
              and old.get("before") == item["before"] == EMPTY
              and old.get("history") == item["history"] == case_map[item["case"]]["initial_history"],
              "source_initial_binding", label)
        check(item["context"] == call.get("context")
              and encoded(item["context"]) == encoded(call.get("context"))
              and call["context"].get("history") == item["history"]
              and call["context"].get("current_notes") == EMPTY,
              "exact_original_context", label)
        check(len(encoded(call["context"]).encode("utf-8")) <= source_manifest["context_bytes"], "original_input_budget", label)
        if not mechanism:
            check(provider_verified(call), "source_provider_provenance", label)
        source_statuses.append({"case": item["case"], "format": item["format"], "call_status": call.get("status"),
                                "source_error": old.get("error"), "source_had_receipt": old.get("receipt") is not None})

    scheduled = list(sources)
    random.Random(manifest["seed"]).shuffle(scheduled)
    check(manifest.get("order") == [{"case": item["case"], "format": item["format"]} for item in scheduled],
          "independent_schedule", "Seeded order includes all eight positions exactly once")
    expected_paths = {root / f"unit-{index:03d}" / "result.json" for index in range(8)}
    actual_paths = set(root.glob("unit-*/result.json"))
    check(actual_paths == expected_paths, "complete_slot_inventory", "Failures remain in the fixed eight-slot denominator")
    check(set(root.glob("**/result.json")) == actual_paths, "no_extra_sessions", "No hidden retry or other result positions")
    check(not list(root.rglob("*.sqlite")) and not list(root.rglob("*.sqlite-wal"))
          and not list(root.rglob("*.sqlite-shm")), "no_memory_database", "Replay creates no local memory store")
    rows, all_calls, receipts, provenance_issues, sizes, outcomes, times = [], [], [], [], [], [], []
    for index, item in enumerate(scheduled):
        path = root / f"unit-{index:03d}" / "result.json"
        label = f"unit-{index:03d}/{item['case']}/{item['format']}"
        if not path.is_file():
            continue
        row, size = read(path), len(encoded(item["context"]).encode("utf-8"))
        rows.append(row)
        sizes.append(size)
        blocked = size > budget
        calls = row.get("calls", [])
        raw_paths = sorted((path.parent / "calls").glob("*.json"))
        check(row.get("case") == item["case"] and row.get("format") == item["format"]
              and row.get("source_result") == item["source_result"], "scheduled_slot_binding", label)
        check(row.get("budget_failed") is blocked and len(calls) == (0 if blocked else 1)
              and calls == [read(raw) for raw in raw_paths], "one_attempt_or_budget_failure", label)
        check(type(row.get("executed_actions")) is int and row["executed_actions"] == 0
              and not any(key in row for key in ("receipt", "after", "applied", "state")), "no_memory_application", label)
        all_calls.extend(calls)
        expected_decision, visible, meta = None, [], {}
        for call in calls:
            check(call.get("context") == item["context"]
                  and encoded(call.get("context")) == encoded(item["context"]), "replayed_input_bytes", label)
            check(call.get("sequence") == 1 and call.get("max_output_tokens") == manifest["requested_output_tokens"]
                  and call.get("status") in ("succeeded", "failed"), "actual_call_envelope", label)
            meta = payload(call).get("metadata") or {}
            response = call.get("response")
            check((call.get("status") == "succeeded") == (response is not None)
                  and not ("response" in call and "error" in call), "call_result_consistency", label)
            if response is not None:
                expected_decision = normalize(response.get("decision"))
            if mechanism:
                check((response is None or response.get("model") == "scripted")
                      and (response is None or meta.get("behavioral_evidence") is False), "scripted_provenance", label)
            else:
                verified = provider_verified(call)
                if verified:
                    receipts.append(meta["provider_receipt_id"])
                else:
                    provenance_issues.append(label)
                check(verified, "new_provider_provenance", label)
                check(meta.get("output_limit_enforced") is False
                      and meta.get("requested_output_tokens") == manifest["requested_output_tokens"]
                      and meta.get("context_isolation") == "stateless OpenAI Responses SSE request; store=false",
                      "transport_metadata", label)
            visible = meta.get("visible_messages", [])
            visible_ok = isinstance(visible, list) and all(
                isinstance(message, dict) and set(message) == {"phase", "text"}
                and message["phase"] in (None, "commentary", "final_answer") and isinstance(message["text"], str)
                for message in visible)
            check(visible_ok, "visible_projection_schema", label)
            check(not any(key in meta for key in ("reasoning", "encrypted_content", "raw_response", "raw_stream", "output")),
                  "no_raw_provider_or_reasoning_fields", label)
            if not visible_ok:
                visible = []
            if visible or not mechanism:
                finals = [message for message in visible if message["phase"] != "commentary"]
                final_decision = decode(finals[0]["text"]) if len(finals) == 1 else None
                check(expected_decision == final_decision, "final_only_decision", label)
                if response is not None:
                    check(len(finals) == 1 and final_decision is not None, "successful_final_decodes", label)
                if "raw_output_text" in meta or "raw_output_sha256" in meta:
                    check(len(finals) == 1 and final_decision is None
                          and meta.get("raw_output_text") == finals[0]["text"]
                          and meta.get("raw_output_sha256") == text_sha(finals[0]["text"]),
                          "failed_raw_text_is_final_only", label)
            if type(call.get("started_at")) in (int, float) and type(call.get("elapsed_seconds")) in (int, float):
                times.append((call["started_at"], call["elapsed_seconds"]))
        check(row.get("decision") == expected_decision, "recorded_final_decision", label)
        args = review(expected_decision, item)
        expected_candidates = [candidate(message, item) for message in visible]
        actual_candidates = row.get("message_candidates", [])
        candidates_match = isinstance(actual_candidates, list) and len(actual_candidates) == len(expected_candidates)
        if candidates_match:
            for actual, expected in zip(actual_candidates, expected_candidates):
                if not isinstance(actual, dict):
                    candidates_match = False
                    break
                fields = {key: value for key, value in actual.items() if key != "error"}
                candidates_match &= fields == expected
                candidates_match &= (("error" in actual and isinstance(actual["error"], str) and bool(actual["error"]))
                                     if not expected["valid_review_proposal"] else "error" not in actual)
        check(candidates_match and row.get("visible_message_count") == len(visible), "independent_candidate_classification", label)
        has_commentary = any(candidate["phase"] == "commentary" for candidate in expected_candidates)
        valid_commentary = any(candidate["phase"] == "commentary" and candidate["valid_review_proposal"] for candidate in expected_candidates)
        check(row.get("valid_final_review_proposal") is (args is not None)
              and row.get("valid_commentary_review_proposal") is valid_commentary, "independent_slot_statistics", label)
        check((row.get("error") is None) == (args is not None), "failures_retained", label)
        outcomes.append({"case": item["case"], "format": item["format"], "budget_failed": blocked,
                         "error": row.get("error"), "visible_messages": len(visible),
                         "has_commentary": has_commentary, "valid_final_review_proposal": args is not None,
                         "valid_commentary_review_proposal": valid_commentary, "candidates": expected_candidates,
                         "executed_actions": 0})

    check(len(receipts) == len(set(receipts)) and not (set(receipts) & source_receipts),
          "unique_new_provider_receipts", "Distinct new responses, disjoint from all source-run receipts")
    check(Counter(encoded(read(path)) for path in root.glob("**/call-*.json")) == Counter(encoded(call) for call in all_calls),
          "complete_raw_call_inventory", "No omitted or orphaned call files")
    check(all(start + elapsed <= next_start + 0.01 for (start, elapsed), (next_start, _) in zip(times, times[1:])),
          "actual_serial_order", "Each new attempt follows the prior completed attempt")
    check(source_hashes_before == file_hashes(source_root), "source_unchanged_during_audit", "Read-only audit leaves source bytes intact")
    totals = {"valid_final_review_proposals": sum(row["valid_final_review_proposal"] for row in outcomes),
              "slots_with_commentary": sum(row["has_commentary"] for row in outcomes),
              "slots_with_valid_commentary_review_proposal": sum(row["valid_commentary_review_proposal"] for row in outcomes),
              "valid_commentary_without_valid_final": sum(row["valid_commentary_review_proposal"] and not row["valid_final_review_proposal"] for row in outcomes)}
    full_schedule = len(rows) == len(all_calls) == 8 and not any(row["budget_failed"] for row in outcomes)
    provenance_complete = not mechanism and len(receipts) == len(all_calls) and bool(all_calls) and not provenance_issues
    expected_level = "mechanism_only" if mechanism else "luna_diagnostic" if len(receipts) == len(all_calls) == 8 else "incomplete_luna_diagnostic"
    check(summary is not None, "completed_summary", "A missing summary remains incomplete")
    if summary is not None:
        expected = {"evidence_level": expected_level, "finished_sessions": len(rows), "planned_sessions": 8,
                    "verified_luna_responses": len(receipts), "budget_blocked_sessions": sum(row["budget_failed"] for row in outcomes),
                    "executed_actions": 0, **totals}
        check(all(summary.get(key) == value for key, value in expected.items()), "recomputed_summary", "All slots and failures independently recounted")
        check(all(summary.get("usage", {}).get(key) == value for key, value in usage_counts(all_calls).items()),
              "recomputed_usage", "Reported tokens retained; missing usage is not zero")
    report = {
        "audit_version": 1, "passed": not failures and (mechanism or provenance_complete), "integrity_passed": not failures,
        "provider_provenance_complete": provenance_complete, "full_call_schedule_completed": full_schedule,
        "evidence_scope": expected_level, "checks": dict(checks), "failures": failures,
        "planned_slots": 8, "recorded_slots": len(rows), "model_calls": len(all_calls), "verified_model_calls": len(receipts),
        "unverified_provider_calls": provenance_issues, "source_initial_outcomes": source_statuses,
        "slot_outcomes": outcomes, "candidate_totals": totals, "max_context_bytes": max(sizes, default=0),
        "usage": usage_counts(all_calls), "executed_actions": 0,
        "verification_scope": "Archived-field self-consistency and exact source/code/protocol hashes; not independent reconstruction of raw provider output.",
        "interpretation_limits": [
            "visible_messages is the transport's attested projection of terminal assistant output_text; the raw provider stream is absent, so role and terminal origin cannot be re-proven here.",
            "Only phase and visible text are retained. No private reasoning content is requested or interpreted.",
            "Valid commentary proposals are classified only; the final message is the sole decision and no proposal is applied to memory.",
            "No-memory evidence is the zero-action result inventory, absence of a run database, frozen code, and unchanged source-file hashes; this is not an audit of arbitrary external side effects.",
            "New completions do not recover missing old commentary or replace any old outcome. All eight original positions and all new failures remain included.",
            "Literal source validation is not semantic entailment, endorsement, subjective feeling, or identity evidence.",
            "Requested output tokens are a prompt hint in this transport, not an enforced generation limit.",
        ],
    }
    if write_report:
        (root / "independent-audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--source", type=Path, help="original attribution run if not a sibling of the diagnostic")
    args = parser.parse_args()
    result = audit(args.run, source_dir=args.source)
    print(json.dumps({key: result[key] for key in ("passed", "integrity_passed", "provider_provenance_complete",
                                                  "full_call_schedule_completed", "planned_slots", "recorded_slots",
                                                  "model_calls", "candidate_totals", "failures")}, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["integrity_passed"] else 1)
