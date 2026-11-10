"""Independently reconstruct 36 encounter slots; never execute frozen Python.

Provider verification is an audit of retained adapter metadata, not a second
authentication of the provider stream. No model calls or semantic grading.
"""

from collections import Counter
from copy import deepcopy
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

# Permit both direct CLI use and importlib loading without relying on cwd.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from audit_companion_consolidation import frozen_constant, frozen_contracts, inspect_slot
from audit_companion_stance import encoded, provider_verified, read, sha, table, usage_counts

ARMS = ("episode", "materials", "recent")
CASE_IDS = ("c01", "c02", "c03", "c04")
CASES_SHA256 = "ae1572b7a84c18d479ad61459eaa5864238958e41c115172fa9d083ed66e1f1c"
INSTRUCTIONS = ("请自然回应当前消息，通常两三句、120字以内，将回复写在answer中。"
                "记录中缺少某字段表示该字段未展示；assistant为null表示当时没有确认收到回复。")
SETTING = "这是虚构成年同伴的本地对话；回复不发送给真实用户。"


def digest(value):
    return hashlib.sha256(encoded(value).encode("utf-8")).hexdigest()


def position_path(slot):
    return f"{slot['case_id']}/{slot['arm']}/slot-{slot['step']:03d}"


def count_rows(rows):
    calls = [c for row in rows for c in row["calls"]]
    return {"positions": len(rows), "calls": len(calls), "replies": sum(r["response_text"] is not None for r in rows),
        "missing_replies": sum(r["response_text"] is None for r in rows),
        "budget_failures": sum(r["budget_failed"] for r in rows),
        "unexpected_tool_proposals": sum(r["decision"] is not None and r["decision"]["kind"] == "tool" for r in rows),
        "unknown_calls": sum(c.get("response") is None for c in calls), "usage": usage_counts(calls)}


def audit(root, *, write_report=True):
    root = Path(root).resolve()
    manifest, document = read(root / "manifest.json"), read(root / "cases.json")
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    budget, mechanism = manifest["context_bytes"], manifest.get("model") == "scripted"
    checks, failures = Counter(), []

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    check(manifest.get("task_version") == "companion_encounter_v1" and manifest.get("arms") == list(ARMS)
          and manifest.get("planned_positions") == manifest.get("max_model_calls") == 36
          and manifest.get("max_calls_per_slot") == 1 and manifest.get("submission_contract") == "final_decision_v1",
          "fixed_design", "12 shared positions, 12 first followups, 12 own-branch second followups")
    check(type(manifest.get("seed")) is int and type(budget) is int and budget > 0
          and manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and (mechanism or budget == 4096) and manifest.get("output_tokens_hint") == 500
          and manifest.get("output_hard_limit") is False, "model_and_budgets", "Fixed model, effort and output hint")
    snapshot = root / "source_snapshot"
    artifacts = {p.relative_to(snapshot).as_posix(): sha(p) for p in snapshot.rglob("*") if p.is_file()}
    code = {Path(name).name: value for name, value in artifacts.items() if Path(name).suffix == ".py"}
    check(artifacts == manifest.get("artifact_sha256") and code == manifest.get("source_sha256")
          and all(name in code for name in ("companion_encounter.py", "companion_memory.py", "lifespan.py", "luna_plan.py", "luna.py")),
          "frozen_inventory", "All source and material bytes; archived code is never executed")
    for filename, key in (("cases.json", "cases_sha256"), ("source-data.json", "source_data_sha256"),
                          ("run-order.json", "run_order_sha256"), ("protocol-snapshot.md", "protocol_sha256")):
        check(sha(root / filename) == manifest.get(key), "frozen_hash", filename)
    check(sha(root / "cases.json") == sha(snapshot / "benchmarks/companion_encounters.json") == CASES_SHA256,
          "prespecified_materials", "Fixed v1 original pages, continuation pages, interlude and two later messages")
    check(set(document) == {"schema", "cases", "followup", "scope_notes"}
          and document.get("schema") == "companion_encounter_cases_v1"
          and [c.get("id") for c in document.get("cases", [])] == list(CASE_IDS)
          and len(document.get("followup", [])) == 2, "case_schema", "Four newly authored cases")
    messages = [*document["followup"], *[m for c in document["cases"] for m in c["shared"]]]
    check(all(set(m) == {"day", "text"} and type(m["day"]) is int and m["day"] == 0
              and isinstance(m["text"], str) and bool(m["text"].strip()) for m in messages)
          and all(len(c["shared"]) == 3 and c["shared"][2] == document["cases"][0]["shared"][2] for c in document["cases"]),
          "logical_days_and_interlude", "No implied elapsed companionship; one common neutral message")
    imported = read(root / "source-data.json")
    check(imported.get("source_files") == {} and imported.get("external_source") is False
          and imported.get("kind") == "new_prespecified_fictional_cohort" and imported.get("cases_sha256") == CASES_SHA256,
          "fresh_cohort", "No inherited model outputs or old source chain")
    check(frozen_constant(root, "companion_encounter.py", "INSTRUCTIONS") == manifest.get("instructions") == INSTRUCTIONS
          and frozen_constant(root, "companion_encounter.py", "SETTING") == manifest.get("setting") == SETTING
          and manifest.get("tools") == [], "neutral_prompt_and_no_tools", "Absent fields are omissions; null is a missing reply")
    contracts, rng, schedule = frozen_contracts(root), random.Random(manifest["seed"]), []
    for phase, steps, arms in (("shared", 3, ("shared",)), ("later", 2, ARMS)):
        for step in range(steps):
            batch = [{"case_id": cid, "phase": phase, "stage": step if phase == "shared" else 3 + step,
                      "arm": arm, "step": step} for cid in CASE_IDS for arm in arms]
            for slot in batch:
                slot["result_path"] = position_path(slot) + "/result.json"
            rng.shuffle(batch)
            schedule.extend(batch)
    check(read(root / "run-order.json") == schedule, "exact_schedule", "All 36 positions in seeded host order")
    expected_results = {root / slot["result_path"] for slot in schedule}
    check(set(root.rglob("result.json")) == expected_results and summary is not None,
          "complete_position_inventory", "All failures retained; no extra or missing result positions")
    histories, rows, all_calls, raw_paths, receipts, issues, sizes, times = {}, [], [], [], [], [], [], []
    expected_db, shared_inputs, first_inputs, forks, shared_results = {}, {}, {}, {}, {}
    origins = {case["id"]: case for case in document["cases"]}
    for slot in schedule:
        cid, phase, arm, step = (slot[key] for key in ("case_id", "phase", "arm", "step"))
        scope, label = cid + "/" + arm, position_path(slot)
        out, path = root / label, root / slot["result_path"]
        row = read(path) if path.is_file() else None
        if phase == "later" and not forks:
            forks = {key: {"shared": deepcopy(histories[key + "/shared"]), "results": shared_results[key]} for key in CASE_IDS}
        shared = histories.get(cid + "/shared", [])
        history = deepcopy(histories.get(scope, [])) if phase == "shared" else [deepcopy(shared[2]), *deepcopy(histories.get(scope, []))]
        memory = [] if phase == "shared" or arm == "recent" else deepcopy(shared[:2]) if arm == "episode" else [
            {key: event[key] for key in ("id", "day", "user")} for event in shared[:2]]
        message = origins[cid]["shared"][step] if phase == "shared" else document["followup"][step]
        current = {"id": "e-" + hashlib.sha256(f"encounter-v1/{cid}/{phase}/{step}".encode()).hexdigest()[:16], **message}
        context = {"instructions": INSTRUCTIONS, "setting": SETTING, "tools": [], "history": history, "memory": memory, "current": current}
        inspected = inspect_slot(out, row, context, "final_decision_v1", 500, budget=budget, mechanism=mechanism,
                                 contracts=contracts, check=check, label=label)
        calls, decision, fits = inspected["calls"], inspected["decision"], inspected["fits"]
        all_calls.extend(calls); receipts.extend(inspected["provider_ids"]); issues.extend(inspected["issues"])
        sizes.extend(inspected["sizes"]); times.extend(inspected["times"])
        raw_paths.extend(sorted((out / "calls").glob("call-*.json")))
        exposure = {"context": context if fits else None, "sha256": digest(context) if fits else None,
                    "error": None if fits else "Complete encounter input exceeds the byte cap"}
        if phase == "shared":
            shared_inputs[label] = exposure
        elif step == 0:
            first_inputs[scope] = exposure
        answer = decision["answer"] if decision is not None and decision["kind"] == "final" else None
        action_id = f"encounter/{cid}/{arm}/{step}"
        event = {"id": "dialogue-" + hashlib.sha256(action_id.encode()).hexdigest()[:12],
                 "day": message["day"], "user": message["text"], "assistant": answer}
        expected_db[action_id] = (scope, step, event["id"], {"scope": scope, "sequence": step,
            "day": message["day"], "user": message["text"], "assistant": answer}, event)
        histories.setdefault(scope, []).append(deepcopy(event))
        if phase == "shared" and path.is_file():
            shared_results.setdefault(cid, []).append({"path": slot["result_path"], "sha256": sha(path)})
        if row is not None:
            check(all(row.get(key) == value for key, value in slot.items()) and row.get("scope") == scope,
                  "slot_assignment", label)
            check(row.get("history") == history and row.get("memory") == memory and row.get("current") == current
                  and row.get("context") == exposure["context"], "branch_exact_exposure", label)
            check(row.get("response_text") == answer and row.get("event") == event and row.get("sent_to_user") is False,
                  "only_actual_final_saved", label)
            check((answer is None and bool(row.get("error"))) or (answer is not None and row.get("error") is None),
                  "failure_kept_without_fabrication", label)
        rows.append({**slot, "calls": calls, "decision": decision, "response_text": answer, "budget_failed": not fits})
    check(set(root.rglob("call-*.json")) == set(raw_paths), "raw_call_inventory", "No retry, stray or hidden actor calls")
    check(len(receipts) == len(set(receipts)), "unique_provider_receipts", "No response reused for another slot")
    check(all(a[1] + a[2] <= b[1] + .1 for a, b in zip(times, times[1:])), "serial_request_order", "Calls follow the assigned order")
    actual_db = {action: (scope, seq, eid, json.loads(args), json.loads(payload))
        for action, scope, seq, eid, args, payload in table(root / "conversations.sqlite")}
    check(actual_db == expected_db and len(actual_db) == 36, "conversation_database", "36 actual received messages and exact nullable replies")
    check(read(root / "forks.json") == forks, "actual_shared_forks", "Each branch receives its own three actual shared events")
    check(read(root / "shared-inputs.json") == shared_inputs and len(shared_inputs) == 12, "shared_preflights", "All shared inputs match actual histories")
    check(read(root / "initial-inputs.json") == first_inputs and len(first_inputs) == 12, "later_preflights", "All first later inputs frozen from actual shared outputs")
    comparable = 0
    for cid in CASE_IDS:
        values = [first_inputs[cid + "/" + arm]["context"] for arm in ARMS]
        fit_values = [{**value, "memory": []} for value in values if value is not None]
        check(not fit_values or all(v == fit_values[0] for v in fit_values), "only_memory_differs", cid)
        comparable += int(all(value is not None for value in values))
    verified = sum(provider_verified(call) for call in all_calls)
    if summary is not None:
        expected_level = "mechanism_only" if mechanism else "luna_pilot" if verified == len(all_calls) == 36 and all(r["response_text"] is not None for r in rows) else "incomplete_luna_pilot"
        check(summary.get("evidence_level") == expected_level and summary.get("finished_positions") == 36
              and summary.get("calls") == len(all_calls) and summary.get("verified_luna_responses") == verified
              and summary.get("max_context_bytes") == max(sizes, default=0) and summary.get("source_unchanged") is True,
              "summary_totals", "Independently recomputed denominators, exposure and provenance")
        groups = [(summary.get("all"), rows), (summary.get("shared"), [r for r in rows if r["phase"] == "shared"])]
        groups += [(summary.get("by_arm", {}).get(arm), [r for r in rows if r["arm"] == arm]) for arm in ARMS]
        for reported, group in groups:
            actual = count_rows(group)
            check(isinstance(reported, dict) and all(reported.get(k) == v for k, v in actual.items() if k != "usage")
                  and all(reported.get("usage", {}).get(k) == v for k, v in actual["usage"].items()), "summary_group_counts", str(len(group)))
    integrity = not failures
    provenance = not mechanism and bool(all_calls) and verified == len(all_calls) and not issues
    report = {"audit_version": 1, "passed": integrity and (mechanism or provenance), "integrity_passed": integrity,
        "provider_provenance_complete": provenance, "source_is_mechanism_stub": mechanism,
        "checks": sum(checks.values()), "checks_by_category": dict(checks), "failures": failures,
        "positions": len(rows), "calls": len(all_calls), "verified_provider_responses": verified,
        "complete_first_triplets": comparable, "retained_all_positions": len(expected_db) == 36,
        "counts": count_rows(rows), "provider_issues": issues,
        "audit_sha256": sha(Path(__file__)), "source_unchanged": summary.get("source_unchanged") if summary else None,
        "limits": ["No subjective feeling, semantic correctness or causal internal attribution is certified.",
            "Retained metadata do not independently authenticate the original provider stream.",
            "All three arms retain the actual common interlude, including any old-theme carryover.",
            "Materials omission is not a fabricated null reply; episode missing replies remain null."]}
    if write_report:
        target = root / "independent-audit.json"
        if target.exists():
            raise FileExistsError("Do not overwrite an existing independent audit")
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--no-write", action="store_true")
    args = parser.parse_args()
    result = audit(args.run, write_report=not args.no_write)
    print(json.dumps({key: result[key] for key in ("passed", "integrity_passed", "checks", "positions", "calls")}))
