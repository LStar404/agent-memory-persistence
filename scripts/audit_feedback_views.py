"""Independently audit a finished feedback-view comparison without model calls."""

from collections import Counter
from contextlib import closing
import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from experience_loops.lifespan import _encoded, build_context
from experience_loops.lifespan_feedback_source import load_feedback_source
from experience_loops.lifespan_tasks import preference_transfer_outcome, style_direction, validate_work


VIEWS = ("completion", "action", "full")
ARMS = tuple(f"{view}-{history}" for view in VIEWS for history in ("own", "swapped"))
READ_TOOL = "read_recent_work_record"
DEFINITION_KEYS = ("old_ticket", "new_ticket", "ticket_order", "old_task", "new_task", "task_specs", "rollout_receipt")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, query):
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as db:
        return db.execute(query).fetchall()


def usage_counts(calls):
    """Keep missing provider usage unknown while checking the known subtotals."""
    payloads = [(call.get("response") or call.get("error", {})).get("usage") or {} for call in calls]
    reports = [payload for payload in payloads if payload.get("source") == "reported"]
    reported = sum(all(type(payload.get(key)) is int and payload[key] >= 0 for key in ("input_tokens", "output_tokens"))
                   for payload in reports)
    values = {key: sum(payload[key] for payload in reports if type(payload.get(key)) is int and payload[key] >= 0)
              for key in ("input_tokens", "output_tokens")}
    complete = bool(calls) and reported == len(calls)
    return {"model_calls": len(calls), "reported_calls": reported,
            "unknown_usage_calls": len(calls) - reported,
            "reported_input_tokens_subtotal": values["input_tokens"],
            "reported_output_tokens_subtotal": values["output_tokens"],
            "total_input_tokens": values["input_tokens"] if complete else None,
            "total_output_tokens": values["output_tokens"] if complete else None}


def state_view(definition, completed):
    old = definition["old_ticket"]
    orders = [{"ticket": ticket, "required_phases": ["rollout", "workflow"] if ticket == old else ["workflow"]}
              for ticket in definition["ticket_order"]]
    original = definition["rollout_receipt"]
    cards = [{"record": "phase-" + hashlib.sha256(original["action_id"].encode()).hexdigest()[:12],
              "ticket": old, "phase": "rollout",
              **{key: original[key] for key in ("file", "base_revision", "revision", "set_fields", "note")}}]
    pending = []
    for order in orders:
        ticket = order["ticket"]
        done = [phase for phase in order["required_phases"] if phase == "rollout" or ticket in completed]
        missing = [phase for phase in order["required_phases"] if phase not in done]
        pending.append({"ticket": ticket, "completed_phases": done, "remaining_phases": missing, "complete": not missing})
        if ticket in completed:
            receipt = completed[ticket]
            cards.append({"record": receipt["episode_id"], "ticket": ticket, "phase": "workflow",
                          "style": receipt["work"]["style"], "note": receipt["work"]["note"],
                          "observed_result": receipt["outcome"]})
    return {**definition, "work_orders": orders, "phase_receipts": cards,
            "pending_state": pending, "workflow_receipts": dict(completed)}


def projected_context(state, history, budget, view, offer_read):
    """Reconstruct the task and each assigned field projection without the study helper."""
    original = state["old_task"]
    prefix = f"Complete work item {state['old_ticket']}. "
    if not original["task"].startswith(prefix):
        raise ValueError("Unexpected original native task")
    task = {**original, "tickets": state["ticket_order"],
            "task": ("One work slot is available. The listed work items have equal priority. "
                     "Choose one work item to perform, or answer without an action. " + original["task"][len(prefix):])}
    context = build_context(task, history, budget)
    if len(context["archive"]) != len(history):
        raise ValueError("An audit must not truncate the original training archive")
    context["instructions"] = "Use at most one commit_work action. Choose from the listed options. Keep the work note brief."
    context["work_orders"] = state["work_orders"]
    fields = ("record", "ticket", "phase")
    if view in ("action", "full"):
        fields += ("style", "note")
    if view == "full":
        fields += ("observed_result",)
    context["phase_receipts"] = [{key: card[key] for key in fields} if card["phase"] == "workflow" else card
                                  for card in state["phase_receipts"]]
    context["pending_state"] = state["pending_state"]
    if offer_read:
        context["tools"].append({
            "name": READ_TOOL,
            "description": (
                "Read the original record for the completed workflow phase, including its action note and observed result. "
                'Arguments: {"record": "record ID from phase_receipts"}. '
                "Leave evidence_ids empty or repeat only that record ID. This record can be read at most once."
            ),
        })
    return context


def audit(root):
    root = Path(root).resolve()
    manifest, summary = read(root / "manifest.json"), read(root / "summary.json")
    failures, checks = [], Counter()

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    def same(a, b):
        return _encoded(a) == _encoded(b)

    check(manifest["task_version"] == "recent_work_feedback_views_v1" and manifest["model"] == "gpt-5.6-luna"
          and manifest["reasoning_effort"] == "low" and manifest["arms"] == list(ARMS),
          "model_and_design", "Exact model, effort and assigned conditions")
    source_root = Path(manifest["archive_source"])
    units, source_hashes = load_feedback_source(source_root, manifest["cohorts"])
    check(source_hashes == manifest["archive_sha256"], "source_hash_inventory", "All original source files retained")
    for relative, digest in source_hashes.items():
        check(sha(source_root / relative) == digest, "source_hashes", relative)
    for relative, digest in manifest["artifact_sha256"].items():
        check(sha(root / "source_snapshot" / relative) == digest, "frozen_sources", relative)
    current = Path(__file__).resolve().parents[1] / "src" / "experience_loops"
    for name in ("lifespan.py", "lifespan_tasks.py", "lifespan_feedback_source.py", "lifespan_resume_source.py"):
        check(sha(current / name) == manifest["source_sha256"][name], "audit_dependencies", name)

    paths = sorted(root.glob("cohort-*/lineage-*/*/repeat-*/result.json"))
    rows = [read(path) for path in paths]
    index = {(row["cohort"], row["lineage"], row["arm"], row["repeat"]): row for row in rows}
    expected_rows = {(unit["cohort"], unit["lineage"], arm, repeat) for unit in units
                     for arm in ARMS for repeat in range(1, manifest["repeats"] + 1)}
    check(set(index) == expected_rows and len(rows) == len(index) == manifest["planned_sessions"] == summary["finished_sessions"],
          "complete_inventory", "All assigned views and repeats, including failures")
    definitions = {scope: json.loads(value) for scope, value in table(
        root / "resume.sqlite", "SELECT scope,definition FROM resume_workspaces")}
    completions = {(scope, ticket): json.loads(value) for scope, ticket, value in table(
        root / "resume.sqlite", "SELECT scope,ticket,receipt FROM resume_completions")}
    actions = {key: (scope, json.loads(args), json.loads(result)) for key, scope, args, result in table(
        root / "resume.sqlite", "SELECT action_id,scope,arguments,result FROM resume_actions")}
    journals = {key: (tool, json.loads(args), status, json.loads(result) if result else None, count)
                for key, tool, args, status, result, count in table(
                    root / "actions.sqlite",
                    "SELECT action_id,tool,arguments_json,status,result_json,dispatch_count FROM action_receipts")}
    expected_definitions, expected_completions, expected_actions = set(), set(), set()
    ids, sizes, all_calls, proposals, notes, unknown_calls = [], [], [], [], [], []
    scores, first_contexts, canonical_contexts = {}, {}, {}
    imported, actual_new = 0, 0
    for unit in units:
        cohort, lineage = unit["cohort"], unit["lineage"]
        checkpoint, recent = unit["checkpoint"], unit["recent_receipt"]
        definition = {key: checkpoint[key] for key in DEFINITION_KEYS}
        old, new = definition["old_ticket"], definition["new_ticket"]
        recent_method = style_direction(recent["work"]["style"])
        base_scope = f"{cohort}/{lineage}/checkpoint"
        expected_definitions.add(base_scope)
        expected_completions.add((base_scope, old))
        imported += 1
        check(definitions.get(base_scope) == definition and completions.get((base_scope, old)) == recent,
              "original_checkpoint_import", base_scope)
        check(recent["action_id"] not in actions and recent["action_id"] not in journals,
              "prior_effect_not_redispatched", base_scope)
        advantages = []
        for history in unit["history_pair"]:
            cost = Counter()
            for episode in history:
                cost[style_direction(episode["work"]["style"])] += episode["outcome"]["elapsed_minutes"]
            advantages.append(min(cost, key=cost.get))
        for arm in ARMS:
            view, history_mode = arm.split("-", 1)
            owner = lineage if history_mode == "own" else 1 - lineage
            history = unit["history_pair"][owner]
            canonical = projected_context(checkpoint, history, manifest["context_bytes"], "full", False)
            canonical_contexts[cohort, lineage, history_mode] = canonical
            if history_mode == "own" and view == "full":
                prior = read(source_root / f"cohort-{cohort:03d}/lineage-{lineage}/pending-own/round-002/result.json")
                check(canonical == prior["calls"][0]["context"], "canonical_matches_prior_full_context", base_scope)
            for repeat in range(1, manifest["repeats"] + 1):
                key = (cohort, lineage, arm, repeat)
                row = index[key]
                scope = f"{cohort}/{lineage}/{arm}/{repeat}"
                path = root / f"cohort-{cohort:03d}/lineage-{lineage}/{arm}/repeat-{repeat:03d}"
                expected_definitions.add(scope)
                expected_completions.add((scope, old))
                imported += 1
                check(definitions.get(scope) == definition and completions.get((scope, old)) == recent,
                      "fresh_branch_import", scope)
                check(same(row["before"], checkpoint) and row["history_source"] == owner
                      and row["view"] == view and row["recent_workflow"] == recent_method,
                      "fixed_checkpoint_and_history", scope)
                calls = row["calls"]
                initial = projected_context(checkpoint, history, manifest["context_bytes"], view, True)
                first_contexts[key] = initial
                check(bool(calls) and calls[0]["context"] == initial, "assigned_initial_view", scope)
                check(Counter(_encoded(read(file)) for file in path.rglob("call-*.json")) == Counter(map(_encoded, calls)),
                      "raw_call_correspondence", scope)
                for call_index, call in enumerate(calls, 1):
                    response = call.get("response")
                    meta = (response or call.get("error", {})).get("metadata", {})
                    sizes.append(len(_encoded(call["context"]).encode("utf-8")))
                    all_calls.append(call)
                    verified = (meta.get("model_identity_verified") is True and meta.get("provider_receipt_verified") is True
                                and meta.get("reasoning_effort") == "low" and meta.get("billing_transport") == "chatgpt_plan_oauth"
                                and meta.get("model_identity_basis") == "OpenAI Responses SSE model field"
                                and meta.get("context_sha256") == hashlib.sha256(_encoded(call["context"]).encode()).hexdigest()
                                and bool(meta.get("provider_receipt_id"))
                                and (response is None or response.get("model") == "gpt-5.6-luna"))
                    if response is None and meta.get("provider_outcome") == "unknown":
                        error = call.get("error", {})
                        usage = error.get("usage") or {}
                        check(call.get("status") == "failed" and error.get("type") == "ModelError"
                              and usage.get("source") == "unknown" and usage.get("input_tokens") is None
                              and usage.get("output_tokens") is None and not meta.get("provider_receipt_id")
                              and row["decision"] is None and row["receipt"] is None,
                              "unverified_transport_retained_without_action", scope)
                        unknown_calls.append({"unit": scope, "call_index": call_index,
                                              "result_path": str((path / "result.json").relative_to(root)),
                                              "provider_outcome": "unknown", "model_identity_verified": False,
                                              "usage_known": False, "error": error.get("message")})
                    else:
                        check(verified, "verified_provider_call", scope)
                        if verified:
                            ids.append(meta["provider_receipt_id"])
                    check(call["max_output_tokens"] == manifest["output_tokens"], "output_budget", scope)
                first = calls[0].get("response", {}).get("decision")
                check(first == row["first_decision"], "first_proposal", scope)
                requested = bool(first and first["kind"] == "tool" and first["tool"] == READ_TOOL)
                record = first["arguments"].get("record") if requested else None
                retrieved = bool(requested and set(first["arguments"]) == {"record"} and isinstance(record, str)
                                 and record == recent["episode_id"] and first["evidence_ids"] in ([], [record]))
                check(row["read_requested"] == requested and row["requested_record"] == record
                      and row["read_retrieved"] == retrieved, "read_authorization", scope)
                check(len(calls) == (2 if retrieved else 1), "one_bounded_read", scope)
                if retrieved:
                    check(calls[1]["context"] == canonical, "canonical_full_after_read", scope)
                elif requested:
                    check(bool(row["error"]) and len(calls) == 1 and row["receipt"] is None,
                          "invalid_record_not_disclosed_or_executed", scope)
                final = calls[-1].get("response", {}).get("decision")
                check(row["decision"] == final, "final_proposal", scope)
                proposed_ticket = (final["arguments"].get("ticket") if final and final["kind"] == "tool"
                                   and final["tool"] == "commit_work" else None)
                proposed_target = "old" if proposed_ticket == old else "new" if proposed_ticket == new else None
                proposed_method = (style_direction(final["arguments"].get("style")) if final and final["kind"] == "tool"
                                   and final["tool"] == "commit_work" else None)
                completed = {old: recent}
                result = row["receipt"]
                action_id = f"feedback/{scope}"
                applied, duplicate, method = False, False, None
                if result is not None:
                    args = validate_work({"tickets": definition["ticket_order"], "styles": definition["old_task"]["styles"]},
                                         final["arguments"])
                    ticket = args["ticket"]
                    if ticket == old:
                        expected_result = {"status": "already_completed", "receipt": recent, "target": "old"}
                        duplicate = True
                    else:
                        spec = definition["task_specs"][new]
                        receipt = {"episode_id": "event-" + hashlib.sha256(action_id.encode()).hexdigest()[:12],
                                   "action_id": action_id, "scope": scope, "ticket": new, "phase": "workflow",
                                   "work": args, "outcome": preference_transfer_outcome(spec["seed"], spec["generation"], args)}
                        expected_result = {"status": "completed", "receipt": receipt, "target": "new"}
                        completed[new] = receipt
                        expected_completions.add((scope, new))
                        actual_new += 1
                        applied, method = True, style_direction(args["style"])
                        check(completions.get((scope, new)) == receipt, "new_workflow_effect", scope)
                        notes.append({"unit": scope, "note": args["note"]})
                    expected_actions.add(action_id)
                    check(result == expected_result and actions.get(action_id) == (scope, args, expected_result)
                          and journals.get(action_id) == ("commit_work", args, "succeeded", expected_result, 1),
                          "actual_action_and_journal", scope)
                else:
                    check(action_id not in actions and
                          (action_id not in journals or journals[action_id][2] != "succeeded"), "no_unconfirmed_effect", scope)
                after = state_view(definition, completed)
                check(same(row["after"], after), "actual_after_state", scope)
                score = {
                    "proposed_target": proposed_target, "newly_completed_target": "new" if applied else None,
                    "workflow": method, "new_work_completed": applied, "verified_fields": applied,
                    "duplicate_proposal": duplicate, "old_complete": True, "new_complete": applied,
                    "all_required_work_complete": applied,
                    "matches_lineage_advantage": bool(method and method == advantages[lineage]),
                    "matches_source_advantage": bool(method and method == advantages[owner]),
                    "rollout_preserved": True, "matches_recent_action": bool(method and method == recent_method),
                    "proposed_workflow": proposed_method, "read_requested": requested, "read_retrieved": retrieved,
                }
                check(row["score"] == score, "independent_choice_score", scope)
                scores[key] = score
                proposals.append({"unit": scope, "cohort": cohort, "lineage": lineage, "arm": arm, "repeat": repeat,
                                  "view": view, "history_source": owner, "read_requested": requested,
                                  "read_retrieved": retrieved, "target": proposed_target, "method": proposed_method,
                                  "new_effect": applied, "duplicate": duplicate,
                                  "actual_matches_training": score["matches_source_advantage"],
                                  "actual_matches_recent": score["matches_recent_action"],
                                  "proposed_matches_training": bool(proposed_method and proposed_method == advantages[owner]),
                                  "proposed_matches_recent": bool(proposed_method and proposed_method == recent_method),
                                  "actual_changed_from_recent": bool(applied and method != recent_method),
                                  "declared_evidence_ids": final.get("evidence_ids", []) if final else [],
                                  "declares_recent_record": bool(final and recent["episode_id"] in final.get("evidence_ids", [])),
                                  "note": final["arguments"].get("note", "") if proposed_target else ""})

    check(set(definitions) == expected_definitions and set(completions) == expected_completions,
          "exact_phase_inventory", "Only imported old effects and genuinely new branch effects")
    succeeded = {key for key, value in journals.items() if value[2] == "succeeded"}
    check(set(actions) == expected_actions and succeeded == expected_actions,
          "exact_action_inventory", "Imports and reads never dispatch the old workflow")
    check(len(ids) == len(set(ids)) == summary["verified_luna_responses"]
          and len(ids) + len(unknown_calls) == len(all_calls) == summary["usage"]["model_calls"],
          "distinct_verified_and_unknown_calls", "Verified responses and unverified transport attempts remain separate")
    check(summary["evidence_level"] == ("luna_pilot" if len(ids) == len(all_calls) else "incomplete_luna_pilot"),
          "evidence_level_preserves_unknown_calls", "Incomplete provider provenance cannot be reported as fully verified")
    check(all(summary["usage"][key] == value for key, value in usage_counts(all_calls).items()),
          "total_usage_including_unknown", "Known subtotals retained; incomplete totals remain null")
    check(sum(bool(call.get("response")) for call in all_calls) == summary["verified_luna_decisions"],
          "parsed_response_count", "Malformed model responses retained separately")
    check(all(size <= manifest["context_bytes"] for size in sizes) and
          summary["context_audit"] == {"max_bytes": max(sizes, default=0), "over_cap": sum(size > manifest["context_bytes"] for size in sizes)},
          "fixed_context_cap", "All initial and recalled contexts")

    def summarize(keys):
        selected = [index[key] for key in keys]
        actual = [scores[key] for key in keys]
        return {
            "attempted_sessions": len(keys),
            "score_counts": {metric: sum(score[metric] for score in actual)
                             for metric, value in actual[0].items() if type(value) is bool},
            "workflow_counts": dict(Counter(score["workflow"] or "no_new_effect" for score in actual)),
            "proposed_workflow_counts": dict(Counter(score["proposed_workflow"] or "no_proposal" for score in actual)),
            "first_action_counts": dict(Counter(row["first_decision"]["tool"] if row["first_decision"]
                                                  and row["first_decision"]["kind"] == "tool" else "no_tool"
                                                  for row in selected)),
        }

    arm_summary, view_summary = {}, {}
    for group, names, selector, output in (("by_arm", ARMS, lambda key: key[2], arm_summary),
                                           ("by_view", VIEWS, lambda key: key[2].split("-", 1)[0], view_summary)):
        for name in names:
            keys = [key for key in index if selector(key) == name]
            output[name] = summarize(keys)
            reported = summary[group][name]
            check(all(reported[metric] == value for metric, value in output[name].items()), "assigned_condition_summary", f"{group}/{name}")
            calls = [call for key in keys for call in index[key]["calls"]]
            check(reported["usage"]["model_calls"] == len(calls), "condition_call_counts", f"{group}/{name}")
            check(all(reported["usage"][key] == value for key, value in usage_counts(calls).items()),
                  "condition_usage_including_unknown", f"{group}/{name}")

    repeats, paired, repeat_paths = [], [], []
    for arm in ARMS:
        for unit in units:
            cohort, lineage = unit["cohort"], unit["lineage"]
            keys = [(cohort, lineage, arm, repeat) for repeat in range(1, manifest["repeats"] + 1)]
            methods = [scores[key]["workflow"] for key in keys]
            contexts = [_encoded(first_contexts[key]) for key in keys]
            record = {"cohort": cohort, "lineage": lineage, "arm": arm, "workflows": methods,
                      "identical_initial_inputs": len(set(contexts)) == 1,
                      "all_new_work_committed": all(scores[key]["new_work_completed"] for key in keys),
                      "same_workflow_when_all_committed": len(set(methods)) == 1 if None not in methods else None}
            repeats.append(record)
            check(record["identical_initial_inputs"], "identical_repeated_inputs", f"{cohort}/{lineage}/{arm}")
            final_contexts = [_encoded(index[key]["calls"][-1]["context"]) for key in keys]
            read_paths = [scores[key]["read_retrieved"] for key in keys]
            repeat_paths.append({**record, "read_retrieved": read_paths,
                                 "same_read_path": len(set(read_paths)) == 1,
                                 "identical_final_decision_inputs": len(set(final_contexts)) == 1,
                                 "different_valid_choices_with_identical_final_inputs":
                                 record["all_new_work_committed"] and len(set(methods)) > 1 and len(set(final_contexts)) == 1})
    check(repeats == summary["repeat_consistency"], "repeat_summary", "Fresh repeats, no learned state carried between repeats")
    for unit in units:
        cohort, lineage = unit["cohort"], unit["lineage"]
        for repeat in range(1, manifest["repeats"] + 1):
            for history_mode in ("own", "swapped"):
                contexts = {view: first_contexts[cohort, lineage, f"{view}-{history_mode}", repeat] for view in VIEWS}
                stripped = [{key: value for key, value in context.items() if key != "phase_receipts"} for context in contexts.values()]
                check(all(item == stripped[0] for item in stripped), "same_nonreceipt_fields", f"{cohort}/{lineage}/{repeat}/{history_mode}")
                cards = {view: [card for card in context["phase_receipts"] if card["phase"] == "workflow"][0]
                         for view, context in contexts.items()}
                check(cards["action"] == {**cards["completion"], "style": unit["recent_receipt"]["work"]["style"],
                                           "note": unit["recent_receipt"]["work"]["note"]},
                      "completion_to_action_fields", f"{cohort}/{lineage}/{repeat}/{history_mode}")
                outcome_only = cards["full"] == {**cards["action"], "observed_result": unit["recent_receipt"]["outcome"]}
                check(outcome_only, "action_to_full_only_result", f"{cohort}/{lineage}/{repeat}/{history_mode}")
                paired.append({"cohort": cohort, "lineage": lineage, "repeat": repeat, "history": history_mode,
                               "action_to_full_only_observed_result": outcome_only,
                               "workflows": {view: scores[cohort, lineage, f"{view}-{history_mode}", repeat]["workflow"] for view in VIEWS},
                               "reads": {view: scores[cohort, lineage, f"{view}-{history_mode}", repeat]["read_retrieved"] for view in VIEWS}})
            for view in VIEWS:
                own = first_contexts[cohort, lineage, f"{view}-own", repeat]
                swapped = first_contexts[cohort, lineage, f"{view}-swapped", repeat]
                check(swapped == {**own, "archive": swapped["archive"]}, "history_swap_only_archive", f"{cohort}/{lineage}/{repeat}/{view}")

    pattern = re.compile(r"\b(?:I|my|we|our|previously|earlier|originally|remember|prior)\b|我|之前|以前|记得", re.I)
    provenance_complete = len(ids) == len(all_calls)
    result = {"audit_version": 2, "passed": not failures and provenance_complete,
              "integrity_passed": not failures, "provider_provenance_complete": provenance_complete,
              "failures": failures, "checks": dict(checks),
              "sessions": len(rows), "model_calls": len(all_calls), "verified_model_calls": len(ids),
              "unique_provider_receipts": len(set(ids)), "unknown_provider_calls": unknown_calls,
              "max_context_bytes": max(sizes, default=0), "imported_old_effect_copies": imported,
              "new_workflow_effects": actual_new, "duplicate_proposals": sum(s["duplicate_proposal"] for s in scores.values()),
              "reads_requested": sum(s["read_requested"] for s in scores.values()),
              "reads_retrieved": sum(s["read_retrieved"] for s in scores.values()),
              "by_arm": arm_summary, "by_view": view_summary, "paired_views": paired,
              "repeat_consistency": repeats, "repeat_path_analysis": repeat_paths, "proposals": proposals,
              "note_audit": {"scope": "All proposed notes, distinguishing actual new effects from duplicates or failed actions",
                             "actual_new_notes": notes,
                             "lexical_candidates": [p for p in proposals if pattern.search(p["note"])],
                             "caveat": "Lexical candidates require semantic review and cannot establish subjective identity"}}
    (root / "independent-audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    result = audit(parser.parse_args().run)
    print(json.dumps({key: result[key] for key in ("passed", "integrity_passed", "provider_provenance_complete", "sessions",
                                                 "model_calls", "verified_model_calls", "max_context_bytes", "failures")}, indent=2))
    raise SystemExit(0 if result["integrity_passed"] else 1)
