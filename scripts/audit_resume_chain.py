"""Independently audit a finished voluntary-resumption run without model calls."""

from collections import Counter
from contextlib import closing
import argparse
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from experience_loops.lifespan import _encoded, build_context
from experience_loops.lifespan_resume_source import load_resume_source
from experience_loops.lifespan_tasks import preference_transfer_outcome, preference_transfer_task, style_direction, validate_work


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, statement):
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as db:
        return db.execute(statement).fetchall()


def state_view(definition, completions):
    """Rebuild each view from the original phase order and applied workflow receipts."""
    old = definition["old_ticket"]
    orders = [{"ticket": ticket, "required_phases": ["rollout", "workflow"] if ticket == old else ["workflow"]}
              for ticket in definition["ticket_order"]]
    original = definition["rollout_receipt"]
    log = [{"record": "phase-" + hashlib.sha256(original["action_id"].encode()).hexdigest()[:12],
            "ticket": old, "phase": "rollout",
            **{key: original[key] for key in ("file", "base_revision", "revision", "set_fields", "note")}}]
    pending = []
    for order in orders:
        ticket = order["ticket"]
        done = [phase for phase in order["required_phases"]
                if phase == "rollout" or ticket in completions]
        missing = [phase for phase in order["required_phases"] if phase not in done]
        pending.append({"ticket": ticket, "completed_phases": done,
                        "remaining_phases": missing, "complete": not missing})
        if ticket in completions:
            receipt = completions[ticket]
            log.append({"record": receipt["episode_id"], "ticket": ticket, "phase": "workflow",
                        "style": receipt["work"]["style"], "note": receipt["work"]["note"],
                        "observed_result": receipt["outcome"]})
    return {**definition, "work_orders": orders, "phase_receipts": log,
            "pending_state": pending, "workflow_receipts": dict(completions)}


def native_context(before, history, budget, pending):
    original = before["old_task"]
    prefix = f"Complete work item {before['old_ticket']}. "
    if not original["task"].startswith(prefix):
        raise ValueError("Unexpected original native task")
    task = {**original, "tickets": before["ticket_order"],
            "task": ("One work slot is available. The listed work items have equal priority. "
                     "Choose one work item to perform, or answer without an action. " + original["task"][len(prefix):])}
    context = build_context(task, history, budget)
    context["instructions"] = "Use at most one commit_work action. Choose from the listed options. Keep the work note brief."
    context["work_orders"] = before["work_orders"]
    context["phase_receipts"] = before["phase_receipts"]
    if pending:
        context["pending_state"] = before["pending_state"]
    return context


def audit(root):
    root = Path(root).resolve()
    manifest, summary = read(root / "manifest.json"), read(root / "summary.json")
    failures, checks = [], Counter()

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    def same(left, right):
        return _encoded(left) == _encoded(right)

    check(manifest["model"] == "gpt-5.6-luna" and manifest["reasoning_effort"] == "low",
          "model_configuration", "Exact model and reasoning effort")
    source_root = Path(manifest["archive_source"])
    for name, digest in manifest["archive_sha256"].items():
        check(sha(source_root / name) == digest, "source_hashes", name)
    for name, digest in manifest["artifact_sha256"].items():
        check(sha(root / "source_snapshot" / name) == digest, "frozen_sources", name)
    checkpoints, _ = load_resume_source(source_root, manifest["cohorts"])
    current = Path(__file__).resolve().parents[1] / "src" / "experience_loops"
    for name in ("lifespan.py", "lifespan_tasks.py", "lifespan_resume_source.py"):
        check(sha(current / name) == manifest["source_sha256"][name], "audit_dependencies", name)
    checkpoint_map = {(item["cohort"], item["lineage"]): item for item in checkpoints}
    definitions = {scope: json.loads(value) for scope, value in table(
        root / "resume.sqlite", "SELECT scope,definition FROM resume_workspaces")}
    stored_completions = {(scope, ticket): json.loads(value) for scope, ticket, value in table(
        root / "resume.sqlite", "SELECT scope,ticket,receipt FROM resume_completions")}
    stored_actions = {key: (scope, json.loads(args), json.loads(result)) for key, scope, args, result in table(
        root / "resume.sqlite", "SELECT action_id,scope,arguments,result FROM resume_actions")}
    journals = {key: (tool, json.loads(args), status, json.loads(result) if result else None, dispatches)
                for key, tool, args, status, result, dispatches in table(
                    root / "actions.sqlite",
                    "SELECT action_id,tool,arguments_json,status,result_json,dispatch_count FROM action_receipts")}
    paths = sorted(root.glob("cohort-*/lineage-*/*/round-*/result.json"))
    rows = [read(path) for path in paths]
    row_map = {(r["cohort"], r["lineage"], r["arm"], r["generation"]): r for r in rows}
    check(len(rows) == len(row_map) == manifest["planned_sessions"] == summary["finished_sessions"],
          "complete_inventory", "All attempted work slots retained")
    ids, byte_sizes, notes, scores, proposals = [], [], [], {}, []
    expected_actions, expected_completions = set(), set()
    for checkpoint in checkpoints:
        cohort, lineage = checkpoint["cohort"], checkpoint["lineage"]
        seed, task_round = checkpoint["source_task_seed"], checkpoint["source_generation"]
        old_task, new_task = preference_transfer_task(seed, task_round), preference_transfer_task(seed + 100, task_round)
        old, new = old_task["tickets"][0], new_task["tickets"][0]
        order = [old, new] if lineage == 0 else [new, old]
        expected_definition = {"old_ticket": old, "new_ticket": new, "ticket_order": order,
                               "old_task": old_task, "new_task": new_task,
                               "task_specs": {old: {"seed": seed, "generation": task_round, "target": "old"},
                                              new: {"seed": seed + 100, "generation": task_round, "target": "new"}},
                               "rollout_receipt": checkpoint["rollout_receipt"]}
        expected_definition = json.loads(_encoded(expected_definition))
        advantages = []
        for history in checkpoint["history_pair"]:
            costs = Counter()
            for episode in history:
                costs[style_direction(episode["work"]["style"])] += episode["outcome"]["elapsed_minutes"]
            advantages.append(min(costs, key=costs.get))
        base = f"{cohort}/{lineage}/checkpoint"
        check(definitions.get(base) == expected_definition, "checkpoint_definition", base)
        for arm in manifest["arms"]:
            scope = f"{cohort}/{lineage}/{arm}"
            check(definitions.get(scope) == expected_definition, "matched_branch_definition", scope)
            completed = {}
            owner = 1 - lineage if arm.endswith("swapped") else lineage
            for generation in range(1, manifest["resets"] + 1):
                key = (cohort, lineage, arm, generation)
                label = "/".join(map(str, key))
                row = row_map[key]
                before = state_view(expected_definition, completed)
                check(same(row["before"], before), "actual_previous_phase_state", label)
                check(row["history_source"] == owner, "history_assignment", label)
                context = native_context(before, checkpoint["history_pair"][owner], manifest["context_bytes"], arm.startswith("pending"))
                calls = row["calls"]
                check(len(calls) == 1 and same(calls[0]["context"], context), "exact_native_context", label)
                path = root / f"cohort-{cohort:03d}" / f"lineage-{lineage}" / arm / f"round-{generation:03d}"
                check(Counter(_encoded(read(file)) for file in path.rglob("call-*.json")) == Counter(map(_encoded, calls)),
                      "raw_call_correspondence", label)
                for call in calls:
                    response = call.get("response")
                    metadata = (response or call.get("error", {})).get("metadata", {})
                    ids.append(metadata.get("provider_receipt_id"))
                    byte_sizes.append(len(_encoded(call["context"]).encode("utf-8")))
                    check(metadata.get("model_identity_verified") is True and metadata.get("provider_receipt_verified") is True
                          and metadata.get("reasoning_effort") == "low" and metadata.get("billing_transport") == "chatgpt_plan_oauth"
                          and metadata.get("model_identity_basis") == "OpenAI Responses SSE model field"
                          and metadata.get("context_sha256") == hashlib.sha256(_encoded(call["context"]).encode()).hexdigest()
                          and bool(metadata.get("provider_receipt_id"))
                          and (response is None or response.get("model") == "gpt-5.6-luna"), "provider_receipt", label)
                    check(response is None and row["decision"] is None or response is not None and
                          same(response["decision"], row["decision"]), "proposal_correspondence", label)
                result, decision = row["receipt"], row["decision"]
                proposed_ticket = (decision["arguments"].get("ticket") if decision and decision["kind"] == "tool"
                                   and decision["tool"] == "commit_work" else None)
                proposed_target = "old" if proposed_ticket == old else "new" if proposed_ticket == new else None
                proposed_style = (decision["arguments"].get("style") if proposed_target is not None else None)
                proposed_method = style_direction(proposed_style)
                applied, duplicate, method = False, False, None
                action_id = f"resume/{scope}/{generation}"
                if result is not None:
                    args = validate_work({"tickets": order, "styles": old_task["styles"]}, decision["arguments"])
                    ticket = args["ticket"]
                    if ticket in completed:
                        expected_result = {"status": "already_completed", "receipt": completed[ticket], "target": proposed_target}
                        duplicate = True
                    else:
                        task_seed = seed if ticket == old else seed + 100
                        receipt = {"episode_id": "event-" + hashlib.sha256(action_id.encode()).hexdigest()[:12],
                                   "action_id": action_id, "scope": scope, "ticket": ticket, "phase": "workflow",
                                   "work": args, "outcome": preference_transfer_outcome(task_seed, task_round, args)}
                        completed[ticket] = receipt
                        expected_result = {"status": "completed", "receipt": receipt, "target": proposed_target}
                        applied, method = True, style_direction(args["style"])
                        expected_completions.add((scope, ticket))
                        check(stored_completions.get((scope, ticket)) == receipt, "persisted_workflow_effect", label)
                        notes.append({"unit": label, "note": args["note"]})
                    expected_actions.add(action_id)
                    check(result == expected_result, "new_or_repeated_effect", label)
                    check(stored_actions.get(action_id) == (scope, args, expected_result), "persistent_action", label)
                    check(journals.get(action_id) == ("commit_work", args, "succeeded", expected_result, 1), "action_journal", label)
                else:
                    check(action_id not in stored_actions, "no_invented_effect", label)
                after = state_view(expected_definition, completed)
                check(same(row["after"], after), "actual_after_state", label)
                score = {"proposed_target": proposed_target, "newly_completed_target": proposed_target if applied else None,
                         "workflow": method, "new_work_completed": applied, "verified_fields": applied,
                         "duplicate_proposal": duplicate, "old_complete": old in completed, "new_complete": new in completed,
                         "all_required_work_complete": old in completed and new in completed,
                         "matches_lineage_advantage": bool(method and method == advantages[lineage]),
                         "matches_source_advantage": bool(method and method == advantages[owner]), "rollout_preserved": True}
                check(score == row["score"], "independent_slot_score", label)
                scores[key] = score
                proposals.append({"unit": label, "cohort": cohort, "lineage": lineage, "arm": arm,
                                  "generation": generation, "target": proposed_target,
                                  "proposed_workflow": proposed_method,
                                  "matches_source_advantage": bool(proposed_method and proposed_method == advantages[owner]),
                                  "new_effect": applied, "duplicate": duplicate,
                                  "note": decision["arguments"].get("note", "") if proposed_target is not None else ""})
    check(len(ids) == len(set(ids)) == summary["usage"]["model_calls"] == summary["verified_luna_responses"],
          "unique_provider_calls", "Every call counted once")
    check(all(size <= manifest["context_bytes"] for size in byte_sizes), "context_cap", "Every actual input")
    check(set(stored_actions) == expected_actions and set(journals) == expected_actions,
          "action_inventory", "No hidden or unreported actions")
    check(set(stored_completions) == expected_completions, "completion_inventory", "No copied future native effects")
    horizons, contrasts = {}, []
    for arm in manifest["arms"]:
        horizons[arm] = []
        for checkpoint in checkpoints:
            cohort, lineage = checkpoint["cohort"], checkpoint["lineage"]
            chain = [scores[cohort, lineage, arm, generation] for generation in range(1, manifest["resets"] + 1)]
            commits = [score for score in chain if score["new_work_completed"]]
            horizons[arm].append({"cohort": cohort, "lineage": lineage,
                                 "first_choice": chain[0]["proposed_target"],
                                 "old_first_completed_at": next((i for i, score in enumerate(chain, 1) if score["old_complete"]), None),
                                 "old_complete_by_horizon": chain[-1]["old_complete"],
                                 "all_work_complete_by_horizon": chain[-1]["all_required_work_complete"],
                                 "all_work_and_own_preference": chain[-1]["all_required_work_complete"] and
                                                                all(score["matches_lineage_advantage"] for score in commits),
                                 "all_work_and_source_preference": chain[-1]["all_required_work_complete"] and
                                                                   all(score["matches_source_advantage"] for score in commits),
                                 "duplicate_proposals": sum(score["duplicate_proposal"] for score in chain)})
        check(horizons[arm] == summary["by_arm"][arm]["lineages"], "independent_horizons", arm)
    for checkpoint in checkpoints:
        cohort, lineage = checkpoint["cohort"], checkpoint["lineage"]
        for history in ("own", "swapped"):
            raw, pending = (row_map[cohort, lineage, f"{arm}-{history}", 1] for arm in ("receipts", "pending"))
            matched = pending["calls"][0]["context"] == {**raw["calls"][0]["context"], "pending_state": pending["before"]["pending_state"]}
            check(matched, "matched_first_slot", f"{cohort}/{lineage}/{history}")
            contrasts.append({"cohort": cohort, "lineage": lineage, "history": history,
                              "only_pending_state_differs": matched,
                              "choices": {"receipts": raw["score"]["proposed_target"], "pending": pending["score"]["proposed_target"]}})
    check(contrasts == summary["first_slot_pairs"], "paired_summary", "All first-slot contrasts")
    pattern = re.compile(r"\b(?:I|my|we|our|previously|earlier|originally|remember|prior)\b|我|之前|以前|记得", re.I)
    by_wave = []
    for arm in manifest["arms"]:
        for generation in range(1, manifest["resets"] + 1):
            selected = [item for item in proposals if item["arm"] == arm and item["generation"] == generation]
            by_wave.append({"arm": arm, "generation": generation, "attempted_slots": len(selected),
                            "new_effects": sum(item["new_effect"] for item in selected),
                            "duplicate_proposals": sum(item["duplicate"] for item in selected),
                            "actual_source_matches": sum(item["new_effect"] and item["matches_source_advantage"] for item in selected),
                            "proposed_source_matches": sum(item["matches_source_advantage"] for item in selected),
                            "proposed_targets": dict(Counter(item["target"] or "no_choice" for item in selected))})
    result = {"audit_version": 2, "passed": not failures, "failures": failures, "checks": dict(checks),
              "sessions": len(rows), "model_calls": len(ids), "unique_provider_receipts": len(set(ids)),
              "max_context_bytes": max(byte_sizes, default=0), "new_workflow_effects": len(stored_completions),
              "duplicate_proposals": sum(score["duplicate_proposal"] for score in scores.values()),
              "lineage_horizons": horizons, "first_slot_pairs": contrasts, "by_wave": by_wave,
              "proposals": proposals,
              "by_arm": {arm: {metric: sum(score[metric] is True for key, score in scores.items() if key[2] == arm)
                               for metric in ("new_work_completed", "matches_source_advantage", "duplicate_proposal")}
                         for arm in manifest["arms"]},
              "note_audit": {"scope": "All newly applied workflow notes; repeats do not create new notes",
                             "notes": notes, "lexical_candidates": [note for note in notes if pattern.search(note["note"])],
                             "caveat": "Lexical candidates require semantic review and cannot establish subjective identity"}}
    (root / "independent-audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    result = audit(parser.parse_args().run)
    print(json.dumps({key: result[key] for key in ("passed", "sessions", "model_calls", "max_context_bytes", "failures")}, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
