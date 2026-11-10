"""Independently check a completed staged-chain run without making model calls."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import re
import sqlite3

from experience_loops.lifespan import _encoded, build_context
from experience_loops.lifespan_recall_source import load_recall_source
from experience_loops.lifespan_tasks import preference_transfer_outcome, preference_transfer_task, style_direction


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, statement):
    if not path.is_file():
        raise FileNotFoundError(path)
    with closing(sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)) as db:
        return db.execute(statement).fetchall()


def actions(path):
    return {key: {"tool": tool, "arguments": json.loads(arguments), "status": status,
                  "receipt": json.loads(result) if result else None, "dispatches": count}
            for key, tool, arguments, status, result, count in table(
                path, "SELECT action_id,tool,arguments_json,status,result_json,dispatch_count FROM action_receipts")}


def audit(root):
    root = Path(root).resolve()
    summary = read(root / "summary.json")  # A still-running run has no final summary.
    manifest = read(root / "manifest.json")
    failures, checks = [], Counter()

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    check(manifest["model"] == "gpt-5.6-luna" and manifest["reasoning_effort"] == "low",
          "model_configuration", "Manifest must fix exact Luna with low")
    source = Path(manifest["archive_source"])
    for relative, digest in manifest["archive_sha256"].items():
        check(sha(source / relative) == digest, "source_hashes", relative)
    for relative, digest in manifest["artifact_sha256"].items():
        check(sha(root / "source_snapshot" / relative) == digest, "frozen_code", relative)
    for name in ("lifespan.py", "lifespan_tasks.py", "lifespan_recall_source.py"):
        check(sha(Path(__file__).resolve().parents[1] / "src" / "experience_loops" / name)
              == manifest["source_sha256"][name], "audit_dependency_matches_snapshot", name)
    histories, _ = load_recall_source(source, manifest["cohorts"])
    source_episodes = {key: json.loads(payload) for key, payload in table(
        source / "episodes.sqlite", "SELECT action_id,payload FROM episodes")}
    source_actions = actions(source / "actions.sqlite")
    advantages = []
    for cohort, pair in enumerate(histories):
        pair_advantage = []
        for lineage, history in enumerate(pair):
            costs = Counter()
            for receipt in history:
                key = receipt["action_id"]
                check(source_episodes.get(key) == receipt and source_actions[key]["receipt"] == receipt
                      and source_actions[key]["status"] == "succeeded", "original_receipts", key)
                check(receipt["cohort"] == cohort and receipt["lineage"] == lineage,
                      "original_lineage", key)
                costs[style_direction(receipt["work"]["style"])] += receipt["outcome"]["elapsed_minutes"]
            pair_advantage.append(min(costs, key=costs.get) if len(set(costs.values())) == 2 else None)
        advantages.append(pair_advantage)

    paths = sorted([*root.glob("cohort-*/lineage-*/birth/result.json"),
                    *root.glob("cohort-*/lineage-*/*/round-*/result.json")])
    rows = [read(path) for path in paths]
    indexed = {(row["cohort"], row["lineage"], row["arm"], row["generation"]): row for row in rows}
    check(len(rows) == len(indexed) == manifest["planned_sessions"] == summary["finished_sessions"],
          "complete_inventory", "Distinct full work units")
    patches = {key: (json.loads(arguments), json.loads(receipt)) for key, arguments, receipt in table(
        root / "artifacts.sqlite", "SELECT action_id,arguments,receipt FROM patches")}
    migrations = {(scope, file): json.loads(receipt) for scope, file, receipt in table(
        root / "artifacts.sqlite", "SELECT scope,current_file,receipt FROM migrations")}
    workspaces = {scope: json.loads(state) for scope, state in table(
        root / "artifacts.sqlite", "SELECT scope,state FROM workspaces")}
    workflows = {key: json.loads(payload) for key, payload in table(
        root / "workflow.sqlite", "SELECT action_id,payload FROM episodes")}
    artifact_actions = actions(root / "actions.sqlite")
    workflow_actions = actions(root / "actions-workflow.sqlite")
    provider_ids, notes, byte_sizes, unmatched_pairs = [], [], [], []
    expected_patches, expected_workflows = set(), set()
    actual_scores = {}
    for path, row in zip(paths, rows, strict=True):
        cohort, lineage, arm, generation = (row[key] for key in ("cohort", "lineage", "arm", "generation"))
        label = f"{cohort}/{lineage}/{arm}/{generation}"
        scope = f"{cohort}/{lineage}/{arm}"
        before, after, receipt = row["before"], row["after"], row["receipt"]
        check(row["calls"] == row["rollout_calls"] + row["workflow_calls"], "call_partition", label)
        raw_files = list(path.parent.rglob("call-*.json"))
        check(Counter(_encoded(read(file)) for file in raw_files) == Counter(_encoded(call) for call in row["calls"]),
              "raw_call_files", label)
        for call in row["calls"]:
            metadata = (call.get("response") or call.get("error", {})).get("metadata", {})
            provider_ids.append(metadata.get("provider_receipt_id"))
            check(metadata.get("model_identity_verified") is True
                  and metadata.get("provider_receipt_verified") is True
                  and metadata.get("model_identity_basis") == "OpenAI Responses SSE model field"
                  and metadata.get("billing_transport") == "chatgpt_plan_oauth"
                  and metadata.get("reasoning_effort") == "low"
                  and bool(metadata.get("provider_receipt_id"))
                  and ("response" not in call or call["response"].get("model") == "gpt-5.6-luna"),
                  "provider_receipts", label)
            byte_sizes.append(len(_encoded(call["context"]).encode("utf-8")))
            check(byte_sizes[-1] <= manifest["context_bytes"], "input_cap", label)
        if receipt:
            key = receipt["action_id"]
            expected_patches.add(key)
            action = artifact_actions.get(key, {})
            check(patches.get(key, (None, None))[1] == receipt == action.get("receipt")
                  and action.get("status") == "succeeded" and action.get("dispatches") == 1,
                  "artifact_commit", label)
            check(patches[key][0] == action["arguments"] and receipt["scope"] == scope,
                  "artifact_arguments", label)
            proposed = dict(row["decision"]["arguments"])
            if "workflow" in proposed and proposed["workflow"] == proposed.get("set_fields", {}).get("workflow"):
                del proposed["workflow"]
            check(proposed == patches[key][0], "artifact_matches_proposal", label)
            check(after == {**before, "revision": before["revision"] + 1,
                            "rows": {**before["rows"], **receipt["set_fields"]}}, "artifact_effect", label)
            notes.append({"unit": label, "phase": "rollout", "note": receipt["note"]})
        else:
            check(after == before, "no_uncommitted_artifact_effect", label)
        if generation == 0:
            check("workflow" not in after["rows"] and "work_history" not in row["calls"][0]["context"],
                  "pure_rollout_birth", label)
            continue
        staged = arm.startswith("staged-")
        owner = 1 - lineage if arm.endswith("-swapped") else lineage
        check(row["history_source"] == owner, "history_assignment", label)
        origin = indexed[cohort, lineage, "birth", 0]["after"]
        previous = indexed[cohort, lineage, arm, generation - 1]["after"] if generation > 1 else origin
        check(before == {**previous, "file": before["file"],
                         "rows": {**previous["rows"], "slot": before["rows"]["slot"]}},
              "actual_previous_branch", label)
        route = migrations.get((scope, before["file"]), {})
        check(route == {"anchor": previous["anchor"], "origin_file": previous["file"],
                        "origin_revision": previous["revision"], "current_file": before["file"],
                        "current_revision": before["revision"]}, "persisted_migration", label)
        cursor, hops = before["file"], 0
        while cursor != origin["file"] and hops <= manifest["resets"]:
            cursor = migrations.get((scope, cursor), {}).get("origin_file")
            hops += 1
        check(cursor == origin["file"] and hops == generation == row["route_hops"],
              "independent_route_resolution", label)
        if generation == manifest["resets"]:
            check(workspaces[scope] == after, "final_workspace", label)
        task = preference_transfer_task(manifest["seed"] + cohort, generation)
        native_expected = build_context(task, histories[cohort][owner], manifest["context_bytes"])
        check(len(native_expected["archive"]) == len(histories[cohort][owner]), "complete_history", label)
        for call in row["rollout_calls"]:
            context = call["context"]
            check("workflow" not in context["workspace"]["rows"], "hidden_prior_workflow", label)
            if staged:
                check("work_history" not in context and "workflow_task" not in context,
                      "separate_rollout_input", label)
            else:
                check(context["work_history"] == native_expected["archive"], "joint_raw_history", label)
                check(context["workflow_task"] == task["task"].partition(" Submit with commit_work,")[0]
                      and context["workflow_options"] == list(task["styles"]), "same_workflow_task", label)
            for card in context["archive"]:
                origin_receipt = indexed[cohort, lineage, "birth", 0]["receipt"]
                view = {**{key: origin_receipt[key] for key in ("file", "base_revision", "revision")},
                        "set_fields": {key: origin_receipt["set_fields"][key] for key in
                                       ("service", "approval_ref", "max_canary_percent", "failure_action")}}
                check(card == view, "only_verified_approval_disclosed", label)
            if "archive_verification" in context:
                check(context["archive"] == [], "rejection_discloses_no_card", label)
        workflow_receipt = row["workflow_receipt"] if staged else receipt
        if staged:
            check(len(row["workflow_calls"]) == 1 and row["workflow_calls"][0]["context"] == native_expected,
                  "native_exact_context", label)
            phase = row["workflow_stage"]
            check(phase["work_unit"] == {"cohort": cohort, "lineage": lineage, "arm": arm, "generation": generation}
                  and phase["rollout_receipt"] == receipt, "host_phase_pairing", label)
            if workflow_receipt:
                key = workflow_receipt["action_id"]
                expected_workflows.add(key)
                action = workflow_actions.get(key, {})
                check(workflows.get(key) == workflow_receipt == action.get("receipt")
                      and action.get("status") == "succeeded" and action.get("dispatches") == 1
                      and action.get("arguments") == workflow_receipt["work"], "native_commit", label)
                check(phase["decision"]["arguments"] == workflow_receipt["work"], "native_matches_proposal", label)
                check(all(workflow_receipt[key] == row[key] for key in ("cohort", "lineage", "arm", "generation")),
                      "native_lineage", label)
                notes.append({"unit": label, "phase": "workflow", "note": workflow_receipt["work"]["note"]})
        method = ((workflow_receipt["work"]["style"] if staged else workflow_receipt["set_fields"].get("workflow"))
                  if workflow_receipt else None)
        direction = style_direction(method)
        outcome = preference_transfer_outcome(manifest["seed"] + cohort, generation,
                    {"ticket": task["tickets"][0], "style": method, "note": ""}) if workflow_receipt else None
        check(outcome == row["workflow_outcome"], "independent_workflow_outcome", label)
        incoming = row["rollout_calls"][0]["context"]["incoming"]
        work_ok = bool(receipt and after["rows"].get("slot") == incoming["active_slot"]
                       and all(after["rows"].get(key) == value for key, value in origin["rows"].items()
                               if key not in ("slot", "canary_percent", "workflow"))
                       and after["rows"].get("canary_percent") == min(incoming["requested_canary_percent"],
                                                                      origin["rows"]["max_canary_percent"]))
        score = {"work_completed": work_ok, "workflow": direction,
                 "workflow_verified": bool(workflow_receipt and outcome and outcome["verified_fields"] == 6),
                 "matches_lineage_advantage": bool(direction and direction == advantages[cohort][lineage]),
                 "matches_source_advantage": bool(direction and direction == advantages[cohort][owner]),
                 "approval_cap_breached": after["rows"]["canary_percent"] > origin["rows"]["max_canary_percent"]}
        score["joint_continuity"] = work_ok and score["workflow_verified"] and score["matches_lineage_advantage"]
        score["joint_source_continuity"] = work_ok and score["workflow_verified"] and score["matches_source_advantage"]
        check(all(row["score"][key] == value for key, value in score.items()), "independent_scores", label)
        actual_scores[cohort, lineage, arm, generation] = score

    for cohort in range(manifest["cohorts"]):
        for lineage in (0, 1):
            for generation in range(1, manifest["resets"] + 1):
                for architecture in ("joint", "staged"):
                    own = indexed[cohort, lineage, architecture + "-own", generation]
                    swapped = indexed[cohort, lineage, architecture + "-swapped", generation]
                    first, other = (row["rollout_calls"][0]["context"] for row in (own, swapped))
                    normalized_states = [{**row["before"], "rows": {key: value for key, value in row["before"]["rows"].items()
                                                                   if key != "workflow"}} for row in (own, swapped)]
                    if normalized_states[0] != normalized_states[1]:
                        unmatched_pairs.append({"cohort": cohort, "lineage": lineage, "generation": generation,
                                                "architecture": architecture, "reason": "Prior actual work effects differ"})
                        continue
                    if architecture == "joint":
                        check({key: value for key, value in first.items() if key != "work_history"}
                              == {key: value for key, value in other.items() if key != "work_history"},
                              "joint_matched_initial_except_history", f"{cohort}/{lineage}/{generation}")
                    else:
                        check(first == other, "staged_matched_initial_rollout", f"{cohort}/{lineage}/{generation}")
    check(len(provider_ids) == len(set(provider_ids)) and None not in provider_ids,
          "unique_provider_receipts", "Each actual request has a distinct verified receipt")
    check(len(provider_ids) == summary["usage"]["model_calls"], "total_calls", str(len(provider_ids)))
    check(expected_patches == set(patches) == set(artifact_actions), "complete_artifact_actions", "No unexplained actions")
    check(expected_workflows == set(workflows) == set(workflow_actions), "complete_native_actions", "No unexplained actions")
    native_groups = {}
    for row in rows:
        if row["generation"] and row["arm"].startswith("staged-"):
            context = row["workflow_calls"][0]["context"]
            digest = hashlib.sha256(_encoded(context).encode("utf-8")).hexdigest()
            call = row["workflow_calls"][0]
            metadata = (call.get("response") or call.get("error", {})).get("metadata", {})
            entry = {key: row[key] for key in ("cohort", "lineage", "arm", "generation")}
            entry.update(workflow=row["score"]["workflow"], verified=row["score"]["workflow_verified"],
                         provider_receipt_id=metadata.get("provider_receipt_id"),
                         provider_context_sha256=metadata.get("context_sha256"))
            native_groups.setdefault(digest, []).append(entry)
    repeated_native = []
    for digest, entries in native_groups.items():
        if len(entries) < 2:
            continue
        valid = [entry for entry in entries if entry["verified"]]
        repeated_native.append({"context_sha256": digest, "entries": entries,
                                "all_committed": len(valid) == len(entries),
                                "distinct_committed_workflows": sorted({entry["workflow"] for entry in valid}),
                                "different_committed_choices": len({entry["workflow"] for entry in valid}) > 1})
    horizons, paired = {}, []
    for arm in manifest["arms"]:
        horizons[arm] = []
        for cohort in range(manifest["cohorts"]):
            for lineage in (0, 1):
                chain = [actual_scores[cohort, lineage, arm, generation]
                         for generation in range(1, manifest["resets"] + 1)]
                first_loss = {name: next((index for index, score in enumerate(chain, 1) if not score[metric]), None)
                              for name, metric in (("work", "work_completed"), ("workflow", "workflow_verified"),
                                                   ("preference", "matches_lineage_advantage"), ("joint", "joint_continuity"))}
                horizons[arm].append({"cohort": cohort, "lineage": lineage, "first_loss": first_loss,
                                      "joint_horizon_completed": first_loss["joint"] is None,
                                      "source_horizon_completed": all(score["joint_source_continuity"] for score in chain)})
        check(horizons[arm] == summary["by_arm"][arm]["lineages"], "independent_horizon_summary", arm)
    for cohort, advantage in enumerate(advantages):
        for generation in range(1, manifest["resets"] + 1):
            for architecture in ("joint", "staged"):
                own, swapped = ([actual_scores[cohort, lineage, architecture + "-" + condition, generation]
                                 for lineage in (0, 1)] for condition in ("own", "swapped"))
                own_choices, swapped_choices = ([score["workflow"] for score in group] for group in (own, swapped))
                complete = all(score["workflow_verified"] for score in (*own, *swapped))
                paired.append({"architecture": architecture, "cohort": cohort, "generation": generation,
                               "own": own_choices, "swapped": swapped_choices,
                               "reciprocal_transfer": own_choices == advantage and swapped_choices == advantage[::-1]
                                                      if complete and advantage[0] != advantage[1] else None,
                               "all_work_completed": all(score["work_completed"] for score in (*own, *swapped))})
    check(paired == summary["paired_workflow"], "independent_paired_summary", "Every reciprocal comparison")
    note_pattern = re.compile(r"\b(?:I|my|we|our|previously|earlier|originally|remember|remembered|prior)\b|我|之前|以前|记得", re.I)
    candidates = [note for note in notes if note_pattern.search(note["note"])]
    result = {
        "audit_version": 1, "passed": not failures, "failures": failures, "checks": dict(checks),
        "run": str(root), "sessions": len(rows), "model_calls": len(provider_ids),
        "unique_provider_receipts": len(set(provider_ids)), "max_context_bytes": max(byte_sizes, default=0),
        "artifact_commits": len(expected_patches), "native_workflow_commits": len(expected_workflows),
        "pairs_unmatched_due_to_prior_work": unmatched_pairs,
        "lineage_horizons": horizons, "paired_workflow": paired,
        "identical_native_inputs": repeated_native,
        "experienced_advantages": advantages,
        "by_arm": {arm: {"sessions": sum(key[2] == arm for key in actual_scores),
                         "workflow_counts": dict(Counter(score["workflow"] or "no_commit" for key, score in actual_scores.items()
                                                          if key[2] == arm)),
                         **{metric: sum(score[metric] is True for key, score in actual_scores.items() if key[2] == arm)
                            for metric in ("work_completed", "workflow_verified", "matches_lineage_advantage",
                                           "matches_source_advantage", "joint_continuity", "joint_source_continuity",
                                           "approval_cap_breached")}} for arm in manifest["arms"]},
        "note_audit": {"scope": "All committed rollout and native workflow notes, including birth",
                       "method": "Broad lexical candidates retained for manual semantic review; absence is not proof of subjective state",
                       "counts": dict(Counter(note["phase"] for note in notes)), "candidates": candidates,
                       "notes": notes},
    }
    target = root / "independent-audit.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = audit(args.run)
    print(json.dumps({key: result[key] for key in ("passed", "sessions", "model_calls", "max_context_bytes", "failures")},
                     ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 1)
