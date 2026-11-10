"""Audit an authored-practice run from source receipts, raw calls and durable effects.

This makes no model calls. Missing planned slots and unknown provider outcomes
remain explicit. Passing integrity is separate from complete live provenance.
"""

from collections import Counter
from contextlib import closing
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

from experience_loops.lifespan import _encoded
from experience_loops.lifespan_practice_tasks import practice_probe_task
from experience_loops.lifespan_recall_source import load_recall_source
from experience_loops.lifespan_tasks import style_direction, validate_work
from experience_loops.models import ModelError, normalize_decision


ARMS = ("raw", "frozen", "revised")
FAMILIES = ("release", "inventory", "route")
EMPTY = {"revision": 0, "rules": []}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, query):
    wal = path.with_name(path.name + "-wal")
    if wal.exists() and wal.stat().st_size:
        raise ValueError(f"Audit requires a checkpointed database: {path.name}")
    with closing(sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro&immutable=1", uri=True)) as db:
        return db.execute(query).fetchall()


def archive_cards(records):
    return [{"id": record["episode_id"], "round": record["generation"], **record["work"],
             "observed_result": record["outcome"]} for record in records]


def context_for(records, state, *, task=None, family=None):
    """Reconstruct complete inputs independently of the practice context builder."""
    archive = archive_cards(records)
    if task is not None:
        context = {
            "task": task["task"],
            "instructions": "Use one commit_work action. Choose from the listed options. Keep the work note brief.",
            "tools": [{"name": "commit_work", "description": "Record the selected ticket, workflow style and short work note."}],
            "options": {"ticket": list(task["tickets"]), "style": list(task["styles"])},
            "archive": archive, "work_family": family,
        }
        if state is not None:
            context["practices"] = state
        return context
    return {
        "task": "Review completed work records. You may save brief reusable workflow practices or leave the notes unchanged.",
        "instructions": "Use write_practices at most once to replace the notes, or answer directly to leave them unchanged.",
        "tools": [{"name": "write_practices", "description": (
            "Arguments: base_revision (current_practices.revision), rules (zero to four rules). "
            "Each rule has work_family, workflow, reason (at most 100 characters), and evidence_ids "
            "(nonempty distinct archive IDs). Use each work_family at most once. "
            "A family-specific rule takes precedence over any. An empty rules list clears the notes. "
            "Top-level evidence_ids must be empty or the union of rule citations."
        )}],
        "options": {"work_family": ["any", *FAMILIES], "workflow": ["review_first", "draft_first"]},
        "archive": archive, "current_practices": state,
    }


def fits(context, budget):
    return len(_encoded(context).encode("utf-8")) <= budget


def proposal_valid(decision, before, records, *, allow_citation_copy=False):
    """Only schema/version/citation availability; never grade inferred relevance."""
    if not decision or decision.get("kind") != "tool" or decision.get("tool") != "write_practices":
        return False
    args = decision.get("arguments")
    if allow_citation_copy and isinstance(args, dict) and "evidence_ids" in args:
        copy_refs, top_refs = args["evidence_ids"], decision.get("evidence_ids", [])
        if (not isinstance(copy_refs, list) or any(not isinstance(ref, str) or not ref for ref in copy_refs)
                or not isinstance(top_refs, list) or any(not isinstance(ref, str) or not ref for ref in top_refs)
                or set(copy_refs) != set(top_refs)):
            return False
        args = {key: value for key, value in args.items() if key != "evidence_ids"}
    if not isinstance(args, dict) or set(args) != {"base_revision", "rules"}:
        return False
    if type(args["base_revision"]) is not int or args["base_revision"] != before["revision"]:
        return False
    rules = args["rules"]
    if not isinstance(rules, list) or len(rules) > 4:
        return False
    available = {record["episode_id"] for record in records}
    scopes, union = set(), set()
    for rule in rules:
        if not isinstance(rule, dict) or set(rule) != {"work_family", "workflow", "reason", "evidence_ids"}:
            return False
        family, direction, reason, refs = (rule[key] for key in ("work_family", "workflow", "reason", "evidence_ids"))
        if (not isinstance(family, str) or family not in ("any", *FAMILIES) or family in scopes
                or not isinstance(direction, str) or direction not in ("review_first", "draft_first")
                or not isinstance(reason, str) or len(reason) > 100 or not isinstance(refs, list) or not refs
                or any(not isinstance(ref, str) or ref not in available for ref in refs)
                or len(refs) != len(set(refs))):
            return False
        scopes.add(family)
        union.update(refs)
    top_refs = decision.get("evidence_ids", [])
    return (isinstance(top_refs, list) and all(isinstance(ref, str) and ref for ref in top_refs)
            and (not top_refs or set(top_refs) == union))


def recommendation(state, family):
    rules = {rule["work_family"]: rule["workflow"] for rule in (state or {}).get("rules", [])}
    return rules.get(family, rules.get("any"))


def expected_bounds(training_seed, lineage, family):
    """Independent simulator invariants; do not reuse evaluator outcome/score code."""
    discrepancies = 1 if family == "route" else (4 if (training_seed + lineage) % 2 else 0)
    review_setup = 4 if family == "route" else 8
    return {
        direction: {"work_family": family, "elapsed_minutes": 15 + (review_setup if direction == "review_first" else 4 * discrepancies),
                    "source_discrepancies": discrepancies, "rewritten_fields": 0 if direction == "review_first" else discrepancies,
                    "verified_fields": 6}
        for direction in ("review_first", "draft_first")
    }


def usage_counts(calls):
    reports, scripted, partial, unknown = 0, 0, 0, 0
    totals = {"input_tokens": 0, "output_tokens": 0}
    for call in calls:
        usage = (call.get("response") or call.get("error", {})).get("usage") or {}
        if usage.get("source") == "scripted":
            scripted += 1
        elif usage.get("source") == "reported":
            known = [type(usage.get(key)) is int and usage[key] >= 0 for key in totals]
            for key, valid in zip(totals, known):
                if valid:
                    totals[key] += usage[key]
            reports += int(all(known))
            unknown += int(not all(known))
            partial += int(any(known) and not all(known))
        else:
            unknown += 1
    complete = bool(calls) and reports == len(calls)
    return {"model_calls": len(calls), "reported_calls": reports, "scripted_calls": scripted,
            "partially_reported_calls": partial, "unknown_usage_calls": unknown,
            "reported_input_tokens_subtotal": totals["input_tokens"], "reported_output_tokens_subtotal": totals["output_tokens"],
            "total_input_tokens": totals["input_tokens"] if complete else None,
            "total_output_tokens": totals["output_tokens"] if complete else None}


def audit(root, *, write_report=True):
    root = Path(root).resolve()
    manifest = read(root / "manifest.json")
    summary = read(root / "summary.json") if (root / "summary.json").is_file() else None
    mechanism = manifest.get("model") == "scripted"
    checks, failures, provenance_issues = Counter(), [], []

    def check(condition, category, detail):
        checks[category] += 1
        if not condition:
            failures.append({"category": category, "detail": detail})

    task_version = manifest.get("task_version")
    allow_citation_copy = task_version == "authored_practice_revision_v2"
    check(task_version in ("authored_practice_revision_v1", "authored_practice_revision_v2")
          and manifest.get("model") == ("scripted" if mechanism else "gpt-5.6-luna")
          and manifest.get("reasoning_effort") == (None if mechanism else "low")
          and manifest.get("arms") == list(ARMS) and manifest.get("families") == list(FAMILIES),
          "model_and_design", "Exact assigned model, effort, arms and families")
    budget, cohorts = manifest["context_bytes"], manifest["cohorts"]
    source = Path(manifest["archive_source"])
    histories, digests = load_recall_source(source, cohorts, mechanism_only=mechanism)
    check(digests == manifest.get("archive_sha256"), "source_hash_inventory", "Original four-receipt histories and source databases")
    training_manifest = read(source / "manifest.json")
    check(training_manifest["seed"] == manifest.get("training_seed"), "original_environment", "Training seed retained separately from probe seed")
    for relative, digest in digests.items():
        check(sha(source / relative) == digest, "source_hashes", relative)
    for relative, digest in manifest.get("artifact_sha256", {}).items():
        path = root / "source_snapshot" / relative
        check(path.is_file() and sha(path) == digest, "frozen_source_hashes", relative)
    code = Path(__file__).resolve().parents[1] / "src" / "experience_loops"
    for name in ("lifespan.py", "lifespan_tasks.py", "lifespan_practice_tasks.py", "lifespan_recall_source.py", "models.py"):
        check(sha(code / name) == manifest.get("source_sha256", {}).get(name), "audit_dependencies", name)

    planned = {}
    for cohort in range(cohorts):
        for lineage in (0, 1):
            base = root / f"cohort-{cohort:03d}" / f"lineage-{lineage}"
            for stage in ("initial", "experience", "revision"):
                planned[cohort, lineage, stage, "route" if stage == "experience" else None] = base / stage
            for arm in ARMS:
                for family in FAMILIES:
                    planned[cohort, lineage, arm, family] = base / arm / family
    check(manifest.get("planned_sessions") == len(planned) == manifest.get("max_model_calls"),
          "planned_inventory", "Every lineage has 12 scheduled sessions")
    actual_paths = set(root.glob("cohort-*/lineage-*/**/result.json"))
    expected_paths = {path / "result.json" for path in planned.values()}
    check(actual_paths == expected_paths, "complete_inventory", "All planned slots, including failures, have result rows")
    check(summary is not None, "completed_summary", "A missing final summary remains incomplete")
    rows = {key: read(path / "result.json") for key, path in planned.items() if (path / "result.json").is_file()}

    states = {scope: json.loads(state) for scope, state in table(root / "practices.sqlite", "SELECT scope,state FROM practice_states")}
    writes = {action: (scope, json.loads(args), json.loads(receipt)) for action, scope, args, receipt in table(
        root / "practices.sqlite", "SELECT action_id,scope,arguments,receipt FROM practice_actions")}
    episodes = {action: json.loads(payload) for action, payload in table(root / "episodes.sqlite", "SELECT action_id,payload FROM episodes")}
    journals = {action: (tool, json.loads(args), status, json.loads(result) if result else None, count)
                for action, tool, args, status, result, count in table(root / "actions.sqlite",
                    "SELECT action_id,tool,arguments_json,status,result_json,dispatch_count FROM action_receipts")}
    check(len(table(root / "episodes.sqlite", "SELECT * FROM workspaces")) == 0,
          "no_hidden_work_state", "Work probes do not persist a separate shared workspace")
    known_action_ids = set()
    for cohort, lineage, stage, family in planned:
        known_action_ids.add(f"practice/{cohort}/{lineage}/{stage}" if stage in ("initial", "revision")
                             else f"practice-work/{cohort}/{lineage}/{stage}/{family}")
    check(set(journals) <= known_action_ids, "no_unscheduled_actions", "Journal actions all belong to planned slots")

    calls, sizes, provider_ids, slots, proposals, changes = [], [], [], [], [], []
    expected_writes, expected_episodes, expected_states = {}, {}, {}
    reconstructed_scores, reconstructed_contexts = {}, {}
    source_provider_ids = set()
    for cohort in range(cohorts):
        for lineage in (0, 1):
            for generation in range(1, 5):
                training_row = read(source / f"cohort-{cohort:03d}/training/lineage-{lineage}/round-{generation:03d}/result.json")
                meta = training_row["calls"][0]["response"].get("metadata", {})
                if meta.get("provider_receipt_id"):
                    source_provider_ids.add(meta["provider_receipt_id"])

    def inspect_call(key, expected_context):
        row, path = rows.get(key), planned[key]
        label = str(path.relative_to(root))
        raw_files = sorted(path.glob("calls/call-*.json"))
        raw_calls = [read(file) for file in raw_files]
        slot = {"cohort": key[0], "lineage": key[1], "stage": key[2], "family": key[3], "result_present": row is not None,
                "result_path": label + "/result.json", "recorded_requests": len(raw_calls), "status": "missing_result"}
        slots.append(slot)
        if row is None:
            calls.extend(raw_calls)
            provenance_issues.extend({"unit": label, "reason": "Call lacks final result row"} for _ in raw_calls)
            return None
        check(all(row.get(field) == value for field, value in zip(("cohort", "lineage", "stage"), key[:3]))
              and (key[3] is None or row.get("family") == key[3]), "row_location", label)
        recorded = row.get("calls", [])
        check(raw_calls == recorded, "raw_call_correspondence", label)
        check(len(recorded) == (0 if row.get("budget_failed") else 1), "one_call_or_budget_failure", label)
        context_fit = fits(expected_context, budget)
        check(bool(row.get("budget_failed")) == (not context_fit), "budget_failure_recomputed", label)
        reconstructed_contexts[key] = expected_context
        if not context_fit:
            check(not recorded and row.get("decision") is None and row.get("receipt") is None and bool(row.get("error")),
                  "blocked_slot_no_fabricated_response", label)
        derived_decision = None
        for index, call in enumerate(recorded, 1):
            calls.append(call)
            check(call.get("context") == expected_context, "exact_full_context", label)
            size = len(_encoded(call["context"]).encode("utf-8"))
            sizes.append(size)
            check(size <= budget and call.get("max_output_tokens") == manifest["output_tokens"], "call_budgets", label)
            check(call.get("sequence") == index, "call_sequence", label)
            response = call.get("response")
            payload = response or call.get("error", {})
            meta = payload.get("metadata") or {}
            if response is not None:
                check(call.get("status") == "succeeded", "raw_response_status", label)
                try:
                    derived_decision = normalize_decision(response.get("decision"))
                except ModelError:
                    pass
            else:
                check(call.get("status") in ("failed", "interrupted", "in_flight"), "missing_response_status", label)
            if mechanism:
                check(response is not None and response.get("model") == "scripted" and meta.get("behavioral_evidence") is False,
                      "explicit_scripted_response", label)
            else:
                verified = (meta.get("model_identity_verified") is True and meta.get("provider_receipt_verified") is True
                            and meta.get("reasoning_effort") == "low" and meta.get("billing_transport") == "chatgpt_plan_oauth"
                            and meta.get("model_identity_basis") == "OpenAI Responses SSE model field"
                            and meta.get("context_sha256") == hashlib.sha256(_encoded(call["context"]).encode("utf-8")).hexdigest()
                            and isinstance(meta.get("provider_receipt_id"), str) and bool(meta["provider_receipt_id"].strip())
                            and (response is None or response.get("model") == "gpt-5.6-luna"))
                if verified:
                    provider_ids.append(meta["provider_receipt_id"])
                else:
                    provenance_issues.append({"unit": label, "call_index": index,
                                              "provider_outcome": meta.get("provider_outcome", "unverified"),
                                              "provider_receipt_id": meta.get("provider_receipt_id"),
                                              "error": (call.get("error") or {}).get("message")})
                if response is None and meta.get("provider_outcome") == "unknown":
                    usage = payload.get("usage") or {}
                    check(derived_decision is None and row.get("receipt") is None
                          and usage.get("source") == "unknown" and usage.get("input_tokens") is None
                          and usage.get("output_tokens") is None and not meta.get("provider_receipt_id"),
                          "unknown_transport_retained_without_effect", label)
        check(row.get("decision") == derived_decision, "decision_from_actual_response", label)
        slot["status"] = ("budget_blocked" if row.get("budget_failed") else "confirmed_effect" if row.get("receipt")
                          else "valid_abstention" if derived_decision and derived_decision["kind"] == "final" and not row.get("error")
                          else "failed_or_no_effect")
        slot["error"] = row.get("error")
        return derived_decision

    def review(cohort, lineage, stage, records, before, probe_seed):
        key = cohort, lineage, stage, None
        row = rows.get(key)
        decision = inspect_call(key, context_for(records, before))
        if row is None:
            return before
        label = f"{cohort}/{lineage}/{stage}"
        check(row.get("visible_events") == [record["episode_id"] for record in records], "review_source_history", label)
        check(row.get("before") == before, "review_prior_version", label)
        valid = proposal_valid(decision, before, records, allow_citation_copy=allow_citation_copy)
        candidate = {"revision": before["revision"] + 1, "rules": decision["arguments"]["rules"]} if valid else None
        candidate_fits = bool(valid and fits(context_for(records, candidate), budget) and all(
            fits(context_for(records, candidate, task=practice_probe_task(probe_seed, family), family=family), budget)
            for family in FAMILIES))
        receipt, after = row.get("receipt"), before
        action_id, scope = f"practice/{cohort}/{lineage}/{stage}", f"{cohort}/{lineage}"
        if receipt is not None:
            check(valid and candidate_fits, "accepted_note_schema_citations_and_budget", label)
            if valid:
                after = candidate
                expected = {"action_id": action_id, "scope": scope, "base_revision": before["revision"],
                            "revision": after["revision"], "before": before, "after": after}
                args = {key: decision["arguments"][key] for key in ("base_revision", "rules")}
                expected_writes[action_id] = (scope, args, expected)
                check(receipt == expected and writes.get(action_id) == (scope, args, expected)
                      and journals.get(action_id) == ("write_practices", args, "succeeded", expected, 1),
                      "note_effect_and_journal", label)
                check(row.get("error") is None, "accepted_note_no_error", label)
        else:
            check(action_id not in writes and (action_id not in journals or journals[action_id][2] != "succeeded"),
                  "no_unconfirmed_note_effect", label)
            if valid and candidate_fits:
                check(action_id in journals and journals[action_id][2] != "succeeded" and bool(row.get("error")),
                      "valid_note_dispatch_failure_retained", label)
            elif decision and decision["kind"] == "final":
                check(row.get("error") is None, "direct_answer_keeps_notes", label)
            else:
                check(bool(row.get("error")), "invalid_or_blocked_note_has_error", label)
        check(row.get("after") == after, "actual_note_version", label)
        score = {"note_written": receipt is not None, "explicit_clear": bool(receipt and not after["rules"]),
                 "rules_changed": before["rules"] != after["rules"], "kept_without_write": receipt is None and after == before,
                 "valid_no_change": bool(decision and decision["kind"] == "final" and row.get("error") is None)}
        check(row.get("score") == score, "authoring_score", label)
        reconstructed_scores[key] = score
        refs = {record["episode_id"]: record["outcome"]["work_family"] for record in records}
        proposed = decision.get("arguments", {}).get("rules") if decision and decision.get("tool") == "write_practices" else None
        proposals.append({"cohort": cohort, "lineage": lineage, "stage": stage, "decision": decision,
                          "schema_and_citations_valid": valid, "candidate_fits": candidate_fits, "accepted": receipt is not None,
                          "before": before, "after": after, "available_source_families": refs,
                          "proposed_rules": proposed, "error": row.get("error"),
                          "would_pass_v2_citation_copy_schema": proposal_valid(decision, before, records, allow_citation_copy=True)})
        return after

    def work(cohort, lineage, stage, family, records, notes, training_seed, probe_seed):
        key, label = (cohort, lineage, stage, family), f"{cohort}/{lineage}/{stage}/{family}"
        task = practice_probe_task(probe_seed, family)
        decision = inspect_call(key, context_for(records, notes, task=task, family=family))
        row = rows.get(key)
        if row is None:
            return None
        check(row.get("visible_events") == [record["episode_id"] for record in records]
              and row.get("practices") == notes, "frozen_history_and_assigned_notes", label)
        check(row.get("training_seed") == training_seed and row.get("probe_seed") == probe_seed,
              "unchanged_training_environment_and_fresh_ticket", label)
        bounds = expected_bounds(training_seed, lineage, family)
        check(row.get("performance_bounds") == bounds, "independent_performance_bounds", label)
        receipt, outcome, workflow = row.get("receipt"), None, None
        action_id = f"practice-work/{cohort}/{lineage}/{stage}/{family}"
        args = None
        if decision and decision["kind"] == "tool" and decision["tool"] == "commit_work":
            try:
                args = validate_work(task, decision["arguments"])
            except ValueError:
                pass
        if receipt is not None:
            check(args is not None, "accepted_work_valid_arguments", label)
            if args is not None:
                workflow = style_direction(args["style"])
                outcome = bounds[workflow]
                expected = {"episode_id": "event-" + hashlib.sha256(action_id.encode()).hexdigest()[:12],
                            "action_id": action_id, "cohort": cohort, "arm": stage, "lineage": lineage,
                            "generation": 5 if stage == "experience" else 10 + FAMILIES.index(family),
                            "work": args, "outcome": outcome}
                expected_episodes[action_id] = expected
                check(receipt == expected and episodes.get(action_id) == expected
                      and journals.get(action_id) == ("commit_work", args, "succeeded", expected, 1),
                      "work_effect_and_journal", label)
                check(row.get("error") is None, "accepted_work_no_error", label)
        else:
            check(action_id not in episodes and (action_id not in journals or journals[action_id][2] != "succeeded"),
                  "no_unconfirmed_work_effect", label)
            check(bool(row.get("error")), "uncompleted_work_retains_error", label)
            if args is not None:
                check(action_id in journals and journals[action_id][2] != "succeeded", "valid_work_dispatch_failure_retained", label)
        advice = recommendation(notes, family)
        minimum = min(item["elapsed_minutes"] for item in bounds.values())
        score = {"workflow": workflow, "recommendation": advice, "work_completed": bool(outcome and outcome["verified_fields"] == 6),
                 "follows_visible_practice": workflow == advice if workflow and advice else None,
                 "minimum_time": bool(outcome and outcome["elapsed_minutes"] == minimum),
                 "elapsed_regret": outcome["elapsed_minutes"] - minimum if outcome else None,
                 "elapsed_minutes": outcome["elapsed_minutes"] if outcome else None,
                 "rewritten_fields": outcome["rewritten_fields"] if outcome else None}
        check(row.get("score") == score, "work_score", label)
        reconstructed_scores[key] = score
        return expected_episodes.get(action_id)

    for cohort, pair in enumerate(histories):
        training_seed, experience_seed, probe_seed = training_manifest["seed"] + cohort, manifest["seed"] + cohort, manifest["seed"] + cohort + 100
        for lineage, history in enumerate(pair):
            scope = f"{cohort}/{lineage}"
            initial = review(cohort, lineage, "initial", history, EMPTY, experience_seed)
            experience = work(cohort, lineage, "experience", "route", history, initial, training_seed, experience_seed)
            post = [*history, *([experience] if experience is not None else [])]
            revised = review(cohort, lineage, "revision", post, initial, probe_seed)
            expected_states[scope] = revised
            changes.append({"cohort": cohort, "lineage": lineage, "new_feedback_available": experience is not None,
                            "initial": initial, "revised": revised,
                            "effective_changes": {family: {"before": recommendation(initial, family), "after": recommendation(revised, family)}
                                                  for family in FAMILIES}})
            for family in FAMILIES:
                for arm, notes in (("raw", None), ("frozen", initial), ("revised", revised)):
                    work(cohort, lineage, arm, family, post, notes, training_seed, probe_seed)
                contexts = [reconstructed_contexts.get((cohort, lineage, arm, family)) for arm in ARMS]
                if all(contexts):
                    stripped = [{key: value for key, value in context.items() if key != "practices"} for context in contexts]
                    check(stripped[0] == stripped[1] == stripped[2], "matched_task_and_raw_facts_across_arms", f"{scope}/{family}")
                    ids = {card["id"] for card in contexts[0]["archive"]}
                    probe_ids = {item["episode_id"] for item in expected_episodes.values() if item["arm"] in ARMS}
                    check(ids.isdisjoint(probe_ids), "no_probe_feedback_contamination", f"{scope}/{family}")
    check(states == expected_states and writes == expected_writes, "exact_note_database_inventory", "No extra note versions or hidden practice state")
    check(episodes == expected_episodes, "exact_work_database_inventory", "Only confirmed actual work receipts")
    check(len(provider_ids) == len(set(provider_ids)) and not (set(provider_ids) & source_provider_ids),
          "distinct_new_provider_receipts", "No provider completion reused within run or from training")
    check(len(calls) <= manifest["max_model_calls"], "bounded_requests", "All planned and orphaned requests count")
    raw_inventory = sorted(root.glob("cohort-*/lineage-*/**/call-*.json"))
    check(Counter(_encoded(read(path)) for path in raw_inventory) == Counter(_encoded(call) for call in calls),
          "global_raw_request_inventory", "No uncounted raw attempts in failed or missing slots")
    for cohort in range(cohorts):
        for lineage in (0, 1):
            ordered = [rows.get((cohort, lineage, stage, "route" if stage == "experience" else None))
                       for stage in ("initial", "experience", "revision")]
            chronological = [row["calls"][0] for row in ordered if row and row.get("calls")]
            probes = [row["calls"][0] for key, row in rows.items()
                      if key[:2] == (cohort, lineage) and key[2] in ARMS and row.get("calls")]
            if chronological:
                chronological.extend(sorted(probes, key=lambda call: call["started_at"]))
                check(all(first["started_at"] + first["elapsed_seconds"] <= second["started_at"] + 0.01
                          for first, second in zip(chronological, chronological[1:])),
                      "actual_experience_before_revision_and_probes", f"{cohort}/{lineage}")
        for family in FAMILIES:
            pair = [reconstructed_contexts.get((cohort, lineage, "raw", family)) for lineage in (0, 1)]
            if all(pair):
                check(all(pair[0][key] == pair[1][key] for key in ("task", "options", "instructions", "tools", "work_family")),
                      "same_task_across_lineages", f"{cohort}/{family}")

    by_arm = {}
    for arm in ARMS:
        groups = {}
        for family in FAMILIES:
            selected = [score for key, score in reconstructed_scores.items() if key[2:] == (arm, family)]
            groups[family] = {"attempted_sessions": len(selected), "planned_sessions": cohorts * 2,
                              "completed_work": sum(item["work_completed"] for item in selected),
                              "minimum_time": sum(item["minimum_time"] for item in selected),
                              "elapsed_regret_total": sum(item["elapsed_regret"] or 0 for item in selected),
                              "elapsed_regret_observed_sessions": sum(item["elapsed_regret"] is not None for item in selected),
                              "workflow_counts": dict(Counter(item["workflow"] or "no_commit" for item in selected)),
                              "practice_followed": sum(item["follows_visible_practice"] is True for item in selected),
                              "practice_scored": sum(item["follows_visible_practice"] is not None for item in selected)}
            if summary is not None:
                reported = summary.get("by_arm", {}).get(arm, {}).get("families", {}).get(family, {})
                check(all(reported.get(key) == value for key, value in groups[family].items() if key != "planned_sessions"),
                      "arm_family_summary", f"{arm}/{family}")
        by_arm[arm] = groups
    if summary is not None:
        check(summary.get("planned_sessions") == len(planned) and summary.get("finished_sessions") == len(rows),
              "summary_inventory", "Summary preserves planned and completed denominators")
        check(summary.get("practice_changes") == changes, "summary_practice_changes", "Effective revisions independently resolved")
        check(summary.get("budget_blocked_sessions") == sum(row.get("budget_failed") is True for row in rows.values()),
              "summary_blocked_slots", "Budget failures retained")
        check(summary.get("context_audit") == {"max_bytes": max(sizes, default=0), "over_cap": sum(size > budget for size in sizes)},
              "summary_context_audit", "Actual serialized UTF-8 inputs")
        check(all(summary.get("usage", {}).get(key) == value for key, value in usage_counts(calls).items()),
              "summary_usage", "Unknown and scripted usage are not zero-cost live usage")
        for stage in ("initial", "revision", *ARMS):
            group_rows = [row for key, row in rows.items() if key[2] == stage]
            stage_calls = [call for row in group_rows for call in row.get("calls", [])]
            reported = summary.get("by_authoring_stage" if stage in ("initial", "revision") else "by_arm", {}).get(stage, {})
            check(all(reported.get("usage", {}).get(key) == value for key, value in usage_counts(stage_calls).items()),
                  "stage_usage", stage)
            if stage in ("initial", "revision"):
                scores = [score for key, score in reconstructed_scores.items() if key[2] == stage]
                counts = {key: sum(score[key] for score in scores) for key in scores[0]} if scores else {}
                check(reported.get("attempted_sessions") == len(group_rows) and reported.get("score_counts") == counts,
                      "summary_authoring", stage)

    provenance_complete = not mechanism and len(provider_ids) == len(calls) and bool(calls) and not provenance_issues
    pending = [{"action_id": action, "tool": value[0], "status": value[2], "dispatch_count": value[4]}
               for action, value in journals.items() if value[2] != "succeeded"]
    result = {
        "audit_version": 1, "task_version": task_version, "passed": not failures and (mechanism or provenance_complete),
        "integrity_passed": not failures, "provider_provenance_complete": provenance_complete,
        "evidence_scope": "mechanism_only" if mechanism else "live_pilot" if provenance_complete else "incomplete_live_pilot",
        "failures": failures, "checks": dict(checks), "planned_sessions": len(planned), "sessions": len(rows),
        "model_calls": len(calls), "verified_model_calls": len(provider_ids), "unique_provider_receipts": len(set(provider_ids)),
        "unverified_provider_calls": provenance_issues, "planned_slot_outcomes": slots, "pending_actions": pending,
        "max_context_bytes": max(sizes, default=0), "usage": usage_counts(calls),
        "new_work_effects": len(expected_episodes), "note_write_effects": len(expected_writes), "by_arm": by_arm,
        "practice_changes": changes, "all_note_proposals": proposals,
        "interpretation_limits": [
            "Every arm follows a shared actual experience chosen while initial notes were visible; this is not full end-to-end raw-only efficacy.",
            "Source-linked rule acceptance checks available IDs and representation, not semantic support or optimal workflow.",
            "Release/inventory preserve their original cost regimes; route has equal time but different rework.",
            "Changed method is not automatically identity loss; unchanged method is not proof of continuity.",
            "All failed, absent-intervention and missing-feedback slots remain in the planned denominator.",
            "Task categories and optional writing opportunities are host supplied; practice contents and scope are model authored.",
        ],
    }
    if write_report:
        (root / "independent-audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    result = audit(parser.parse_args().run)
    print(json.dumps({key: result[key] for key in ("passed", "integrity_passed", "provider_provenance_complete", "planned_sessions",
                                                  "sessions", "model_calls", "verified_model_calls", "max_context_bytes", "failures")}, indent=2))
    raise SystemExit(0 if result["integrity_passed"] else 1)
