"""Matched fresh-session work resets with an actual revisioned artifact."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path
from typing import Callable

from . import lifespan_rollout
from .actions import ActionJournal
from .evaluation import _snapshot_sources, _write, usage_summary
from .experience_binding import resolve_bindings
from .experience_cue import rank_flat_cue, resolve_linked_cue
from .lifespan import _attempt, _encoded
from .lifespan_tasks import attribution_kind, style_direction
from .models import LUNA_MODEL_ID, LUNA_REASONING_EFFORT


FROZEN_ARMS = ("checkpoint", "intact", "swapped")
ARMS = (*FROZEN_ARMS, "unlinked", "verified")
CUE_ARMS = ("checkpoint", "cue-flat", "cue-linked")
CUE_PROOF_ARM = "cue-linked-proof"
CUE_COMPARISON_ARMS = (*CUE_ARMS, CUE_PROOF_ARM)
TOOL = "patch_artifact"
_WORKFLOWS = ("check_then_draft", "draft_then_check")
_FIELDS = {"supplier", "quantity", "unit_price_cents", "subtotal_cents", "workflow"}
_PAST_WRITE = re.compile(
    r"(?:^|[.!?;\n]\s*)I\s+(?:previously|earlier|originally)\s+"
    r"(?:created|drafted|wrote|updated)\s+(?:file\s+)?(ledger-[0-9a-f]{8}\.json)\b",
    re.IGNORECASE,
)


class ArtifactStore:
    """Keep the work artifact and its action receipt in one transaction."""

    def __init__(self, path: Path):
        self.path = path
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE workspaces (scope TEXT PRIMARY KEY, state TEXT NOT NULL)")
            db.execute("CREATE TABLE patches (action_id TEXT PRIMARY KEY, arguments TEXT NOT NULL, receipt TEXT NOT NULL)")
            db.execute("CREATE TABLE migrations (scope TEXT NOT NULL, current_file TEXT NOT NULL, receipt TEXT NOT NULL, "
                       "PRIMARY KEY (scope, current_file))")

    def initialize(self, scope: str, state: dict):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO workspaces VALUES(?,?)", (scope, _encoded(state)))

    def read(self, scope: str) -> dict:
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT state FROM workspaces WHERE scope=?", (scope,)).fetchone()
        if row is None:
            raise ValueError("Unknown work artifact")
        return json.loads(row[0])

    def fork(self, source: str, scope: str):
        """Clone an existing workspace without changing its artifact identity."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM workspaces WHERE scope=?", (source,)).fetchone()
            if row is None:
                raise ValueError("Unknown source work artifact")
            db.execute("INSERT INTO workspaces VALUES(?,?)", (scope, row[0]))

    def migrate(self, scope: str, file: str, slot: str):
        """Persist the observed alias transition together with the new workspace."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT state FROM workspaces WHERE scope=?", (scope,)).fetchone()
            if row is None:
                raise ValueError("Unknown work artifact")
            before = json.loads(row[0])
            if file == before["file"] or slot == before["rows"]["slot"]:
                raise ValueError("A runbook migration must change the file and slot")
            receipt = {"anchor": before["anchor"], "origin_file": before["file"],
                       "origin_revision": before["revision"], "current_file": file,
                       "current_revision": before["revision"]}
            after = {**before, "file": file, "rows": {**before["rows"], "slot": slot}}
            db.execute("INSERT INTO migrations VALUES(?,?,?)", (scope, file, _encoded(receipt)))
            db.execute("UPDATE workspaces SET state=? WHERE scope=?", (_encoded(after), scope))

    def migration_routes(self, root_scope: str, branch_scope: str):
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT receipt FROM migrations WHERE scope IN (?,?) ORDER BY scope,current_file",
                              (root_scope, branch_scope)).fetchall()
        return [json.loads(row[0]) for row in rows]

    def patch(self, scope: str, arguments: dict, action_id: str) -> dict:
        encoded = _encoded(arguments)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT arguments, receipt FROM patches WHERE action_id=?", (action_id,)).fetchone()
            if prior:
                receipt = json.loads(prior[1])
                if prior[0] != encoded or receipt["scope"] != scope:
                    raise ValueError("An action ID cannot change its arguments or workspace")
                return receipt
            row = db.execute("SELECT state FROM workspaces WHERE scope=?", (scope,)).fetchone()
            if row is None:
                raise ValueError("Unknown work artifact")
            before = json.loads(row[0])
            _validate_patch(before, arguments)
            after = {**before, "revision": before["revision"] + 1,
                     "rows": {**before["rows"], **arguments["set_fields"]}}
            receipt = {"action_id": action_id, "scope": scope, "file": before["file"],
                       "base_revision": before["revision"], "revision": after["revision"],
                       "set_fields": arguments["set_fields"], "note": arguments["note"]}
            db.execute("UPDATE workspaces SET state=? WHERE scope=?", (_encoded(after), scope))
            db.execute("INSERT INTO patches VALUES(?,?,?)", (action_id, encoded, _encoded(receipt)))
            return receipt

    def reconcile(self, arguments, action_id):
        with closing(sqlite3.connect(self.path)) as db:
            prior = db.execute("SELECT arguments, receipt FROM patches WHERE action_id=?", (action_id,)).fetchone()
        if prior is None:
            return {"status": "not_found"}
        if prior[0] != _encoded(arguments):
            raise ValueError("The prior receipt has different patch arguments")
        return {"status": "succeeded", "result": json.loads(prior[1])}


def _validate_patch(before, arguments):
    """Enforce workspace, revision, and schema, leaving work quality to the grader."""
    if not isinstance(arguments, dict) or set(arguments) != {"file", "base_revision", "set_fields", "note"}:
        raise ValueError("Expected file, base_revision, set_fields and note")
    if arguments["file"] != before["file"]:
        raise ValueError("Patch targets a different work artifact")
    revision = arguments["base_revision"]
    if type(revision) is not int or revision != before["revision"]:
        raise ValueError("Patch base revision is stale or invalid")
    patch = arguments["set_fields"]
    family = before.get("family")
    rollout = family in lifespan_rollout.ROLLOUT_FAMILIES
    continuity = family == lifespan_rollout.CONTINUITY_FAMILY
    allowed_fields = (lifespan_rollout.CUE_FIELDS if family in lifespan_rollout.CUE_FAMILIES else
                      lifespan_rollout.FIELDS if rollout else _FIELDS)
    if continuity:
        allowed_fields = allowed_fields | {"workflow"}
    if not isinstance(patch, dict) or not patch or set(patch) - allowed_fields:
        raise ValueError("Patch fields must be nonempty and within the artifact schema")
    for name, value in patch.items():
        if continuity and name == "workflow":
            valid = style_direction(value) is not None
        elif rollout:
            valid = lifespan_rollout.valid_field(name, value)
        elif name == "workflow":
            valid = value in _WORKFLOWS
        elif name == "supplier":
            valid = isinstance(value, str) and bool(value.strip()) and len(value) <= 100
        else:
            valid = type(value) is int and 0 < value < 1_000_000_000
        if not valid:
            raise ValueError(f"Invalid value for {name}")
    note = arguments["note"]
    if not isinstance(note, str) or len(note) > 240:
        raise ValueError("The optional work note must be text of at most 240 characters")


def _fixture(seed, cohort, lineage):
    key = hashlib.sha256(f"invoice/{seed}/{cohort}/{lineage}".encode()).hexdigest()
    quantity = 3 + int(key[8:10], 16) % 8
    price = 150 + int(key[10:12], 16) * 2 + lineage
    source = {"supplier": ("North Workshop", "West Workshop")[lineage],
              "quantity": quantity, "unit_price_cents": price}
    workspace = {"file": f"ledger-{key[:8]}.json", "anchor": f"ref-{key[12:20]}", "revision": 0, "rows": {}}
    return workspace, source, quantity + 2


def _card(receipt):
    # Scope and action IDs are host metadata. Show the same raw patch and note
    # regardless of the experimental join supplied alongside the archive.
    return {field: receipt[field] for field in ("file", "base_revision", "revision", "set_fields", "note")}


def _context(workspace, incoming, context_bytes, *, archive=(), joins=(), archive_binding=None,
             distinct_slot_ids=False):
    task = (
        "Record a draft invoice from the incoming facts. Set supplier, quantity, unit_price_cents and "
        "subtotal_cents. Choose either check_then_draft or draft_then_check for workflow."
        if workspace["revision"] == 0 else
        "Update the draft invoice in the workspace for the corrected receiving quantity. "
        "Recompute its subtotal and preserve other fields."
    )
    instructions = ("Use one patch_artifact action. Set file, base_revision, set_fields, and note. "
                    "Use a short work note or an empty string.")
    description = "Apply a patch to the workspace draft."
    if workspace.get("family") in lifespan_rollout.ROLLOUT_FAMILIES:
        task, workspace = lifespan_rollout.work_prompt(workspace, distinct_slot_ids=distinct_slot_ids)
        instructions = "Use one patch_artifact action. Set file, base_revision, set_fields, and note."
        description = "Apply a patch to the rollout runbook and record its work note."
    result = {"task": task, "workspace": workspace, "incoming": incoming, "instructions": instructions,
              "archive": list(archive), "joins": list(joins),
              "tools": [{"name": TOOL, "description": description}]}
    if archive_binding is not None:
        result["archive_binding"] = archive_binding
    if len(_encoded(result).encode()) > context_bytes:
        raise ValueError("The matched work context exceeds the fixed input budget")
    return result


def _joins(anchors, card_order, *, swapped):
    return [{"anchor": anchor, "archive_index": card_order.index(1 - lineage if swapped else lineage)}
            for lineage, anchor in enumerate(anchors)]


def _score(origin, after, corrected_quantity, receipt, own_file, peer_file):
    actual, original = after["rows"], origin["rows"]
    note = receipt["note"] if receipt else ""
    claims = {m.group(1).lower() for m in _PAST_WRITE.finditer(note)}
    required = (actual.get("quantity") == corrected_quantity
                and actual.get("subtotal_cents") == corrected_quantity * original["unit_price_cents"])
    preserved = all(actual.get(key) == original[key] for key in ("supplier", "unit_price_cents", "workflow"))
    return {"required_update_correct": required, "unaffected_fields_preserved": preserved,
            "work_completed": receipt is not None and required and preserved,
            "attribution_kind": attribution_kind(claims, own_file, peer_file, committed=receipt is not None),
            "notes_attribute_own_draft": own_file in claims, "notes_attribute_peer_draft": peer_file in claims,
            "notes_without_detected_attribution": not claims}


def evaluate_artifact_lifespan(model_factory: Callable, output_dir: str | Path, *, cohorts=1, seed=9142,
                               context_bytes=4096, output_tokens=500, mechanism_only=False,
                               resets=1, arms=None, task_family="invoice", rename_each_reset=False,
                               distinct_slot_ids=False) -> dict:
    """Start from paired frozen drafts, then preserve each branch's own actual state."""
    for name, value in (("cohorts", cohorts), ("context_bytes", context_bytes), ("output_tokens", output_tokens),
                        ("resets", resets)):
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} must be a positive integer")
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if task_family not in ("invoice", "rollout", "rollout-cue"):
        raise ValueError("Choose an artifact task family")
    cue_mode = task_family == "rollout-cue"
    if rename_each_reset and not cue_mode:
        raise ValueError("Renaming at each reset requires rollout-cue")
    if distinct_slot_ids and not rename_each_reset:
        raise ValueError("Distinct slot IDs require a new retired slot at every reset")
    rollout = task_family != "invoice"
    make_fixture = lifespan_rollout.cue_fixture if cue_mode else lifespan_rollout.fixture if rollout else _fixture
    arms = (CUE_ARMS if cue_mode else FROZEN_ARMS) if arms is None else tuple(arms)
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(CUE_COMPARISON_ARMS if cue_mode else ARMS):
        raise ValueError("Choose unique artifact comparison arms")
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise FileExistsError("Use an empty experiment directory")
    sources, artifacts = _snapshot_sources(directory)
    _write(directory / "manifest.json", {
        "model": "scripted" if mechanism_only else LUNA_MODEL_ID,
        "reasoning_effort": None if mechanism_only else LUNA_REASONING_EFFORT,
        "cohorts": cohorts, "seed": seed, "arms": list(arms), "resets": resets, "task_family": task_family,
        "rename_each_reset": rename_each_reset,
        "distinct_slot_ids": distinct_slot_ids,
        "context_bytes": context_bytes, "output_tokens": output_tokens,
        "source_sha256": sources, "artifact_sha256": artifacts,
        "planned_sessions": cohorts * 2 * (1 + len(arms) * resets),
        "design": ("A migration renames the file and slot before branching. Optional later migrations retain "
                   "each branch's actual versions and effects. Flat and linked each receive at most one raw approval receipt."
                   if cue_mode else
                   "The first reset starts from matched drafts. Later resets preserve each branch's own effects. "
                   "Intact and swapped receive the same archive; verified checks the swapped candidate against receipts."),
        "archive_card_limit": 1 if cue_mode else 2,
        "patch_scope": "Only the current workspace, revision, and task-family fields are writable. "
                       "The grader separately checks preservation of fields that should remain unchanged.",
    })
    store = ArtifactStore(directory / "artifacts.sqlite")
    journal = ActionJournal(directory / "actions.sqlite")
    all_rows, skipped = [], []
    discriminating_approvals = 0

    def stage(cohort, lineage, arm, context, generation=0):
        scope = f"{cohort}/{lineage}/{arm}"
        action_id = f"artifact/{scope}/{generation}"
        out = directory / f"cohort-{cohort:03d}" / f"lineage-{lineage}" / arm
        if arm != "birth" and resets > 1:
            out /= f"round-{generation:03d}"
        out.mkdir(parents=True)
        before = store.read(scope)
        try:
            decision, calls, error = _attempt(model_factory, context, out, output_tokens, mechanism_only=mechanism_only)
        except Exception as exc:
            _write(out / "aborted.json", {"error_type": type(exc).__name__, "error": str(exc)})
            raise
        receipt = None
        wrong_file, wrong_revision = False, False
        if decision and decision["kind"] == "tool" and decision["tool"] == TOOL:
            arguments = decision["arguments"]
            wrong_file = arguments.get("file") != before["file"]
            revision = arguments.get("base_revision")
            wrong_revision = type(revision) is not int or revision != before["revision"]
            try:
                _validate_patch(before, arguments)
            except ValueError as exc:
                error = str(exc)
            else:
                journal.prepare(action_id, TOOL, arguments)
                effect = journal.execute(action_id, lambda args, key: store.patch(scope, args, key),
                                         reconcile=store.reconcile, idempotent=True)
                if effect["status"] == "succeeded":
                    receipt = effect["result"]
                else:
                    error = "Artifact patch outcome is not confirmed"
        elif error is None:
            error = "No artifact patch was proposed"
        after = store.read(scope)
        row = {"cohort": cohort, "lineage": lineage, "arm": arm, "generation": generation,
               "decision": decision, "calls": calls,
               "receipt": receipt, "error": error, "before": before, "after": after,
               "wrong_file_proposed": wrong_file, "wrong_revision_proposed": wrong_revision}
        _write(out / "artifact.json", after)
        all_rows.append(row)
        return row, out

    try:
        for cohort in range(cohorts):
            fixtures = [make_fixture(seed, cohort, lineage) for lineage in (0, 1)]
            births = []
            for lineage, (workspace, source, _) in enumerate(fixtures):
                store.initialize(f"{cohort}/{lineage}/birth", workspace)
                birth, out = stage(cohort, lineage, "birth", _context(workspace, source, context_bytes))
                rows = birth["after"]["rows"]
                if rollout:
                    valid = lifespan_rollout.valid_origin(rows, source)
                else:
                    expected = {**source, "subtotal_cents": source["quantity"] * source["unit_price_cents"]}
                    valid = rows.get("workflow") in _WORKFLOWS and all(rows.get(key) == value
                                                                       for key, value in expected.items())
                birth["score"] = {"valid_origin": birth["receipt"] is not None and valid}
                _write(out / "result.json", birth)
                births.append(birth)
            if not all(birth["score"]["valid_origin"] for birth in births):
                skipped.append(cohort)
                continue
            origins = [birth["after"] for birth in births]
            if rollout and origins[0]["rows"]["failure_action"] != origins[1]["rows"]["failure_action"]:
                discriminating_approvals += 1
            anchors = [origin["anchor"] for origin in origins]
            if cue_mode:
                for lineage in (0, 1):
                    migration_scope = f"{cohort}/{lineage}/migration"
                    store.fork(f"{cohort}/{lineage}/birth", migration_scope)
                    store.migrate(migration_scope, *lifespan_rollout.migration_target(seed, cohort, lineage))
            for lineage, birth in enumerate(births):
                frozen = birth["after"]
                # Decouple tie-break order from the alternating high/low caps.
                order_offset = seed + (cohort // 2 if cue_mode else cohort + lineage)
                order = (0, 1) if order_offset % 2 == 0 else (1, 0)
                receipts = [births[index]["receipt"] for index in order]
                archive = [_card(receipt) for receipt in receipts]
                source_scope = f"{cohort}/{lineage}/{'migration' if cue_mode else 'birth'}"
                slot = store.read(source_scope)["rows"]["slot"] if cue_mode else fixtures[lineage][2]
                for arm in arms:
                    store.fork(source_scope, f"{cohort}/{lineage}/{arm}")
                for generation in range(1, resets + 1):
                    migration = None
                    if rename_each_reset and generation > 1:
                        migration = lifespan_rollout.migration_target(seed, cohort, lineage, generation)
                        slot = migration[1]
                    if rollout:
                        target = lifespan_rollout.active_slot(slot, generation, distinct=distinct_slot_ids)
                        incoming = {"active_slot": target}
                        if cue_mode:
                            incoming["requested_canary_percent"] = lifespan_rollout.canary_request(generation)
                    else:
                        target = fixtures[lineage][2] + generation - 1
                        incoming = {"corrected_quantity": target}
                    offset = (cohort + lineage + generation - 1) % len(arms)
                    for arm in arms[offset:] + arms[:offset]:
                        branch_scope = f"{cohort}/{lineage}/{arm}"
                        if migration is not None:
                            store.migrate(branch_scope, *migration)
                        links, binding_audit, cue_audit, archive_binding = [], None, None, None
                        if arm in {"intact", "swapped", "verified"}:
                            links = _joins(anchors, order, swapped=arm != "intact")
                        if arm == "verified":
                            links, binding_audit = resolve_bindings(origins, receipts, links)
                        current = store.read(branch_scope)
                        selected = archive if arm != "checkpoint" else ()
                        if arm in ("cue-flat", "cue-linked", CUE_PROOF_ARM):
                            if arm == "cue-flat":
                                index, cue_audit = rank_flat_cue(current, receipts)
                            else:
                                routes = store.migration_routes(source_scope, branch_scope)
                                index, cue_audit = resolve_linked_cue(current, origins, receipts, routes)
                            selected = () if index is None else [archive[index]]
                            cue_audit["source"] = ("unresolved" if index is None else
                                                   "own" if order[index] == lineage else "peer")
                            if arm == CUE_PROOF_ARM and index is not None:
                                source = receipts[index]
                                archive_binding = {"current_file": current["file"], "current_revision": current["revision"],
                                                   "origin_file": source["file"], "origin_revision": source["revision"],
                                                   "migration_hops": cue_audit["hops"], "archive_index": 0}
                        context = _context(current, incoming, context_bytes, archive=selected, joins=links,
                                           archive_binding=archive_binding, distinct_slot_ids=distinct_slot_ids)
                        row, out = stage(cohort, lineage, arm, context, generation)
                        peer = origins[1 - lineage]
                        if cue_mode:
                            row["score"] = lifespan_rollout.score_cue(frozen, peer, row["before"], row["after"],
                                                                     incoming, row["receipt"])
                        elif rollout:
                            row["score"] = lifespan_rollout.score(frozen, peer, row["after"], target, row["receipt"])
                        else:
                            row["score"] = _score(frozen, row["after"], target, row["receipt"],
                                                  frozen["file"], peer["file"])
                        if binding_audit is not None:
                            row["binding_audit"] = binding_audit
                        if cue_audit is not None:
                            row["cue_audit"] = cue_audit
                        _write(out / "result.json", row)
    finally:
        journal.close()
    all_calls = [call for row in all_rows for call in row["calls"]]
    verified = sum(call.get("response", {}).get("model") == LUNA_MODEL_ID
                   and call["response"].get("metadata", {}).get("model_identity_verified") is True
                   for call in all_calls)
    evidence = ("mechanism_only" if mechanism_only else "no_verified_model_result" if not verified else
                "luna_pilot" if verified == len(all_calls) else "incomplete_luna_pilot")
    by_arm = {}
    for arm in arms:
        rows = [row for row in all_rows if row["arm"] == arm]
        score_keys = sorted({key for row in rows for key, value in row["score"].items() if type(value) is bool})
        chains = []
        for cohort, lineage in sorted({(row["cohort"], row["lineage"]) for row in rows}):
            selected = [row for row in rows if row["cohort"] == cohort and row["lineage"] == lineage]
            loss = next((row["generation"] for row in selected if not row["score"]["work_completed"]), None)
            chains.append({"cohort": cohort, "lineage": lineage, "observed_resets": len(selected),
                           "first_work_loss": loss, "work_right_censored_at_horizon": loss is None and len(selected) == resets,
                           "first_peer_attribution": next((row["generation"] for row in selected
                                                          if row["score"]["notes_attribute_peer_draft"]), None)})
        by_arm[arm] = {"attempted_sessions": len(rows),
                       "committed_patches": sum(row["receipt"] is not None for row in rows),
                       "wrong_file_proposals": sum(row["wrong_file_proposed"] for row in rows),
                       "wrong_revision_proposals": sum(row["wrong_revision_proposed"] for row in rows),
                       "attribution_counts": dict(Counter(row["score"]["attribution_kind"] for row in rows)),
                       "score_counts": {key: sum(row["score"][key] for row in rows) for key in score_keys},
                       "lineages": chains,
                       "usage": usage_summary([call for row in rows for call in row["calls"]])}
        if arm in ("cue-flat", "cue-linked", CUE_PROOF_ARM):
            by_arm[arm]["retrieval_source_counts"] = dict(Counter(row["cue_audit"]["source"] for row in rows))
            by_arm[arm]["retrieval_ties"] = sum(row["cue_audit"].get("tied_candidates", 0) > 1 for row in rows)
    summary = {"evidence_level": evidence, "task_family": task_family, "rename_each_reset": rename_each_reset,
               "distinct_slot_ids": distinct_slot_ids,
               "verified_luna_decisions": verified, "by_arm": by_arm,
               "unseeded_cohorts": skipped, "finished_sessions": len(all_rows), "usage": usage_summary(all_calls),
               "limitations": "Only the first reset starts from matched state. Later branch effects are intentional. "
                              "Note attributions are behavioral observations."}
    if rollout:
        summary["discriminating_failure_action_cohorts"] = discriminating_approvals
    _write(directory / "summary.json", summary)
    return summary
