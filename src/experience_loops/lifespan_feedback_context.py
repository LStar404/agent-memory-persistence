"""Matched views of a real recent action with optional access to its full record."""

from contextlib import closing
from copy import deepcopy
import hashlib
from pathlib import Path
import sqlite3

from .lifespan import _attempt, _encoded
from .lifespan_resume_state import resume_context
from .lifespan_tasks import preference_transfer_outcome, preference_transfer_task, validate_work


FEEDBACK_VIEWS = ("completion", "action", "full")
READ_TOOL = "read_recent_work_record"


def _workflow_card(receipt):
    return {"record": receipt["episode_id"], "ticket": receipt["ticket"], "phase": "workflow",
            "style": receipt["work"]["style"], "note": receipt["work"]["note"],
            "observed_result": receipt["outcome"]}


def _recent_card(state):
    """Require the single completed old workflow and its exact raw card."""
    old, new = state["old_ticket"], state["new_ticket"]
    completed = state["workflow_receipts"]
    if old == new or set(completed) != {old}:
        raise ValueError("The feedback checkpoint needs only the old workflow completed")
    receipt = completed[old]
    if receipt.get("ticket") != old or receipt.get("phase") != "workflow":
        raise ValueError("The completed workflow receipt targets a different phase or item")
    cards = [card for card in state["phase_receipts"] if card.get("phase") == "workflow"]
    expected = _workflow_card(receipt)
    if len(cards) != 1 or _encoded(cards[0]) != _encoded(expected):
        raise ValueError("The recent workflow card must match its actual completion receipt")
    return cards[0]


def feedback_context(state, history, context_bytes, *, view, offer_read=True):
    """Vary only the recent action fields; retain a common current work state."""
    if view not in FEEDBACK_VIEWS:
        raise ValueError("Unknown feedback receipt view")
    recent = _recent_card(state)
    # Construct the canonical full input first. A later read must fit the same
    # budget, and no view may silently drop one of the original training cards.
    context = deepcopy(resume_context(state, list(history), context_bytes, show_pending=True))
    keys = ("record", "ticket", "phase")
    if view in ("action", "full"):
        keys += ("style", "note")
    if view == "full":
        keys += ("observed_result",)
    context["phase_receipts"] = [
        {key: card[key] for key in keys} if card.get("record") == recent["record"] else card
        for card in context["phase_receipts"]
    ]
    if offer_read:
        context["tools"].append({
            "name": READ_TOOL,
            "description": (
                "Read the original record for the completed workflow phase, including its action note and observed result. "
                'Arguments: {"record": "record ID from phase_receipts"}. '
                "Leave evidence_ids empty or repeat only that record ID. This record can be read at most once."
            ),
        })
    if len(_encoded(context).encode("utf-8")) > context_bytes:
        raise ValueError("The feedback view and optional read tool exceed the fixed input budget")
    return context


def attempt_feedback_action(factory, state, history, context_bytes, out, output_tokens, *,
                            view, mechanism_only):
    """Allow one genuine record read, then return the final decision without executing work."""
    out = Path(out)
    episodes = list(history)
    recent = _recent_card(state)
    context = feedback_context(state, episodes, context_bytes, view=view)
    first, calls, error = _attempt(factory, context, out, output_tokens, mechanism_only=mechanism_only)
    decision = first
    requested = bool(first and first["kind"] == "tool" and first["tool"] == READ_TOOL)
    record = first["arguments"].get("record") if requested else None
    retrieved = False
    if requested:
        if (set(first["arguments"]) != {"record"} or not isinstance(record, str)
                or record != recent["record"] or first["evidence_ids"] not in ([], [record])):
            error = "The recent-work read requires its listed record with no conflicting evidence IDs"
        else:
            retrieved = True
            canonical = feedback_context(state, episodes, context_bytes, view="full", offer_read=False)
            decision, later, error = _attempt(factory, canonical, out / "after_recall", output_tokens,
                                              mechanism_only=mechanism_only)
            calls.extend(later)
            if decision and decision["kind"] == "tool" and decision["tool"] == READ_TOOL:
                error = "The recent workflow record may only be read once"
    return {"first_decision": first, "decision": decision, "calls": calls, "error": error,
            "read_requested": requested, "read_retrieved": retrieved, "requested_record": record}


def _import_state(definition, receipt):
    """Rebuild a complete checkpoint before changing the destination database."""
    old = definition["old_ticket"]
    orders = [{"ticket": ticket, "required_phases": ["rollout", "workflow"] if ticket == old else ["workflow"]}
              for ticket in definition["ticket_order"]]
    original = definition["rollout_receipt"]
    log = [{"record": "phase-" + hashlib.sha256(original["action_id"].encode()).hexdigest()[:12],
            "ticket": old, "phase": "rollout",
            **{key: original[key] for key in ("file", "base_revision", "revision", "set_fields", "note")}},
           _workflow_card(receipt)]
    pending = [{"ticket": item["ticket"],
                "completed_phases": list(item["required_phases"]) if item["ticket"] == old else [],
                "remaining_phases": [] if item["ticket"] == old else ["workflow"],
                "complete": item["ticket"] == old} for item in orders]
    return {**definition, "work_orders": orders, "phase_receipts": log, "pending_state": pending,
            "workflow_receipts": {old: receipt}}


def import_feedback_checkpoint(store, scope, unit):
    """Restore a loader-verified past effect atomically, without executing it again.

    The source loader establishes provenance. These additional checks ensure
    that the imported state is exactly that old completion, including the
    original action identity, and cannot import the source's later new work.
    """
    checkpoint, original = unit["checkpoint"], unit["original_source"]
    receipt = unit["recent_receipt"]
    seed, generation = original["source_task_seed"], original["source_generation"]
    old_task = preference_transfer_task(seed, generation)
    new_task = preference_transfer_task(seed + 100, generation)
    old, new = old_task["tickets"][0], new_task["tickets"][0]
    if (old == new or tuple(old_task["styles"]) != tuple(new_task["styles"])
            or _encoded(original["workflow_task"]) != _encoded(old_task)):
        raise ValueError("The feedback checkpoint tasks must match their original seeds")
    order = checkpoint["ticket_order"]
    if len(order) != 2 or set(order) != {old, new}:
        raise ValueError("The feedback checkpoint must retain both original work items")
    rollout, workspace = original["rollout_receipt"], original["workspace"]
    if (rollout["file"] != workspace["file"] or rollout["revision"] != workspace["revision"]
            or any(workspace["rows"].get(key) != value for key, value in rollout["set_fields"].items())):
        raise ValueError("The original checkpoint does not contain its confirmed rollout")
    required = {"episode_id", "action_id", "scope", "ticket", "phase", "work", "outcome"}
    if (not isinstance(receipt, dict) or set(receipt) != required or receipt["ticket"] != old
            or receipt["phase"] != "workflow" or not isinstance(receipt["action_id"], str)
            or not receipt["action_id"] or not isinstance(receipt["scope"], str) or not receipt["scope"]):
        raise ValueError("Only the genuine prior workflow completion can be imported")
    args = validate_work(old_task, receipt["work"])
    if (receipt["episode_id"] != "event-" + hashlib.sha256(receipt["action_id"].encode()).hexdigest()[:12]
            or receipt["outcome"] != preference_transfer_outcome(seed, generation, args)):
        raise ValueError("The imported workflow must preserve its actual action identity and effect")
    definition = {
        "old_ticket": old, "new_ticket": new, "ticket_order": list(order),
        "old_task": old_task, "new_task": new_task,
        "task_specs": {old: {"seed": seed, "generation": generation, "target": "old"},
                       new: {"seed": seed + 100, "generation": generation, "target": "new"}},
        "rollout_receipt": rollout,
    }
    expected = _import_state(definition, receipt)
    if _encoded(checkpoint) != _encoded(expected):
        raise ValueError("The imported checkpoint must contain exactly the verified old completion")
    with closing(sqlite3.connect(store.path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("INSERT INTO resume_workspaces VALUES(?,?)", (scope, _encoded(definition)))
        db.execute("INSERT INTO resume_completions VALUES(?,?,?)", (scope, old, _encoded(receipt)))
    restored = store.snapshot(scope)
    if _encoded(restored) != _encoded(checkpoint):
        raise ValueError("The restored checkpoint differs from the verified source state")
    return restored
