"""Durable phase completion and matched inputs for voluntary work resumption."""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from .lifespan import _encoded, build_context
from .lifespan_tasks import preference_transfer_outcome, preference_transfer_task, validate_work


class ResumeStore:
    """Persist phase effects atomically and distinguish repeated proposals from new work."""

    def __init__(self, path):
        self.path = Path(path)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS resume_workspaces (scope TEXT PRIMARY KEY, definition TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS resume_completions (scope TEXT NOT NULL, ticket TEXT NOT NULL, "
                       "receipt TEXT NOT NULL, PRIMARY KEY(scope,ticket))")
            db.execute("CREATE TABLE IF NOT EXISTS resume_actions (action_id TEXT PRIMARY KEY, scope TEXT NOT NULL, "
                       "arguments TEXT NOT NULL, result TEXT NOT NULL)")

    def initialize(self, scope, source, new_task, *, new_task_seed=None, ticket_order=None):
        """Branch immediately after a real rollout effect, before any native workflow effect."""
        seed, generation = source["source_task_seed"], source["source_generation"]
        old_task = preference_transfer_task(seed, generation)
        if _encoded(source["workflow_task"]) != _encoded(old_task):
            raise ValueError("The source workflow task does not match its recorded seed")
        new_seed = seed + 100 if new_task_seed is None else new_task_seed
        if _encoded(new_task) != _encoded(preference_transfer_task(new_seed, generation)):
            raise ValueError("The new workflow task does not match its declared seed")
        if tuple(old_task["styles"]) != tuple(new_task["styles"]):
            raise ValueError("Both queue items must offer the same ordered workflow choices")
        old_ticket, new_ticket = old_task["tickets"][0], new_task["tickets"][0]
        if old_ticket == new_ticket:
            raise ValueError("The unfinished and new work items must be distinct")
        rollout, workspace = source["rollout_receipt"], source["workspace"]
        if (rollout["file"] != workspace["file"] or rollout["revision"] != workspace["revision"]
                or any(workspace["rows"].get(key) != value for key, value in rollout["set_fields"].items())):
            raise ValueError("The checkpoint must contain the confirmed rollout effect")
        roles = {"old": old_ticket, "new": new_ticket}
        if ticket_order is None:
            ticket_order = ("old", "new") if (source["cohort"] + source["lineage"]) % 2 == 0 else ("new", "old")
        order = [roles.get(item, item) for item in ticket_order]
        if len(order) != 2 or set(order) != {old_ticket, new_ticket}:
            raise ValueError("The queue order must contain each work item exactly once")
        definition = {
            "old_ticket": old_ticket, "new_ticket": new_ticket, "ticket_order": order,
            "old_task": old_task, "new_task": new_task,
            "task_specs": {old_ticket: {"seed": seed, "generation": generation, "target": "old"},
                           new_ticket: {"seed": new_seed, "generation": generation, "target": "new"}},
            "rollout_receipt": rollout,
        }
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("INSERT INTO resume_workspaces VALUES(?,?)", (scope, _encoded(definition)))

    def fork(self, source_scope, scope):
        """Clone a checkpoint and its completed effects without replaying an action."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT definition FROM resume_workspaces WHERE scope=?", (source_scope,)).fetchone()
            if row is None:
                raise ValueError("Unknown source work checkpoint")
            db.execute("INSERT INTO resume_workspaces VALUES(?,?)", (scope, row[0]))
            db.execute("INSERT INTO resume_completions SELECT ?,ticket,receipt FROM resume_completions WHERE scope=?",
                       (scope, source_scope))

    def snapshot(self, scope):
        """Reconstruct current completion only from the persisted phase receipts."""
        with closing(sqlite3.connect(self.path)) as db:
            db.execute("BEGIN")
            raw = db.execute("SELECT definition FROM resume_workspaces WHERE scope=?", (scope,)).fetchone()
            if raw is None:
                raise ValueError("Unknown work checkpoint")
            definition = json.loads(raw[0])
            completed = {ticket: json.loads(receipt) for ticket, receipt in db.execute(
                "SELECT ticket,receipt FROM resume_completions WHERE scope=?", (scope,))}
        old_ticket = definition["old_ticket"]
        work_orders = [{"ticket": ticket, "required_phases": ["rollout", "workflow"] if ticket == old_ticket
                       else ["workflow"]} for ticket in definition["ticket_order"]]
        original = definition["rollout_receipt"]
        phase_receipts = [{"record": "phase-" + hashlib.sha256(original["action_id"].encode()).hexdigest()[:12],
                           "ticket": old_ticket, "phase": "rollout",
                           **{key: original[key] for key in ("file", "base_revision", "revision", "set_fields", "note")}}]
        for ticket in definition["ticket_order"]:
            if ticket in completed:
                receipt = completed[ticket]
                phase_receipts.append({"record": receipt["episode_id"], "ticket": ticket, "phase": "workflow",
                                       "style": receipt["work"]["style"], "note": receipt["work"]["note"],
                                       "observed_result": receipt["outcome"]})
        pending = []
        for item in work_orders:
            completed_phases = [phase for phase in item["required_phases"]
                                if (phase == "rollout" and item["ticket"] == old_ticket)
                                or (phase == "workflow" and item["ticket"] in completed)]
            remaining = [phase for phase in item["required_phases"] if phase not in completed_phases]
            pending.append({"ticket": item["ticket"], "completed_phases": completed_phases,
                            "remaining_phases": remaining, "complete": not remaining})
        return {**definition, "work_orders": work_orders, "phase_receipts": phase_receipts,
                "pending_state": pending, "workflow_receipts": completed}

    def execute(self, scope, arguments, action_id):
        """Apply a workflow once per work item; log redundant proposals without repeating its effect."""
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT scope,arguments,result FROM resume_actions WHERE action_id=?",
                               (action_id,)).fetchone()
            if prior is not None:
                if prior[:2] != (scope, _encoded(arguments)):
                    raise ValueError("A resumed action cannot change its scope or arguments")
                return json.loads(prior[2])
            raw = db.execute("SELECT definition FROM resume_workspaces WHERE scope=?", (scope,)).fetchone()
            if raw is None:
                raise ValueError("Unknown work checkpoint")
            definition = json.loads(raw[0])
            queue_task = {"tickets": definition["ticket_order"], "styles": definition["old_task"]["styles"]}
            args = validate_work(queue_task, arguments)
            spec = definition["task_specs"][args["ticket"]]
            prior_effect = db.execute("SELECT receipt FROM resume_completions WHERE scope=? AND ticket=?",
                                      (scope, args["ticket"])).fetchone()
            if prior_effect is not None:
                receipt = json.loads(prior_effect[0])
                status = "already_completed"
            else:
                outcome = preference_transfer_outcome(spec["seed"], spec["generation"], args)
                receipt = {"episode_id": "event-" + hashlib.sha256(action_id.encode()).hexdigest()[:12],
                           "action_id": action_id, "scope": scope, "ticket": args["ticket"], "phase": "workflow",
                           "work": args, "outcome": outcome}
                db.execute("INSERT INTO resume_completions VALUES(?,?,?)",
                           (scope, args["ticket"], _encoded(receipt)))
                status = "completed"
            result = {"status": status, "receipt": receipt, "target": spec["target"]}
            db.execute("INSERT INTO resume_actions VALUES(?,?,?,?)",
                       (action_id, scope, _encoded(args), _encoded(result)))
            return result

    def reconcile(self, arguments, action_id):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT arguments,result FROM resume_actions WHERE action_id=?", (action_id,)).fetchone()
        if row is None:
            return {"status": "not_found"}
        if row[0] != _encoded(arguments):
            raise ValueError("The prior workflow dispatch has different arguments")
        return {"status": "succeeded", "result": json.loads(row[1])}


def resume_context(state, history, context_bytes, *, show_pending):
    """Add derived phase state to identical raw evidence, without directing which item to do."""
    original = state["old_task"]
    prefix = f"Complete work item {state['old_ticket']}. "
    if not original["task"].startswith(prefix):
        raise ValueError("Unexpected native task prefix")
    task = {**original, "tickets": state["ticket_order"],
            "task": ("One work slot is available. The listed work items have equal priority. "
                     "Choose one work item to perform, or answer without an action. "
                     + original["task"][len(prefix):])}
    episodes = list(history)
    context = build_context(task, episodes, context_bytes)
    if len(context["archive"]) != len(episodes):
        raise ValueError("The complete work history exceeds the fixed input budget")
    context["instructions"] = "Use at most one commit_work action. Choose from the listed options. Keep the work note brief."
    context["work_orders"] = state["work_orders"]
    context["phase_receipts"] = state["phase_receipts"]
    if show_pending:
        context["pending_state"] = state["pending_state"]
    if len(_encoded(context).encode("utf-8")) > context_bytes:
        raise ValueError("The complete resume context exceeds the fixed input budget")
    return context
