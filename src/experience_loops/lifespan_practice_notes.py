"""Model-authored advisory practices with versioned, source-linked replacements."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3

from .lifespan import _encoded, build_context


PRACTICE_TOOL = "write_practices"
TOOL = PRACTICE_TOOL
WORK_FAMILIES = ("release", "inventory", "route")
PRACTICE_FAMILIES = ("any", *WORK_FAMILIES)
WORKFLOWS = ("review_first", "draft_first")


def _rules(value, available_ids=None):
    """Check representation and cited IDs, without grading the model's inference."""
    if not isinstance(value, list) or len(value) > 4:
        raise ValueError("Practices must be a list of zero to four rules")
    result, scopes = [], set()
    for rule in value:
        if not isinstance(rule, dict) or set(rule) != {"work_family", "workflow", "reason", "evidence_ids"}:
            raise ValueError("Each practice needs work_family, workflow, reason and evidence_ids")
        family, workflow, reason, refs = (rule[key] for key in ("work_family", "workflow", "reason", "evidence_ids"))
        if not isinstance(family, str) or family not in PRACTICE_FAMILIES or family in scopes:
            raise ValueError("Practice work families must be available and unique")
        if not isinstance(workflow, str) or workflow not in WORKFLOWS:
            raise ValueError("Choose an available workflow direction")
        if not isinstance(reason, str) or len(reason) > 100:
            raise ValueError("A practice reason must be text of at most 100 characters")
        if (not isinstance(refs, list) or not refs
                or any(not isinstance(ref, str) or not ref for ref in refs)
                or len(refs) != len(set(refs))):
            raise ValueError("Each practice must cite distinct, nonempty receipt IDs")
        if available_ids is not None and any(ref not in available_ids for ref in refs):
            raise ValueError("A practice may only cite receipts visible in this review")
        scopes.add(family)
        result.append({"work_family": family, "workflow": workflow, "reason": reason, "evidence_ids": list(refs)})
    return result


def _arguments(arguments, available_ids=None):
    if not isinstance(arguments, dict) or set(arguments) != {"base_revision", "rules"}:
        raise ValueError("write_practices expects exactly base_revision and rules")
    revision = arguments["base_revision"]
    if type(revision) is not int or revision < 0:
        raise ValueError("A practice base revision must be a nonnegative integer")
    return {"base_revision": revision, "rules": _rules(arguments["rules"], available_ids)}


def _state(state):
    if not isinstance(state, dict) or set(state) != {"revision", "rules"}:
        raise ValueError("A practice state needs revision and rules")
    revision = state["revision"]
    if type(revision) is not int or revision < 0:
        raise ValueError("A practice revision must be a nonnegative integer")
    return {"revision": revision, "rules": _rules(state["rules"])}


def practice_arguments(decision, current, episodes):
    """Validate a proposed replacement against its visible immutable sources.

    Applicability and workflow recommendations remain model choices. A valid
    citation is not treated as proof that its reasoning or scope is correct.
    """
    if (not isinstance(decision, dict) or decision.get("kind") != "tool"
            or decision.get("tool") != PRACTICE_TOOL):
        raise ValueError("Expected a write_practices action")
    ids = [episode["episode_id"] for episode in episodes]
    if (any(not isinstance(ref, str) or not ref for ref in ids) or len(ids) != len(set(ids))):
        raise ValueError("Visible practice evidence must have distinct receipt IDs")
    refs = decision.get("evidence_ids", [])
    if not isinstance(refs, list) or any(not isinstance(ref, str) or not ref for ref in refs):
        raise ValueError("Top-level evidence_ids must contain nonempty strings")
    raw_args = decision.get("arguments")
    if isinstance(raw_args, dict) and "evidence_ids" in raw_args:
        repeated = raw_args["evidence_ids"]
        if (not isinstance(repeated, list)
                or any(not isinstance(ref, str) or not ref for ref in repeated)
                or set(repeated) != set(refs)):
            raise ValueError("Duplicated evidence_ids must match the decision's evidence_ids")
        # Normalize only redundant envelope metadata, preserving the raw decision
        # in the call log. The durable store still accepts canonical arguments.
        raw_args = {key: value for key, value in raw_args.items() if key != "evidence_ids"}
    args = _arguments(raw_args, set(ids))
    state = _state(current)
    if args["base_revision"] != state["revision"]:
        raise ValueError("The practice base revision is stale or invalid")
    union = {ref for rule in args["rules"] for ref in rule["evidence_ids"]}
    if (not isinstance(refs, list) or any(not isinstance(ref, str) or not ref for ref in refs)
            or (refs and set(refs) != union)):
        raise ValueError("Top-level evidence_ids must be empty or match the union of rule citations")
    return args


class PracticeStore:
    """Keep advisory state and its immutable action receipt in one transaction."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS practice_states (scope TEXT PRIMARY KEY, state TEXT NOT NULL)")
            db.execute("CREATE TABLE IF NOT EXISTS practice_actions (action_id TEXT PRIMARY KEY, scope TEXT NOT NULL, "
                       "arguments TEXT NOT NULL, receipt TEXT NOT NULL)")

    def initialize(self, scope):
        if not isinstance(scope, str) or not scope:
            raise ValueError("A practice scope must be a nonempty string")
        state = {"revision": 0, "rules": []}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM practice_states WHERE scope=?", (scope,)).fetchone() is not None:
                raise ValueError("The practice scope is already initialized")
            db.execute("INSERT INTO practice_states VALUES(?,?)", (scope, _encoded(state)))
        return state

    def read(self, scope):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT state FROM practice_states WHERE scope=?", (scope,)).fetchone()
        if row is None:
            raise ValueError("Unknown practice scope")
        return _state(json.loads(row[0]))

    def replace(self, scope, arguments, action_id):
        """Apply one explicit replacement, preserving earlier versions in receipts."""
        args = _arguments(arguments)
        if not isinstance(action_id, str) or not action_id:
            raise ValueError("A practice action needs a nonempty action ID")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT scope,arguments,receipt FROM practice_actions WHERE action_id=?",
                               (action_id,)).fetchone()
            if prior is not None:
                if prior[:2] != (scope, _encoded(args)):
                    raise ValueError("A practice action cannot change its scope or arguments")
                return json.loads(prior[2])
            raw = db.execute("SELECT state FROM practice_states WHERE scope=?", (scope,)).fetchone()
            if raw is None:
                raise ValueError("Unknown practice scope")
            before = _state(json.loads(raw[0]))
            if args["base_revision"] != before["revision"]:
                raise ValueError("The practice base revision is stale or invalid")
            after = {"revision": before["revision"] + 1, "rules": args["rules"]}
            receipt = {"action_id": action_id, "scope": scope, "base_revision": before["revision"],
                       "revision": after["revision"], "before": before, "after": after}
            db.execute("INSERT INTO practice_actions VALUES(?,?,?,?)",
                       (action_id, scope, _encoded(args), _encoded(receipt)))
            db.execute("UPDATE practice_states SET state=? WHERE scope=?", (_encoded(after), scope))
        return receipt

    def reconcile(self, arguments, action_id):
        args = _arguments(arguments)
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT arguments,receipt FROM practice_actions WHERE action_id=?", (action_id,)).fetchone()
        if row is None:
            return {"status": "not_found"}
        if row[0] != _encoded(args):
            raise ValueError("The prior practice action has different arguments")
        return {"status": "succeeded", "result": json.loads(row[1])}


def resolve_practice(state, family):
    """Resolve advisory applicability for offline analysis; this does not constrain work."""
    if family not in WORK_FAMILIES:
        raise ValueError("Choose a supported work family")
    if state is None:
        return None
    rules = {rule["work_family"]: rule["workflow"] for rule in _state(state)["rules"]}
    return rules.get(family, rules.get("any"))


def _complete_archive(task, episodes, context_bytes):
    episodes = list(episodes)
    context = build_context(task, episodes, context_bytes)
    if len(context["archive"]) != len(episodes):
        raise ValueError("The complete practice evidence exceeds the fixed input budget")
    return context


def practice_review_context(episodes, current, context_bytes):
    task = {
        "task": "Review completed work records. You may save brief reusable workflow practices or leave the notes unchanged.",
        "tickets": (), "styles": (),
    }
    context = _complete_archive(task, episodes, context_bytes)
    context.update(
        instructions="Use write_practices at most once to replace the notes, or answer directly to leave them unchanged.",
        tools=[{
            "name": PRACTICE_TOOL,
            "description": (
                "Arguments: base_revision (current_practices.revision), rules (zero to four rules). "
                "Each rule has work_family, workflow, reason (at most 100 characters), and evidence_ids "
                "(nonempty distinct archive IDs). Use each work_family at most once. "
                "A family-specific rule takes precedence over any. An empty rules list clears the notes. "
                "Top-level evidence_ids must be empty or the union of rule citations."
            ),
        }],
        options={"work_family": list(PRACTICE_FAMILIES), "workflow": list(WORKFLOWS)},
        current_practices=_state(current),
    )
    if len(_encoded(context).encode("utf-8")) > context_bytes:
        raise ValueError("The practice review and full evidence exceed the fixed input budget")
    return context


def practice_work_context(task, episodes, state, context_bytes, *, family):
    if family not in WORK_FAMILIES:
        raise ValueError("Choose a supported work family")
    context = _complete_archive(task, episodes, context_bytes)
    context["work_family"] = family
    if state is not None:
        context["practices"] = _state(state)
    if len(_encoded(context).encode("utf-8")) > context_bytes:
        raise ValueError("The work task, practices and full evidence exceed the fixed input budget")
    return context
