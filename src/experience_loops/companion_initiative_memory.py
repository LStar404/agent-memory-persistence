"""Visible or inherited quotation witnesses and durable received-user turns.

An inherited state must already have passed source validation at import or a
previous write. Only its exact reference triples are inherited, never unseen
parts of a source message. These checks establish provenance, not entailment.
"""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from .companion_attribution_memory import REVIEW_TOOL, _event_ids, _notes, _sources, _state
from .companion_memory import _history, _integer, _nonblank
from .lifespan import _encoded


def _reference_key(ref):
    return ref["event_id"], ref["role"], ref["quote"]


def _canonical_arguments(raw, current):
    if not isinstance(raw, dict) or set(raw) != {"base_revision", "operation", "notes"}:
        raise ValueError("review_notes expects exactly base_revision, operation and notes")
    base_revision = _integer(raw["base_revision"], "A note base revision")
    if base_revision != current["revision"]:
        raise ValueError("The note base revision is stale or invalid")
    operation = raw["operation"]
    if not isinstance(operation, str) or operation not in ("keep", "replace"):
        raise ValueError("A note operation must be keep or replace")
    notes = _notes(raw["notes"], "attributed")
    if operation == "keep" and notes != current["notes"]:
        raise ValueError("A keep operation must preserve the current notes exactly")
    return {"base_revision": base_revision, "operation": operation, "notes": notes}


def _witnesses(notes, current, visible_history):
    events = {event["id"]: event for event in _history(visible_history)}
    inherited = {_reference_key(ref) for note in current["notes"] for ref in note["refs"]}
    result, seen = [], set()
    for note in notes:
        for ref in note["refs"]:
            key = _reference_key(ref)
            event = events.get(ref["event_id"])
            message = event[ref["role"]] if event is not None else None
            if message is not None and ref["quote"] in message:
                origin = "visible"
            elif key in inherited:
                origin = "inherited"
            else:
                raise ValueError("A reference needs visible role text or an exact inherited quotation")
            if key not in seen:
                result.append({**ref, "origin": origin})
                seen.add(key)
    return result


def review_initiative_arguments(decision, state, visible_history):
    """Validate an attributed write against the actual visible-source boundary.

    ``state`` is trusted only for previously verified exact quotation triples.
    ``visible_history`` must contain just the actual source messages shown in
    this request, not the full archive or undisplayed recall results. Neither
    argument is modified. The result has only the three canonical write fields.
    """
    if (not isinstance(decision, dict) or decision.get("kind") != "tool"
            or decision.get("tool") != REVIEW_TOOL):
        raise ValueError("Expected a review_notes action")
    current = _state(state, "attributed")
    top = _event_ids(decision.get("evidence_ids", []), "Top-level evidence_ids")
    raw = decision.get("arguments")
    if isinstance(raw, dict) and "evidence_ids" in raw:
        if _event_ids(raw["evidence_ids"], "Argument evidence_ids") != top:
            raise ValueError("Argument evidence_ids must match the top-level evidence_ids")
        raw = {key: value for key, value in raw.items() if key != "evidence_ids"}
    args = _canonical_arguments(raw, current)
    if top and top != _sources(args["notes"], "attributed"):
        raise ValueError("Top-level evidence_ids must be empty or the union of note event IDs")
    _witnesses(args["notes"], current, visible_history)
    return args


def witness_origins(args, state, visible_history):
    """Return distinct validated witnesses in first-use order.

    A quote present both in visible text and an older note is recorded as
    visible. This helper accepts canonical arguments, not decision envelopes.
    """
    current = _state(state, "attributed")
    canonical = _canonical_arguments(args, current)
    return _witnesses(canonical["notes"], current, visible_history)


class PendingTurnStore:
    """Receive a user message durably, then record one immutable termination.

    This store never appends to ConversationStore. The runner first appends
    the confirmed final event (or terminal missing reply), then calls finish.
    Both stores derive the same event ID from the same action ID. A crash in
    between can be recovered by repeating that append and finish sequence.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS initiative_pending_turns ("
                "action_id TEXT PRIMARY KEY, scope TEXT NOT NULL, sequence INTEGER NOT NULL, "
                "event_id TEXT UNIQUE NOT NULL, arguments TEXT NOT NULL, payload TEXT NOT NULL, "
                "finished INTEGER NOT NULL CHECK(finished IN (0,1)), UNIQUE(scope, sequence))"
            )

    def receive(self, scope, sequence, day, user, action_id):
        """Return the original user-only event, including on a later retry."""
        _nonblank(scope, "A conversation scope")
        _nonblank(action_id, "A conversation action ID")
        _integer(sequence, "A conversation sequence")
        _integer(day, "A conversation day")
        if not isinstance(user, str):
            raise ValueError("A user message must be text")
        args = {"scope": scope, "sequence": sequence, "day": day, "user": user}
        encoded = _encoded(args)
        event_id = "dialogue-" + hashlib.sha256(action_id.encode("utf-8")).hexdigest()[:12]
        event = {"id": event_id, "day": day, "user": user, "assistant": None}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute(
                "SELECT arguments FROM initiative_pending_turns WHERE action_id=?", (action_id,),
            ).fetchone()
            if prior is not None:
                if prior[0] != encoded:
                    raise ValueError("A received turn cannot change its user message or location")
                return event
            if db.execute(
                "SELECT 1 FROM initiative_pending_turns WHERE scope=? AND sequence=?", (scope, sequence),
            ).fetchone() is not None:
                raise ValueError("A received turn sequence already has a different action")
            db.execute(
                "INSERT INTO initiative_pending_turns VALUES(?,?,?,?,?,?,0)",
                (action_id, scope, sequence, event_id, encoded, _encoded(event)),
            )
        return event

    def finish(self, action_id, assistant):
        """Close a received turn once; None is a terminal missing reply."""
        _nonblank(action_id, "A conversation action ID")
        if assistant is not None and not isinstance(assistant, str):
            raise ValueError("An assistant message must be text or None")
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute(
                "SELECT payload, finished FROM initiative_pending_turns WHERE action_id=?", (action_id,),
            ).fetchone()
            if prior is None:
                raise ValueError("Unknown received turn action")
            event = json.loads(prior[0])
            if prior[1]:
                if event["assistant"] != assistant:
                    raise ValueError("A finished turn cannot change its assistant reply")
                return
            event["assistant"] = assistant
            db.execute(
                "UPDATE initiative_pending_turns SET payload=?, finished=1 WHERE action_id=?",
                (_encoded(event), action_id),
            )

    def read(self, action_id):
        """Read a fresh snapshot, distinguishing pending from terminal None."""
        _nonblank(action_id, "A conversation action ID")
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT scope, sequence, payload, finished FROM initiative_pending_turns WHERE action_id=?",
                (action_id,),
            ).fetchone()
        if row is None:
            raise ValueError("Unknown received turn action")
        return {"action_id": action_id, "scope": row[0], "sequence": row[1],
                "event": json.loads(row[2]), "finished": bool(row[3])}
