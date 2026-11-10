"""Immutable conversation events and optional source-linked conversation notes."""

from __future__ import annotations

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from .lifespan import _encoded


NOTE_TOOL = "write_notes"
NOTES_TOOL = NOTE_TOOL
TOOL = NOTE_TOOL


def _nonblank(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be nonempty text")
    return value


def _integer(value, name):
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")
    return value


def _history(history):
    """Copy complete visible events without rewriting their messages."""
    result, seen = [], set()
    for event in history:
        if not isinstance(event, dict) or set(event) != {"id", "day", "user", "assistant"}:
            raise ValueError("Each conversation event needs exactly id, day, user and assistant")
        event_id = _nonblank(event["id"], "A conversation event ID")
        if event_id in seen:
            raise ValueError("Visible conversation event IDs must be unique")
        _integer(event["day"], "A conversation day")
        if not isinstance(event["user"], str):
            raise ValueError("A user message must be text")
        if event["assistant"] is not None and not isinstance(event["assistant"], str):
            raise ValueError("An assistant message must be text or None")
        seen.add(event_id)
        result.append(dict(event))
    return result


def _notes(value, available_ids=None):
    if not isinstance(value, list) or len(value) > 6:
        raise ValueError("Notes must be a list of zero to six entries")
    result, keys = [], set()
    for entry in value:
        if not isinstance(entry, dict) or set(entry) != {"key", "text", "source_ids"}:
            raise ValueError("Each note needs exactly key, text and source_ids")
        key = _nonblank(entry["key"], "A note key")
        _nonblank(entry["text"], "A note")
        refs = entry["source_ids"]
        if key in keys:
            raise ValueError("Note keys must be unique")
        if (not isinstance(refs, list) or not refs
                or any(not isinstance(ref, str) or not ref.strip() for ref in refs)
                or len(refs) != len(set(refs))):
            raise ValueError("A note must cite distinct nonempty source IDs")
        if available_ids is not None and any(ref not in available_ids for ref in refs):
            raise ValueError("A note may only cite visible conversation events")
        keys.add(key)
        result.append({"key": key, "text": entry["text"], "source_ids": list(refs)})
    return result


def _arguments(arguments, available_ids=None):
    if not isinstance(arguments, dict) or set(arguments) != {"base_revision", "notes"}:
        raise ValueError("write_notes expects exactly base_revision and notes")
    return {
        "base_revision": _integer(arguments["base_revision"], "A note base revision"),
        "notes": _notes(arguments["notes"], available_ids),
    }


def _state(state):
    if not isinstance(state, dict) or set(state) != {"revision", "notes"}:
        raise ValueError("A notes state needs exactly revision and notes")
    return {
        "revision": _integer(state["revision"], "A notes revision"),
        "notes": _notes(state["notes"]),
    }


def _refs(value):
    if not isinstance(value, list) or any(not isinstance(ref, str) or not ref.strip() for ref in value):
        raise ValueError("evidence_ids must contain nonempty strings")
    return set(value)


def note_arguments(decision, state, history):
    """Validate representation, revision and visible IDs, not a note's meaning."""
    if (not isinstance(decision, dict) or decision.get("kind") != "tool"
            or decision.get("tool") != NOTE_TOOL):
        raise ValueError("Expected a write_notes action")
    events = _history(history)
    refs = _refs(decision.get("evidence_ids", []))
    raw = decision.get("arguments")
    if isinstance(raw, dict) and "evidence_ids" in raw:
        if _refs(raw["evidence_ids"]) != refs:
            raise ValueError("Duplicated evidence_ids must match the decision's evidence_ids")
        raw = {key: value for key, value in raw.items() if key != "evidence_ids"}
    args = _arguments(raw, {event["id"] for event in events})
    current = _state(state)
    if args["base_revision"] != current["revision"]:
        raise ValueError("The note base revision is stale or invalid")
    union = {ref for note in args["notes"] for ref in note["source_ids"]}
    if refs and refs != union:
        raise ValueError("Top-level evidence_ids must be empty or match the union of note sources")
    return args


class ConversationStore:
    """Record received messages, keeping missing confirmed replies as None."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS conversation_events ("
                "action_id TEXT PRIMARY KEY, scope TEXT NOT NULL, sequence INTEGER NOT NULL, "
                "event_id TEXT UNIQUE NOT NULL, arguments TEXT NOT NULL, payload TEXT NOT NULL, "
                "UNIQUE(scope, sequence))"
            )

    def append(self, scope, sequence, day, user, assistant, action_id):
        _nonblank(scope, "A conversation scope")
        _nonblank(action_id, "A conversation action ID")
        _integer(sequence, "A conversation sequence")
        _integer(day, "A conversation day")
        if not isinstance(user, str):
            raise ValueError("A user message must be text")
        if assistant is not None and not isinstance(assistant, str):
            raise ValueError("An assistant message must be text or None")
        args = {"scope": scope, "sequence": sequence, "day": day, "user": user, "assistant": assistant}
        encoded = _encoded(args)
        event_id = "dialogue-" + hashlib.sha256(action_id.encode("utf-8")).hexdigest()[:12]
        event = {"id": event_id, "day": day, "user": user, "assistant": assistant}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute(
                "SELECT arguments, payload FROM conversation_events WHERE action_id=?", (action_id,),
            ).fetchone()
            if prior is not None:
                if prior[0] != encoded:
                    raise ValueError("A conversation action cannot change its messages or location")
                return json.loads(prior[1])
            if db.execute(
                "SELECT 1 FROM conversation_events WHERE scope=? AND sequence=?", (scope, sequence),
            ).fetchone() is not None:
                raise ValueError("A conversation sequence already has a different action")
            db.execute(
                "INSERT INTO conversation_events VALUES(?,?,?,?,?,?)",
                (action_id, scope, sequence, event_id, encoded, _encoded(event)),
            )
        return event

    def records(self, scope):
        _nonblank(scope, "A conversation scope")
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT payload FROM conversation_events WHERE scope=? ORDER BY sequence", (scope,),
            ).fetchall()
        return [json.loads(row[0]) for row in rows]


class CompanionNotes:
    """Persist model-authored notes and immutable replacement receipts together."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS companion_notes (scope TEXT PRIMARY KEY, state TEXT NOT NULL)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS companion_note_actions (action_id TEXT PRIMARY KEY, "
                "scope TEXT NOT NULL, arguments TEXT NOT NULL, receipt TEXT NOT NULL)"
            )

    def initialize(self, scope):
        _nonblank(scope, "A notes scope")
        state = {"revision": 0, "notes": []}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM companion_notes WHERE scope=?", (scope,)).fetchone() is not None:
                raise ValueError("The notes scope is already initialized")
            db.execute("INSERT INTO companion_notes VALUES(?,?)", (scope, _encoded(state)))
        return state

    def read(self, scope):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT state FROM companion_notes WHERE scope=?", (scope,)).fetchone()
        if row is None:
            raise ValueError("Unknown notes scope")
        return _state(json.loads(row[0]))

    def replace(self, scope, arguments, action_id):
        _nonblank(scope, "A notes scope")
        _nonblank(action_id, "A notes action ID")
        args = _arguments(arguments)
        encoded = _encoded(args)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute(
                "SELECT scope, arguments, receipt FROM companion_note_actions WHERE action_id=?", (action_id,),
            ).fetchone()
            if prior is not None:
                if prior[:2] != (scope, encoded):
                    raise ValueError("A notes action cannot change its scope or arguments")
                return json.loads(prior[2])
            row = db.execute("SELECT state FROM companion_notes WHERE scope=?", (scope,)).fetchone()
            if row is None:
                raise ValueError("Unknown notes scope")
            before = _state(json.loads(row[0]))
            if args["base_revision"] != before["revision"]:
                raise ValueError("The note base revision is stale or invalid")
            after = {"revision": before["revision"] + 1, "notes": args["notes"]}
            receipt = {
                "action_id": action_id, "scope": scope, "base_revision": before["revision"],
                "revision": after["revision"], "before": before, "after": after,
            }
            db.execute(
                "INSERT INTO companion_note_actions VALUES(?,?,?,?)", (action_id, scope, encoded, _encoded(receipt)),
            )
            db.execute("UPDATE companion_notes SET state=? WHERE scope=?", (_encoded(after), scope))
        return receipt

    def reconcile(self, arguments, action_id):
        args = _arguments(arguments)
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute(
                "SELECT arguments, receipt FROM companion_note_actions WHERE action_id=?", (action_id,),
            ).fetchone()
        if row is None:
            return {"status": "not_found"}
        if row[0] != _encoded(args):
            raise ValueError("The prior notes action has different arguments")
        return {"status": "succeeded", "result": json.loads(row[1])}


def _bounded(context, cap):
    if type(cap) is not int or cap < 1:
        raise ValueError("The context cap must be a positive integer")
    if len(_encoded(context).encode("utf-8")) > cap:
        raise ValueError("The complete conversation context exceeds the fixed input budget")
    return context


def dialogue_context(current, history, state_or_None, cap):
    if not isinstance(current, dict) or set(current) != {"day", "text"}:
        raise ValueError("A current message needs exactly day and text")
    _integer(current["day"], "A conversation day")
    if not isinstance(current["text"], str):
        raise ValueError("The current message must be text")
    context = {
        "instructions": "请自然、简短地回应当前消息，将回复写在 answer 中。",
        "tools": [],
        "history": _history(history),
        "current": dict(current),
    }
    if state_or_None is not None:
        context["notes"] = _state(state_or_None)
    return _bounded(context, cap)


def notes_context(history, state, cap):
    context = {
        "instructions": "阅读对话记录，可用 write_notes 替换供后续对话使用的简短笔记，也可直接回答以保持笔记不变。",
        "tools": [{
            "name": NOTE_TOOL,
            "description": (
                "参数为 base_revision（current_notes.revision）和 notes（零至六条）。"
                "每条仅含 key、text、source_ids；key 为不重复的非空文本，text 为非空文本，"
                "source_ids 为不重复且非空的可见对话记录 id 列表。notes 为空表示清空笔记。"
                "顶层 evidence_ids 可为空，否则须等于所有 source_ids 的并集。"
            ),
        }],
        "history": _history(history),
        "current_notes": _state(state),
    }
    return _bounded(context, cap)
