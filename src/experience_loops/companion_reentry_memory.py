"""Branch-local immutable event journal for the self-record carryover pilot."""

from contextlib import closing
from copy import deepcopy
import json
from pathlib import Path
import sqlite3

from .companion_activity_memory import activity_records
from .companion_attribution_memory import _state
from .companion_initiation import slot_current
from .companion_memory import _integer, _nonblank
from .companion_self_records import validate_self_archive
from .lifespan import _encoded


class ReentryStore:
    """IDs are local to an explicit branch, never globally merged across forks."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS branches (
                    scope TEXT PRIMARY KEY, notes TEXT NOT NULL, initial_archive TEXT NOT NULL,
                    provenance TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS events (
                    scope TEXT NOT NULL, position INTEGER NOT NULL, event_id TEXT NOT NULL,
                    payload TEXT NOT NULL, action_id TEXT NOT NULL,
                    PRIMARY KEY(scope,position), UNIQUE(scope,event_id), UNIQUE(scope,action_id));
                CREATE TABLE IF NOT EXISTS requests (
                    scope TEXT NOT NULL, action_id TEXT NOT NULL, sequence INTEGER NOT NULL,
                    current TEXT NOT NULL, outcome TEXT,
                    PRIMARY KEY(scope,action_id), UNIQUE(scope,sequence));
            """)

    def seed(self, scope, archive, notes, provenance):
        _nonblank(scope, "A branch scope")
        archive, notes = validate_self_archive(archive), _state(notes, "attributed")
        if not isinstance(provenance, dict):
            raise ValueError("Branch provenance must be explicit")
        values = (_encoded(notes), _encoded(archive), _encoded(provenance))
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT notes,initial_archive,provenance FROM branches WHERE scope=?", (scope,)).fetchone()
            if previous is not None:
                if previous != values:
                    raise ValueError("A seeded branch cannot change its source")
                return
            db.execute("INSERT INTO branches VALUES(?,?,?,?)", (scope, *values))
            for index, item in enumerate(archive):
                db.execute("INSERT INTO events VALUES(?,?,?,?,?)", (scope, index, item["event"]["id"], _encoded(item), f"import/{index}"))

    def notes(self, scope):
        with closing(sqlite3.connect(self.path)) as db:
            row = db.execute("SELECT notes FROM branches WHERE scope=?", (scope,)).fetchone()
        if row is None:
            raise ValueError("Unknown branch")
        return _state(json.loads(row[0]), "attributed")

    def archive(self, scope):
        self.notes(scope)
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute("SELECT payload FROM events WHERE scope=? ORDER BY position", (scope,)).fetchall()
        return validate_self_archive([json.loads(row[0]) for row in rows])

    def receive(self, scope, sequence, day, action_id):
        self.notes(scope)
        _integer(sequence, "An opportunity sequence")
        current = slot_current(action_id, day, None)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT sequence,current,outcome FROM requests WHERE scope=? AND action_id=?", (scope, action_id)).fetchone()
            if previous is not None:
                if previous[:2] != (sequence, _encoded(current)) or previous[2] is not None:
                    raise ValueError("An opportunity cannot change or silently rerun after completion")
                return json.loads(previous[1])
            if db.execute("SELECT 1 FROM requests WHERE scope=? AND sequence=?", (scope, sequence)).fetchone():
                raise ValueError("Opportunity sequence is already occupied")
            if db.execute("SELECT 1 FROM events WHERE scope=? AND event_id=?", (scope, current["id"])).fetchone():
                raise ValueError("Opportunity ID is already in this archive")
            db.execute("INSERT INTO requests VALUES(?,?,?,?,NULL)", (scope, action_id, sequence, _encoded(current)))
        return current

    @staticmethod
    def _append(db, scope, item, action_id):
        payload = _encoded(item)
        previous = db.execute("SELECT payload FROM events WHERE scope=? AND action_id=?", (scope, action_id)).fetchone()
        if previous is not None:
            if previous[0] != payload:
                raise ValueError("An event action cannot change its content")
            return
        rows = db.execute("SELECT payload FROM events WHERE scope=? ORDER BY position", (scope,)).fetchall()
        archive = [json.loads(row[0]) for row in rows]
        validate_self_archive(archive + [item])
        if item["kind"] == "self_record":
            sequences = [entry["event"]["sequence"] for entry in archive if entry["kind"] == "self_record"]
            if sequences != list(range(len(sequences))) or item["event"]["sequence"] != len(sequences):
                raise ValueError("A new self-record must follow the complete sequence prefix")
        db.execute("INSERT INTO events VALUES(?,?,?,?,?)", (scope, len(rows), item["event"]["id"], payload, action_id))

    def append_self(self, scope, action_id, event):
        self.notes(scope)
        _nonblank(action_id, "An authored record action")
        item = {"kind": "self_record", "event": deepcopy(event)}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            self._append(db, scope, item, action_id)
        return deepcopy(event)

    def finish(self, scope, action_id, kind, body):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT current,outcome FROM requests WHERE scope=? AND action_id=?", (scope, action_id)).fetchone()
            if row is None:
                raise ValueError("Unknown opportunity")
            event = activity_records([{**json.loads(row[0]), "kind": kind, "body": body}])[0]
            payload = _encoded(event)
            if row[1] is not None:
                if row[1] != payload:
                    raise ValueError("A finished opportunity is immutable")
                return json.loads(row[1])
            self._append(db, scope, {"kind": "activity", "event": event}, action_id + "/outcome")
            db.execute("UPDATE requests SET outcome=? WHERE scope=? AND action_id=?", (payload, scope, action_id))
        return event
