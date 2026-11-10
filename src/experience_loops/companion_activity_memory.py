"""Durable typed activity requests and outcomes, separate from conversations.

An opportunity without a user request records user_request=None. It never
creates a user turn. A terminal missing result is distinct from choosing to
end, and a textual outcome is not automatically a response to a user.
"""

from contextlib import closing
import hashlib
import json
from pathlib import Path
import sqlite3

from .companion_memory import _integer, _nonblank
from .lifespan import _encoded


_FIELDS = {"id", "day", "user_request", "kind", "body"}
_KINDS = ("text", "end", "missing")


def _request(value):
    if value is not None:
        _nonblank(value, "An actual user request")
    return value


def _outcome(kind, body):
    if not isinstance(kind, str) or kind not in _KINDS:
        raise ValueError("An activity kind must be text, end or missing")
    if kind == "missing":
        if body is not None:
            raise ValueError("A missing activity outcome must have body=None")
    elif kind == "text":
        _nonblank(body, "A textual activity outcome")
    elif body is not None:
        _nonblank(body, "An activity end reason")
    return kind, body


def activity_records(value):
    """Validate and copy complete typed records without normalizing their text.

    IDs must be unique within this list. Days may repeat; chronological store
    order is represented by sequence, which is not part of the public record.
    """
    if not isinstance(value, list):
        raise ValueError("Activity records must be a list")
    result, seen = [], set()
    for record in value:
        if not isinstance(record, dict) or set(record) != _FIELDS:
            raise ValueError("Each activity record needs exactly id, day, user_request, kind and body")
        activity_id = _nonblank(record["id"], "An activity ID")
        if activity_id in seen:
            raise ValueError("Activity IDs must be unique within the supplied records")
        _integer(record["day"], "An activity day")
        _request(record["user_request"])
        _outcome(record["kind"], record["body"])
        seen.add(activity_id)
        result.append({key: record[key] for key in ("id", "day", "user_request", "kind", "body")})
    return result


def activity_witnesses(value):
    """Temporarily project actual role text for existing quotation validation.

    The empty user string represents no user request; it is not a stored user
    message and cannot support any nonempty quotation. End reasons project as
    actual assistant text, while end-without-reason and missing project None.
    Consumers must keep the original typed records for interpretation.
    """
    return [{"id": record["id"], "day": record["day"],
             "user": "" if record["user_request"] is None else record["user_request"],
             "assistant": record["body"]}
            for record in activity_records(value)]


class ActivityStore:
    """Receive once, then close once; no ConversationStore is read or written."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute(
                "CREATE TABLE IF NOT EXISTS activity_requests ("
                "action_id TEXT PRIMARY KEY, scope TEXT NOT NULL, sequence INTEGER NOT NULL, "
                "activity_id TEXT UNIQUE NOT NULL, arguments TEXT NOT NULL, request TEXT NOT NULL, "
                "UNIQUE(scope, sequence))"
            )
            db.execute(
                "CREATE TABLE IF NOT EXISTS activity_outcomes ("
                "action_id TEXT PRIMARY KEY REFERENCES activity_requests(action_id), "
                "kind TEXT NOT NULL CHECK(kind IN ('text','end','missing')), body TEXT, payload TEXT NOT NULL)"
            )

    def receive(self, scope, sequence, day, user_request, action_id):
        """Persist a genuine request or a request-free opportunity idempotently."""
        _nonblank(scope, "An activity scope")
        _nonblank(action_id, "An activity action ID")
        _integer(sequence, "An activity sequence")
        _integer(day, "An activity day")
        _request(user_request)
        arguments = {"scope": scope, "sequence": sequence, "day": day, "user_request": user_request}
        encoded = _encoded(arguments)
        activity_id = "activity-" + hashlib.sha256(action_id.encode("utf-8")).hexdigest()[:12]
        request = {"id": activity_id, "day": day, "user_request": user_request}
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            previous = db.execute("SELECT arguments,request FROM activity_requests WHERE action_id=?", (action_id,)).fetchone()
            if previous is not None:
                if previous[0] != encoded:
                    raise ValueError("An activity action cannot change its request or location")
                return json.loads(previous[1])
            if db.execute("SELECT 1 FROM activity_requests WHERE scope=? AND sequence=?", (scope, sequence)).fetchone() is not None:
                raise ValueError("An activity sequence already has a different action")
            if db.execute("SELECT 1 FROM activity_requests WHERE activity_id=?", (activity_id,)).fetchone() is not None:
                raise ValueError("An activity identity already belongs to a different action")
            db.execute("INSERT INTO activity_requests VALUES(?,?,?,?,?,?)",
                       (action_id, scope, sequence, activity_id, encoded, _encoded(request)))
        return request

    def finish(self, action_id, kind, body):
        """Commit an immutable text/end/missing outcome; never invent a reply."""
        _nonblank(action_id, "An activity action ID")
        _outcome(kind, body)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("PRAGMA foreign_keys=ON")
            db.execute("BEGIN IMMEDIATE")
            request = db.execute("SELECT request FROM activity_requests WHERE action_id=?", (action_id,)).fetchone()
            if request is None:
                raise ValueError("Unknown received activity action")
            outcome = {**json.loads(request[0]), "kind": kind, "body": body}
            encoded = _encoded(outcome)
            previous = db.execute("SELECT payload FROM activity_outcomes WHERE action_id=?", (action_id,)).fetchone()
            if previous is not None:
                if previous[0] != encoded:
                    raise ValueError("A finished activity cannot change its kind or body")
                return json.loads(previous[0])
            db.execute("INSERT INTO activity_outcomes VALUES(?,?,?,?)", (action_id, kind, body, encoded))
        return outcome

    def records(self, scope):
        """Read completed records in sequence order, excluding pending requests."""
        _nonblank(scope, "An activity scope")
        with closing(sqlite3.connect(self.path)) as db:
            rows = db.execute(
                "SELECT o.payload FROM activity_requests AS r JOIN activity_outcomes AS o "
                "ON o.action_id=r.action_id WHERE r.scope=? ORDER BY r.sequence", (scope,),
            ).fetchall()
        return activity_records([json.loads(row[0]) for row in rows])
