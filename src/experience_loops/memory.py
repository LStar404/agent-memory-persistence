"""Versioned evidence and declared derivation support, stored with SQLite.

Support alternatives use OR-of-AND semantics: any fully active alternative
supports a derived record. Losing support means ``stale``, not ``false``.
Edges supplied by callers are declarations (possibly model hypotheses), not
proofs of actual model reasoning or of a statement's truth.

The design borrows versioned-state and provenance concepts from public memory
research; this implementation contains no copied third-party source code.
Retractions preserve original payloads and record the authorizing evidence.
"""

from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from os import PathLike
from typing import Any, Iterator


class RevisionConflict(ValueError):
    """The caller's expected memory revision is no longer current."""


class RecordConflict(ValueError):
    """A record ID was reused with a different immutable payload."""


def _text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _check_limit(limit: int) -> None:
    if type(limit) is not int or not 0 <= limit < 2**63:
        raise ValueError("limit must be a nonnegative signed 64-bit integer")


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _supports(value: Any) -> list[list[str]]:
    if not isinstance(value, (list, tuple)) or not value:
        raise ValueError("support_sets must contain at least one nonempty support set")
    alternatives: set[tuple[str, ...]] = set()
    for members in value:
        if not isinstance(members, (list, tuple)) or not members:
            raise ValueError("each support set must be a nonempty list of record IDs")
        alternatives.add(tuple(sorted({_text(member, "support ID") for member in members})))
    return [list(members) for members in sorted(alternatives)]


def _evidence_payload(
    id: str, text: str, subject: str, dimension: str, source: str, accepted: bool,
) -> dict[str, Any]:
    if not isinstance(accepted, bool):
        raise ValueError("accepted must be a boolean")
    return {
        "id": _text(id, "id"), "kind": "evidence", "text": _text(text, "text"),
        "subject": _text(subject, "subject"),
        "dimension": _text(dimension, "dimension"),
        "source": _text(source, "source"), "accepted": accepted, "support_sets": [],
    }


class MemoryStore:
    """Immutable record payloads with transactional revisions and status updates.

    ``retract`` returns only IDs whose statuses changed, including its target,
    in insertion order. Replaying the same target/correction pair returns an
    empty list. Expected revisions are checked even for an idempotent replay.
    A retracted record cannot be resurrected by replaying its creation.
    """

    def __init__(self, path: str | PathLike[str]) -> None:
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(
            str(path), timeout=10, isolation_level=None, check_same_thread=False
        )
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA foreign_keys = ON")
        with self._transaction():
            self._connection.execute(
                "CREATE TABLE IF NOT EXISTS memory_cursor "
                "(singleton INTEGER PRIMARY KEY CHECK(singleton = 1), "
                "cursor INTEGER NOT NULL CHECK(cursor >= 0))"
            )
            self._connection.execute(
                "CREATE TABLE IF NOT EXISTS memory_scoped_cursors "
                "(scope TEXT PRIMARY KEY, cursor INTEGER NOT NULL CHECK(cursor >= 0))"
            )
            self._connection.execute(
                "CREATE TABLE IF NOT EXISTS memory_meta "
                "(singleton INTEGER PRIMARY KEY CHECK(singleton = 1), "
                "revision INTEGER NOT NULL CHECK(revision >= 0))"
            )
            self._connection.execute(
                "INSERT OR IGNORE INTO memory_meta(singleton, revision) VALUES(1, 0)"
            )
            self._connection.execute(
                """CREATE TABLE IF NOT EXISTS memory_records (
                    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                    record_id TEXT NOT NULL UNIQUE,
                    kind TEXT NOT NULL,
                    text TEXT NOT NULL,
                    subject TEXT NOT NULL,
                    dimension TEXT NOT NULL,
                    source TEXT NOT NULL,
                    accepted INTEGER,
                    support_sets TEXT NOT NULL,
                    status TEXT NOT NULL CHECK(status IN
                        ('active', 'unaccepted', 'stale', 'retracted')),
                    payload_json TEXT NOT NULL,
                    created_revision INTEGER NOT NULL,
                    updated_revision INTEGER NOT NULL
                )"""
            )
            # Cover both newest-first directory reads and exact scope counts.
            self._connection.execute(
                """CREATE INDEX IF NOT EXISTS memory_active_evidence_scope
                   ON memory_records(subject, dimension, sequence, record_id)
                   WHERE status = 'active' AND kind = 'evidence'"""
            )
            self._connection.execute(
                """CREATE TABLE IF NOT EXISTS memory_retractions (
                    target_id TEXT PRIMARY KEY REFERENCES memory_records(record_id),
                    correction_id TEXT NOT NULL REFERENCES memory_records(record_id),
                    revision INTEGER NOT NULL
                )"""
            )

    @contextmanager
    def _transaction(self, expected_revision: int | None = None) -> Iterator[None]:
        if expected_revision is not None and (
            isinstance(expected_revision, bool)
            or not isinstance(expected_revision, int)
            or expected_revision < 0
        ):
            raise ValueError("expected_revision must be a nonnegative integer")
        with self._lock:
            self._connection.execute("BEGIN IMMEDIATE")
            try:
                if expected_revision is not None:
                    current = self._revision()
                    if current != expected_revision:
                        raise RevisionConflict(
                            f"Expected revision {expected_revision}; current revision is {current}"
                        )
                yield
                self._connection.execute("COMMIT")
            except BaseException:
                self._connection.execute("ROLLBACK")
                raise

    def _revision(self) -> int:
        return self._connection.execute(
            "SELECT revision FROM memory_meta WHERE singleton = 1"
        ).fetchone()[0]

    @staticmethod
    def _cursor_scope(subject, dimension):
        # Keep the original singleton for unscoped runs and historical pilots.
        if subject is None and dimension is None:
            return "memory_cursor", "singleton", 1
        if subject is not None:
            _text(subject, "subject")
        if dimension is not None:
            _text(dimension, "dimension")
        return "memory_scoped_cursors", "scope", _json([subject, dimension])

    def read_cursor(self, *, subject=None, dimension=None) -> int:
        """Last decision boundary for exactly this view, or zero if not yet opened."""
        table, column, key = self._cursor_scope(subject, dimension)
        with self._lock:
            row = self._connection.execute(
                f"SELECT cursor FROM {table} WHERE {column} = ?", (key,)
            ).fetchone()
            return row["cursor"] if row else 0

    def start_cursor(self, *, subject=None, dimension=None) -> int:
        """Freeze the first prehistory boundary, including an empty revision zero."""
        table, column, key = self._cursor_scope(subject, dimension)
        with self._transaction():
            self._connection.execute(
                f"INSERT OR IGNORE INTO {table}({column}, cursor) VALUES(?, ?)",
                (key, self._revision()),
            )
            return self.read_cursor(subject=subject, dimension=dimension)

    def write_cursor(self, revision: int, *, subject=None, dimension=None,
                     require_current: bool = False) -> None:
        """Require the verified revision at runtime. Pilots may reset a fixed boundary."""
        if type(revision) is not int or revision < 0:
            raise ValueError("cursor must be a non-negative integer")
        table, column, key = self._cursor_scope(subject, dimension)
        with self._transaction(revision if require_current else None):
            self._connection.execute(
                f"INSERT INTO {table}({column}, cursor) VALUES(?, ?) "
                f"ON CONFLICT({column}) DO UPDATE SET cursor = excluded.cursor",
                (key, revision),
            )

    @property
    def revision(self) -> int:
        with self._lock:
            return self._revision()

    def _advance_revision(self) -> int:
        self._connection.execute(
            "UPDATE memory_meta SET revision = revision + 1 WHERE singleton = 1"
        )
        return self._revision()

    def _row(self, record_id: str) -> sqlite3.Row | None:
        return self._connection.execute(
            "SELECT * FROM memory_records WHERE record_id = ?", (record_id,)
        ).fetchone()

    @staticmethod
    def _record(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": row["record_id"],
            "kind": row["kind"],
            "text": row["text"],
            "subject": row["subject"],
            "dimension": row["dimension"],
            "source": row["source"],
            "status": row["status"],
            "support_sets": json.loads(row["support_sets"]),
            "accepted": bool(row["accepted"]) if row["accepted"] is not None else None,
            "created_revision": row["created_revision"],
            "updated_revision": row["updated_revision"],
        }

    def get(self, id: str) -> dict[str, Any] | None:
        _text(id, "id")
        with self._lock:
            row = self._row(id)
            return self._record(row) if row is not None else None

    def records(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                self._record(row)
                for row in self._connection.execute(
                    "SELECT * FROM memory_records ORDER BY sequence"
                ).fetchall()
            ]

    @contextmanager
    def _read_transaction(self) -> Iterator[None]:
        with self._lock:
            self._connection.execute("BEGIN")
            try:
                yield
                self._connection.execute("COMMIT")
            except BaseException:
                self._connection.execute("ROLLBACK")
                raise

    def _window_records(
        self, where: str, parameters: list[str], limit: int | None, *, metadata_only: bool,
    ) -> list[dict[str, Any]]:
        """Read filtered rows under the caller's lock. Never fetch bodies for an index."""
        columns = "record_id AS id, dimension" if metadata_only else "*"
        query = f"SELECT {columns} FROM memory_records{where} ORDER BY sequence"
        if limit is None:
            rows = self._connection.execute(query, parameters)
        else:
            rows = reversed(self._connection.execute(
                query + " DESC LIMIT ?", (*parameters, limit),
            ).fetchall())
        return [dict(row) if metadata_only else self._record(row) for row in rows]

    def recent_evidence(
        self, limit: int, *, self_only: bool = False,
    ) -> list[dict[str, Any]]:
        """Read recent active observations in one query, without counting older rows."""
        _check_limit(limit)
        if not isinstance(self_only, bool):
            raise ValueError("self_only must be a boolean")
        where = " WHERE kind = 'evidence' AND status = 'active'"
        if self_only:
            where += " AND source = 'self'"
        with self._lock:
            return self._window_records(where, [], limit, metadata_only=False)

    def read_window(
        self, *, subject: str | None = None, dimension: str | None = None,
        kind: str | None = None, record_id: str | None = None, limit: int | None = None,
        active_only: bool = True, self_only: bool = False, metadata_only: bool = False,
    ) -> dict[str, Any]:
        """Read the latest matching records in chronological order at one revision.

        Omissions count matching rows outside the limit or hidden because their
        dependencies cannot be resolved within the requested scope. The special
        kind "derived" includes all non-evidence records. Metadata entries
        contain only the record ID and dimension. Within a subject or dimension,
        suppress entire support alternatives crossing the requested scope.
        Stored records and the support graph remain unchanged.
        """
        if limit is not None:
            _check_limit(limit)
        for name, flag in (("active_only", active_only), ("self_only", self_only),
                           ("metadata_only", metadata_only)):
            if not isinstance(flag, bool):
                raise ValueError(f"{name} must be a boolean")

        filters, parameters = [], []
        if active_only:
            filters.append("status = 'active'")
        if self_only:
            filters.append("source = 'self'")
        if kind == "derived":
            filters.append("kind != 'evidence'")
        elif kind is not None:
            filters.append("kind = ?")
            parameters.append(_text(kind, "kind"))
        for field, value in (("subject", subject), ("dimension", dimension), ("record_id", record_id)):
            if value is not None:
                filters.append(f"{field} = ?")
                parameters.append(_text(value, field))
        where = " WHERE " + " AND ".join(filters) if filters else ""

        with self._read_transaction():
            revision = self._revision()
            records = self._window_records(where, parameters, limit, metadata_only=metadata_only)
            omitted = 0
            # A short window or a unique ID already gives the exact count.
            if limit == len(records) and (record_id is None or limit == 0):
                total = self._connection.execute(
                    "SELECT COUNT(*) FROM memory_records" + where, parameters,
                ).fetchone()[0]
                omitted = total - len(records)
            if (not metadata_only and (subject is not None or dimension is not None)
                    and any(r["support_sets"] for r in records)):
                visible = self._scope_supports(records, subject, dimension)
                omitted += len(records) - len(visible)
                records = visible
            return {"revision": revision, "records": records, "omitted_records": omitted}

    def _scope_supports(self, records, subject, dimension):
        """Hide pointers outside the window's scope without weakening any AND branch."""
        """Project whole support paths. A scoped claim must have a scoped basis.

        Walk the immutable DAG bottom-up, including ancestors outside a limited
        window. Only metadata is needed for those ancestors. A stale in-scope
        alternative cannot rescue an active claim based on a hidden source.
        """
        nodes = {r["id"]: r for r in records}
        visible = {}
        stack = list(reversed(nodes))
        while stack:
            key = stack[-1]
            if key in visible:
                stack.pop()
                continue
            if key not in nodes:
                row = self._connection.execute(
                    "SELECT subject, dimension, status, support_sets FROM memory_records WHERE record_id = ?",
                    (key,),
                ).fetchone()
                if (row is None or (subject is not None and row["subject"] != subject)
                        or (dimension is not None and row["dimension"] != dimension)):
                    visible[key] = False
                    continue
                nodes[key] = {"status": row["status"], "support_sets": json.loads(row["support_sets"])}
            record = nodes[key]
            branches = record["support_sets"]
            if not branches:
                visible[key] = True
                continue
            pending = {member for branch in branches for member in branch if member not in visible}
            if pending:
                stack.extend(pending)
                continue
            kept = [branch for branch in branches if all(visible[m] for m in branch)]
            visible[key] = any(record["status"] != "active"
                               or all(nodes[m]["status"] == "active" for m in branch) for branch in kept)
            if len(kept) < len(branches):
                record["support_sets"] = kept
                record["omitted_support_sets"] = len(branches) - len(kept)
        return [r for r in records if visible[r["id"]]]

    def snapshot(self) -> dict[str, Any]:
        """Read records and their revision from one SQLite read transaction."""
        with self._read_transaction():
            return {"revision": self._revision(), "records": self.records()}

    def _insert(self, payload: dict[str, Any], status: str,
                revision: int | None = None) -> dict[str, Any]:
        """Insert one record. ``revision`` lets a caller attach it to an event."""
        encoded = _json(payload)
        existing = self._row(payload["id"])
        if existing is not None:
            if existing["payload_json"] != encoded:
                raise RecordConflict(f"Record {payload['id']!r} has a different payload")
            return self._record(existing)
        revision = self._advance_revision() if revision is None else revision
        self._connection.execute(
            """INSERT INTO memory_records
                (record_id, kind, text, subject, dimension, source, accepted,
                 support_sets, status, payload_json, created_revision, updated_revision)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                payload["id"], payload["kind"], payload["text"], payload["subject"],
                payload["dimension"], payload["source"], payload["accepted"],
                _json(payload["support_sets"]), status, encoded, revision, revision,
            ),
        )
        return self._record(self._row(payload["id"]))

    def put_evidence(
        self, id: str, text: str, subject: str, dimension: str, source: str,
        accepted: bool = True,
    ) -> dict[str, Any]:
        payload = _evidence_payload(id, text, subject, dimension, source, accepted)
        with self._transaction():
            return self._insert(payload, "active" if accepted else "unaccepted")

    def derive(
        self, id: str, text: str, subject: str, dimension: str,
        support_sets: list[list[str]], expected_revision: int | None = None,
        kind: str = "belief",
    ) -> dict[str, Any]:
        kind = _text(kind, "kind")
        if kind == "evidence":
            raise ValueError("A derivation cannot masquerade as evidence")
        payload = {
            "id": _text(id, "id"), "kind": kind, "text": _text(text, "text"),
            "subject": _text(subject, "subject"),
            "dimension": _text(dimension, "dimension"),
            "source": "declared_support", "accepted": None,
            "support_sets": _supports(support_sets),
        }
        with self._transaction(expected_revision):
            statuses: dict[str, str] = {}
            for members in payload["support_sets"]:
                for support_id in members:
                    if support_id == id:
                        raise ValueError("A derived record cannot support itself")
                    support = self._row(support_id)
                    if support is None:
                        raise ValueError(f"Support record {support_id!r} does not exist")
                    statuses[support_id] = support["status"]
            active = any(
                all(statuses[support_id] == "active" for support_id in members)
                for members in payload["support_sets"]
            )
            return self._insert(payload, "active" if active else "stale")

    def retract(
        self, target_id: str, correction_id: str, expected_revision: int | None = None,
    ) -> list[str]:
        _text(target_id, "target_id")
        _text(correction_id, "correction_id")
        if target_id == correction_id:
            raise ValueError("A record cannot authorize its own retraction")
        with self._transaction(expected_revision):
            target = self._row(target_id)
            correction = self._row(correction_id)
            if target is None or correction is None:
                raise ValueError("The target and correction records must both exist")
            previous = self._connection.execute(
                "SELECT correction_id FROM memory_retractions WHERE target_id = ?",
                (target_id,),
            ).fetchone()
            # A replay acknowledges an already-committed event; it does not
            # reauthorize a new mutation, even if its correction was later revoked.
            if previous is not None:
                if previous["correction_id"] != correction_id:
                    raise RecordConflict("This target already has a different retraction")
                return []
            if correction["kind"] != "evidence" or correction["status"] != "active":
                raise ValueError("Only active evidence can authorize a retraction")
            if (target["subject"], target["dimension"]) != (
                correction["subject"], correction["dimension"]
            ):
                raise ValueError("Correction evidence must match the target subject and dimension")

            return self._apply_retraction(target, correction_id, self._advance_revision())

    def correct_self(self, target_id: str, correction_id: str, text: str) -> list[str]:
        """Replace an active self observation and invalidate its dependents atomically.

        The replacement must be new. As with retract, the result lists only
        existing records whose status changed, in insertion order.
        """
        _text(target_id, "target_id")
        with self._transaction():
            target = self._row(target_id)
            if (target is None or target["kind"] != "evidence"
                    or target["source"] != "self" or target["status"] != "active"):
                raise ValueError("Only active self evidence can be corrected")
            payload = _evidence_payload(
                correction_id, text, target["subject"], target["dimension"], "self", True,
            )
            if self._row(correction_id) is not None:
                raise RecordConflict("Correction ID already exists")
            revision = self._advance_revision()
            self._insert(payload, "active", revision=revision)
            return self._apply_retraction(target, correction_id, revision)

    def _apply_retraction(
        self, target: sqlite3.Row, correction_id: str, revision: int,
    ) -> list[str]:
        """Apply a validated retraction inside the caller's write transaction."""
        target_id = target["record_id"]
        self._connection.execute(
            "UPDATE memory_records SET status = 'retracted', updated_revision = ? "
            "WHERE record_id = ?", (revision, target_id),
        )
        self._connection.execute(
            "INSERT INTO memory_retractions(target_id, correction_id, revision) VALUES (?, ?, ?)",
            (target_id, correction_id, revision),
        )
        rows = self._connection.execute(
            "SELECT * FROM memory_records ORDER BY sequence"
        ).fetchall()
        statuses = {row["record_id"]: row["status"] for row in rows}
        changed = {target_id}
        # References must exist at insertion, and payloads cannot change:
        # insertion order is therefore a topological order of the DAG.
        for row in rows:
            if row["kind"] == "evidence" or row["status"] == "retracted":
                continue
            support_sets = json.loads(row["support_sets"])
            active = any(
                all(statuses[member] == "active" for member in members)
                for members in support_sets
            )
            status = "active" if active else "stale"
            if status != row["status"]:
                self._connection.execute(
                    "UPDATE memory_records SET status = ?, updated_revision = ? "
                    "WHERE record_id = ?", (status, revision, row["record_id"]),
                )
                statuses[row["record_id"]] = status
                changed.add(row["record_id"])
        # A retraction is a change of the current view, not only the removal
        # of a record. Without a replacement statement the derived layer can
        # end up empty, and a state-only context has nothing to act on.
        self._insert({
            "id": f"revision-of-{target_id}",
            "kind": "revision",
            "text": (f"The conclusion recorded as {target_id} no longer holds: "
                     f"it was withdrawn by correction {correction_id}."),
            "subject": target["subject"], "dimension": target["dimension"],
            "source": "retraction", "accepted": None,
            "support_sets": _supports([[correction_id]]),
        }, "active", revision=revision)
        return [row["record_id"] for row in rows if row["record_id"] in changed]

    def close(self) -> None:
        with self._lock:
            self._connection.close()
