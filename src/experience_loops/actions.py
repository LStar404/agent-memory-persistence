"""Durable action receipts with explicit recovery of ambiguous side effects.

SQLite records intent *before* dispatch. A per-action OS lock is held across
reconciliation and dispatch, so cooperating local processes cannot dispatch the
same action concurrently. The OS, rather than a timestamp, determines ownership:
a process crash releases its lock even though its receipt still says in_flight.
The persisted owner token fences journal writes and is not itself proof of life.

This is not an exactly-once external delivery guarantee. A missing receipt says
nothing about whether an external service committed. Recovery needs a definitive
provider lookup or an explicitly idempotent provider contract using action_id.
The database and lock directory must stay together on one local filesystem.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Callable, Iterator


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _runtime_owner(action_id: str) -> str | None:
    """Runtime IDs end in /model/<step> or /tool/<step>. Run IDs can contain slashes."""
    parts = action_id.rsplit("/", 2)
    if len(parts) != 3:
        return None
    run_id, kind, step = parts
    if kind in ("model", "tool") and step.isascii() and step.isdecimal():
        return run_id
    return None


class _ActionLock:
    """Nonblocking process lock; lock files are retained to avoid inode races."""

    def __init__(self, path: Path):
        self.path = path
        self.fd: int | None = None

    def acquire(self) -> bool:
        fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
            os.lseek(fd, 0, os.SEEK_SET)
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            os.close(fd)
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                return False
            raise
        self.fd = fd
        return True

    def release(self) -> None:
        if self.fd is None:
            return
        fd, self.fd = self.fd, None
        try:
            if os.name == "nt":
                import msvcrt

                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


class ActionJournal:
    """Persist immutable action inputs and reusable JSON receipts.

    ``idempotent=True`` in execute is a caller assertion about the provider, not
    a feature magically supplied by this journal. A ``not_found`` reconciliation
    must authoritatively establish that the earlier attempt cannot still commit;
    an eventually consistent lookup is an ``unknown`` result instead.
    """

    def __init__(self, path: str | os.PathLike[str]):
        self._temporary: tempfile.TemporaryDirectory[str] | None = None
        if os.fspath(path) == ":memory:":
            db_path = ":memory:"
            self._temporary = tempfile.TemporaryDirectory(prefix="action-journal-")
            self._lock_dir = Path(self._temporary.name)
        else:
            resolved = Path(path).resolve()
            resolved.parent.mkdir(parents=True, exist_ok=True)
            db_path = str(resolved)
            self._lock_dir = resolved.with_name(resolved.name + ".action-locks")
            self._lock_dir.mkdir(exist_ok=True)
        self._mutex = threading.RLock()
        self._active = 0
        self._closed = False
        self._db = sqlite3.connect(db_path, timeout=10, isolation_level=None, check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.create_function("runtime_owner", 1, _runtime_owner, deterministic=True)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA synchronous=FULL")
        self._db.execute(
            """CREATE TABLE IF NOT EXISTS action_receipts (
                action_id TEXT PRIMARY KEY,
                tool TEXT NOT NULL,
                arguments_json TEXT NOT NULL,
                status TEXT NOT NULL CHECK(status IN ('prepared','in_flight','unknown','succeeded')),
                result_json TEXT,
                error TEXT,
                owner_token TEXT,
                owner_pid INTEGER,
                updated_at REAL NOT NULL,
                dispatch_count INTEGER NOT NULL DEFAULT 0
            )"""
        )

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        with self._mutex:
            if self._closed:
                raise RuntimeError("ActionJournal is closed")
            self._db.execute("BEGIN IMMEDIATE")
            try:
                yield self._db
                self._db.commit()
            except BaseException:
                self._db.rollback()
                raise

    @staticmethod
    def _receipt(row: sqlite3.Row) -> dict[str, Any]:
        return {
            "action_id": row["action_id"],
            "tool": row["tool"],
            "arguments": json.loads(row["arguments_json"]),
            "status": row["status"],
            "result": json.loads(row["result_json"]) if row["result_json"] is not None else None,
            "error": row["error"],
        }

    def pending(self, prefix: str | None = None, limit: int = 8) -> list[dict[str, Any]]:
        """Unresolved actions matching a literal, case-sensitive prefix, including custom IDs."""
        return self._pending(prefix or "", limit, exact_run=False)

    def pending_for_run(self, run_id: str, limit: int = 8) -> list[dict[str, Any]]:
        """Unconfirmed runtime actions for exactly this run, excluding nested runs."""
        return self._pending(run_id, limit, exact_run=True)

    def _pending(self, key: str, limit: int, *, exact_run: bool) -> list[dict[str, Any]]:
        # Scope before LIMIT so newer actions in another run cannot hide a pending receipt.
        match = "runtime_owner(action_id) = ?" if exact_run else "instr(action_id, ?) = 1"
        query = ("SELECT * FROM action_receipts WHERE status != 'succeeded' AND "
                 + match + " ORDER BY updated_at DESC, rowid DESC LIMIT ?")
        with self._mutex:
            if self._closed:
                raise RuntimeError("ActionJournal is closed")
            rows = self._db.execute(query, (key, limit)).fetchall()
        return [self._receipt(row) for row in rows]

    def close(self) -> None:
        with self._mutex:
            if self._closed:
                return
            if self._active:
                raise RuntimeError("Cannot close ActionJournal during execution")
            self._db.close()
            self._closed = True
            if self._temporary is not None:
                self._temporary.cleanup()

    def prepare(self, action_id: str, tool: str, arguments: Any) -> dict[str, Any]:
        if not isinstance(action_id, str) or not action_id:
            raise ValueError("action_id must be a nonempty string")
        if not isinstance(tool, str) or not tool:
            raise ValueError("tool must be a nonempty string")
        encoded = _json(arguments)
        with self._transaction() as db:
            row = db.execute("SELECT * FROM action_receipts WHERE action_id=?", (action_id,)).fetchone()
            if row is not None:
                if row["tool"] != tool or row["arguments_json"] != encoded:
                    raise ValueError("Action ID already belongs to different immutable input")
                return self._receipt(row)
            db.execute(
                "INSERT INTO action_receipts(action_id,tool,arguments_json,status,updated_at) VALUES(?,?,?,'prepared',?)",
                (action_id, tool, encoded, time.time()),
            )
            row = db.execute("SELECT * FROM action_receipts WHERE action_id=?", (action_id,)).fetchone()
            return self._receipt(row)

    def get(self, action_id: str) -> dict[str, Any] | None:
        with self._mutex:
            if self._closed:
                raise RuntimeError("ActionJournal is closed")
            row = self._db.execute("SELECT * FROM action_receipts WHERE action_id=?", (action_id,)).fetchone()
            return self._receipt(row) if row is not None else None

    def _update(self, action_id: str, token: str, status: str, *, result: Any = None, error: str | None = None) -> dict[str, Any]:
        encoded = _json(result) if status == "succeeded" else None
        with self._transaction() as db:
            changed = db.execute(
                """UPDATE action_receipts SET status=?,result_json=?,error=?,updated_at=?,
                   dispatch_count=dispatch_count+? WHERE action_id=? AND owner_token=?""",
                (status, encoded, error, time.time(), int(status == "in_flight"), action_id, token),
            ).rowcount
            if changed != 1:
                raise RuntimeError("Lost action ownership; refusing to overwrite its receipt")
            row = db.execute("SELECT * FROM action_receipts WHERE action_id=?", (action_id,)).fetchone()
            return self._receipt(row)

    def execute(
        self,
        action_id: str,
        executor: Callable[[Any, str], Any],
        reconcile: Callable[[Any, str], dict[str, Any]] | None = None,
        idempotent: bool = False,
        precondition: Callable[[], bool] | None = None,
    ) -> dict[str, Any]:
        """Execute once locally, or reconcile an earlier ambiguous attempt.

        Lock contention returns the current receipt immediately. A live worker
        is never evicted just because it is slow. After a dead worker's OS lock
        is released, its stale owner token cannot prevent recovery.
        """
        if not isinstance(action_id, str) or not action_id:
            raise ValueError("action_id must be a nonempty string")
        with self._mutex:
            if self._closed:
                raise RuntimeError("ActionJournal is closed")
            self._active += 1
        lock = _ActionLock(self._lock_dir / (hashlib.sha256(action_id.encode()).hexdigest() + ".lock"))
        token: str | None = None
        try:
            receipt = self.get(action_id)
            if receipt is None:
                raise KeyError(action_id)
            if receipt["status"] == "succeeded":
                return receipt
            if not lock.acquire():
                # Owner liveness comes from the held OS lock, not the row's PID.
                receipt = self.get(action_id)
                assert receipt is not None
                return receipt
            token = uuid.uuid4().hex
            with self._transaction() as db:
                row = db.execute("SELECT * FROM action_receipts WHERE action_id=?", (action_id,)).fetchone()
                assert row is not None
                receipt = self._receipt(row)
                if receipt["status"] == "succeeded":
                    return receipt
                db.execute(
                    "UPDATE action_receipts SET owner_token=?,owner_pid=?,updated_at=? WHERE action_id=?",
                    (token, os.getpid(), time.time(), action_id),
                )
            known_unexecuted = receipt["status"] == "prepared"
            if receipt["status"] in ("in_flight", "unknown"):
                receipt = self._update(
                    action_id, token, "unknown", error=receipt["error"] or "Prior dispatch has no conclusive receipt"
                )
                can_replay = False
                if reconcile is not None:
                    try:
                        outcome = reconcile(receipt["arguments"], action_id)
                        if not isinstance(outcome, dict) or outcome.get("status") not in {"succeeded", "not_found", "unknown"}:
                            raise ValueError("Invalid reconciliation outcome")
                        if outcome["status"] == "succeeded":
                            return self._update(action_id, token, "succeeded", result=outcome.get("result"))
                        can_replay = outcome["status"] == "not_found"
                        known_unexecuted = can_replay
                    except BaseException as exc:
                        receipt = self._update(action_id, token, "unknown", error=f"Reconciliation failed: {type(exc).__name__}: {exc}")
                        if not isinstance(exc, Exception):
                            raise
                if not can_replay and not idempotent:
                    return receipt
            # Reconciliation may take time. Recheck the current policy immediately
            # before *every* dispatch, including replay of an earlier proposal.
            if precondition is not None and not precondition():
                return self._update(
                    action_id, token, "prepared" if known_unexecuted else "unknown",
                    error="Dispatch precondition failed; no new execution was started",
                )
            # Reload immutable arguments: a reconciliation callback may mutate
            # its own decoded copy, which must not change a later dispatch.
            receipt = self._update(action_id, token, "in_flight")
            try:
                result = executor(receipt["arguments"], action_id)
                _json(result)  # Invalid results also leave the side effect ambiguous.
            except BaseException as exc:
                receipt = self._update(action_id, token, "unknown", error=f"Dispatch outcome unknown: {type(exc).__name__}: {exc}")
                if not isinstance(exc, Exception):
                    raise
                return receipt
            return self._update(action_id, token, "succeeded", result=result)
        finally:
            try:
                if token is not None:
                    with self._transaction() as db:
                        db.execute(
                            "UPDATE action_receipts SET owner_token=NULL,owner_pid=NULL WHERE action_id=? AND owner_token=?",
                            (action_id, token),
                        )
            finally:
                lock.release()
                with self._mutex:
                    self._active -= 1
