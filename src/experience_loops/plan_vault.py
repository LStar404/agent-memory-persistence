"""Encrypted, user-scoped storage for an opt-in renewable ChatGPT session."""

from __future__ import annotations

import ctypes
import json
import math
import os
import tempfile
import time
from contextlib import contextmanager
from ctypes import wintypes
from pathlib import Path
from threading import get_ident
from typing import Iterator

from .actions import _ActionLock


_MAX_BLOB_BYTES = 1_048_576
_UI_FORBIDDEN = 1


class PlanVaultError(RuntimeError):
    """A local credential storage failure with a message safe to display."""


class _DataBlob(ctypes.Structure):
    _fields_ = [("size", wintypes.DWORD), ("data", ctypes.c_void_p)]


def _dpapi(data: bytes, *, decrypt: bool) -> bytes:
    if os.name != "nt":
        raise PlanVaultError("Saved ChatGPT authorization requires Windows user encryption")
    crypt = ctypes.WinDLL("crypt32", use_last_error=True)
    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    operation = crypt.CryptUnprotectData if decrypt else crypt.CryptProtectData
    # The optional description is always NULL for both operations.
    operation.argtypes = [
        ctypes.POINTER(_DataBlob), ctypes.c_void_p, ctypes.POINTER(_DataBlob),
        ctypes.c_void_p, ctypes.c_void_p, wintypes.DWORD, ctypes.POINTER(_DataBlob),
    ]
    operation.restype = wintypes.BOOL
    kernel.LocalFree.argtypes = [ctypes.c_void_p]
    kernel.LocalFree.restype = ctypes.c_void_p

    buffer = ctypes.create_string_buffer(data)
    source = _DataBlob(len(data), ctypes.addressof(buffer))
    output = _DataBlob()
    try:
        if not operation(ctypes.byref(source), None, None, None, None, _UI_FORBIDDEN, ctypes.byref(output)):
            raise PlanVaultError("Windows could not decrypt the saved ChatGPT authorization" if decrypt else
                                 "Windows could not encrypt the ChatGPT authorization")
        return ctypes.string_at(output.data, output.size)
    finally:
        ctypes.memset(ctypes.addressof(buffer), 0, len(buffer))
        if output.data:
            if decrypt:
                ctypes.memset(output.data, 0, output.size)
            kernel.LocalFree(output.data)


class PlanVault:
    """Store one account grant and serialize its rotation between processes."""

    def __init__(self, path: Path | None = None):
        if path is None:
            directory = Path(os.environ.get("LOCALAPPDATA", ""))
            if not directory.is_absolute():
                raise PlanVaultError("Windows local app data is unavailable for saved ChatGPT authorization")
            path = directory / "Experience Loops" / "chatgpt-plan.dpapi"
        try:
            self.path = Path(path).resolve()
        except (OSError, RuntimeError, ValueError):
            raise PlanVaultError("Could not locate the saved ChatGPT authorization") from None
        self._owner: int | None = None

    @contextmanager
    def locked(self, *, timeout: float = 30.0) -> Iterator[None]:
        """Hold the same local lock across reading, network refresh, and writing."""
        if not math.isfinite(timeout) or timeout < 0:
            raise ValueError("Lock timeout must be finite and nonnegative")
        if self._owner == get_ident():
            raise PlanVaultError("The saved ChatGPT authorization is already locked")
        deadline = time.monotonic() + timeout
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            lock = _ActionLock(self.path.with_name(self.path.name + ".lock"))
            while not lock.acquire():
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise PlanVaultError("The saved ChatGPT authorization is in use by another operation")
                time.sleep(min(0.05, remaining))
        except OSError:
            raise PlanVaultError("Could not lock the saved ChatGPT authorization") from None
        self._owner = get_ident()
        try:
            yield
        finally:
            self._owner = None
            try:
                lock.release()
            except OSError:
                raise PlanVaultError("Could not release the saved ChatGPT authorization lock") from None

    def _require_lock(self) -> None:
        if self._owner != get_ident():
            raise PlanVaultError("Saved ChatGPT authorization must be accessed under its local lock")

    def load(self) -> dict | None:
        self._require_lock()
        try:
            with self.path.open("rb") as stream:
                encrypted = stream.read(_MAX_BLOB_BYTES + 1)
        except FileNotFoundError:
            return None
        except OSError:
            raise PlanVaultError("Could not read the saved ChatGPT authorization") from None
        if not 0 < len(encrypted) <= _MAX_BLOB_BYTES:
            raise PlanVaultError("The saved ChatGPT authorization has an invalid format")
        try:
            record = json.loads(_dpapi(encrypted, decrypt=True))
        except (OSError, ValueError, RecursionError):
            raise PlanVaultError("The saved ChatGPT authorization has an invalid format") from None
        if not isinstance(record, dict):
            raise PlanVaultError("The saved ChatGPT authorization has an invalid format")
        return record

    def save(self, record: dict) -> None:
        self._require_lock()
        temporary = None
        try:
            if not isinstance(record, dict):
                raise ValueError
            encoded = json.dumps(record, separators=(",", ":"), allow_nan=False).encode("utf-8")
            if len(encoded) > _MAX_BLOB_BYTES:
                raise ValueError
            encrypted = _dpapi(encoded, decrypt=False)
            if not 0 < len(encrypted) <= _MAX_BLOB_BYTES:
                raise ValueError
            with tempfile.NamedTemporaryFile(mode="wb", dir=self.path.parent, prefix=".chatgpt-plan-",
                                             delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(encrypted)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        except (OSError, ValueError, TypeError, RecursionError):
            raise PlanVaultError("Could not save the encrypted ChatGPT authorization") from None
        finally:
            if temporary is not None:
                try:
                    temporary.unlink(missing_ok=True)
                except OSError:
                    # The temporary file contains only ciphertext.
                    pass

    def clear(self) -> None:
        self._require_lock()
        try:
            self.path.unlink(missing_ok=True)
        except OSError:
            raise PlanVaultError("Could not remove the saved ChatGPT authorization") from None
