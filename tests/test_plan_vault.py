import os
import subprocess
import sys
from pathlib import Path

import pytest

from experience_loops import plan_vault
from experience_loops.plan_vault import PlanVault, PlanVaultError


@pytest.mark.skipif(os.name != "nt", reason="Windows DPAPI")
def test_default_vault_round_trip_is_encrypted_and_user_local(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    vault = PlanVault()
    assert vault.path == tmp_path / "Experience Loops" / "chatgpt-plan.dpapi"
    with vault.locked():
        assert vault.load() is None
        vault.save({"refresh_token": "synthetic-refresh-value", "client_id": "test-registration"})
        assert b"synthetic-refresh-value" not in vault.path.read_bytes()
        assert b"test-registration" not in vault.path.read_bytes()

    reopened = PlanVault()
    with reopened.locked():
        assert reopened.load() == {"refresh_token": "synthetic-refresh-value", "client_id": "test-registration"}
        reopened.save({"refresh_token": "synthetic-replacement"})
        assert reopened.load() == {"refresh_token": "synthetic-replacement"}
        reopened.clear()
        assert reopened.load() is None


def test_failed_replacement_preserves_old_record_and_removes_temporary(tmp_path, monkeypatch):
    monkeypatch.setattr(plan_vault, "_dpapi", lambda data, *, decrypt: data[::-1])
    vault = PlanVault(tmp_path / "vault.dpapi")
    with vault.locked():
        vault.save({"refresh_token": "old"})

        def deny_replace(*args):
            raise PermissionError("synthetic-sensitive-error")

        monkeypatch.setattr(plan_vault.os, "replace", deny_replace)
        with pytest.raises(PlanVaultError, match="Could not save the encrypted") as caught:
            vault.save({"refresh_token": "new"})
        assert "synthetic-sensitive-error" not in str(caught.value)
        assert vault.load() == {"refresh_token": "old"}
        assert not list(tmp_path.glob(".chatgpt-plan-*"))


def test_lock_serializes_independent_processes(tmp_path):
    vault = PlanVault(tmp_path / "vault.dpapi")
    code = """
import sys
from pathlib import Path

sys.path.insert(0, sys.argv[2])
from experience_loops.plan_vault import PlanVault, PlanVaultError

try:
    with PlanVault(Path(sys.argv[1])).locked(timeout=0):
        pass
except PlanVaultError as exc:
    raise SystemExit(7 if "in use by another" in str(exc) else 8)
"""
    package_root = Path(plan_vault.__file__).resolve().parents[1]
    command = [sys.executable, "-c", code, str(vault.path), str(package_root)]
    with vault.locked():
        assert subprocess.run(command, timeout=10, check=False).returncode == 7
    assert subprocess.run(command, timeout=10, check=False).returncode == 0


def test_access_without_lock_and_corrupt_record_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setattr(plan_vault, "_dpapi", lambda data, *, decrypt: data)
    vault = PlanVault(tmp_path / "vault.dpapi")
    with pytest.raises(PlanVaultError, match="local lock"):
        vault.load()
    with vault.locked():
        vault.path.write_bytes(b"synthetic-corrupt-text")
        with pytest.raises(PlanVaultError, match="invalid format") as caught:
            vault.load()
        assert "synthetic-corrupt-text" not in str(caught.value)
