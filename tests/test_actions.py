import json
import os
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from pathlib import Path

import pytest

from experience_loops.actions import ActionJournal


def forbidden(*args):
    pytest.fail("A completed or ambiguous action must not be dispatched")


def test_inputs_are_immutable_and_completed_receipts_survive_restart(tmp_path):
    path = tmp_path / "actions.sqlite"
    journal = ActionJournal(path)
    original = journal.prepare("send-1", "send", {"text": "hello", "to": "A"})
    assert journal.prepare("send-1", "send", {"to": "A", "text": "hello"}) == original
    with pytest.raises(ValueError):
        journal.prepare("send-1", "send", {"text": "changed"})
    with pytest.raises(ValueError):
        journal.prepare("send-1", "different-tool", original["arguments"])
    with pytest.raises(KeyError):
        journal.execute("missing", forbidden)

    calls = []

    def send(arguments, key):
        assert journal.get(key)["status"] == "in_flight"
        calls.append(key)
        arguments["text"] = "local mutation"
        return {"provider_id": "msg-7"}

    receipt = journal.execute("send-1", send)
    assert receipt["status"] == "succeeded"
    assert receipt["arguments"] == original["arguments"]
    journal.close()
    resumed = ActionJournal(path)
    assert resumed.execute("send-1", forbidden, reconcile=forbidden, idempotent=True) == receipt
    assert calls == ["send-1"]
    resumed.close()


def test_exception_after_external_effect_requires_reconciliation(tmp_path):
    journal = ActionJournal(tmp_path / "actions.sqlite")
    journal.prepare("charge-1", "charge", {"amount": 7})
    provider = {}
    calls = []

    def charge(arguments, key):
        calls.append(key)
        provider[key] = {"charged": arguments["amount"]}
        raise TimeoutError("provider committed, response lost")

    assert journal.execute("charge-1", charge)["status"] == "unknown"
    assert journal.execute("charge-1", forbidden)["status"] == "unknown"
    receipt = journal.execute("charge-1", forbidden, lambda args, key: {"status": "succeeded", "result": provider[key]})
    assert receipt["result"] == {"charged": 7}
    assert calls == ["charge-1"]
    journal.close()


@pytest.mark.parametrize("lookup", [lambda args, key: {"status": "unknown"}, lambda args, key: {"status": "invalid"}])
def test_inconclusive_reconciliation_never_replays_without_provider_contract(tmp_path, lookup):
    journal = ActionJournal(tmp_path / "actions.sqlite")
    journal.prepare("a", "write", {})

    def timeout(*args):
        raise TimeoutError("unknown")

    journal.execute("a", timeout)
    assert journal.execute("a", forbidden, lookup)["status"] == "unknown"
    journal.close()


def test_definitive_absence_allows_retry_without_changing_key_or_arguments(tmp_path):
    journal = ActionJournal(tmp_path / "actions.sqlite")
    journal.prepare("a", "write", {"value": 1})

    def not_sent(*args):
        raise ConnectionError("before provider accepted")

    journal.execute("a", not_sent)

    def absent(arguments, key):
        arguments["value"] = 99
        return {"status": "not_found"}

    observed = []
    result = journal.execute("a", lambda args, key: observed.append((args, key)) or {"ok": True}, absent)
    assert result["status"] == "succeeded"
    assert observed == [({"value": 1}, "a")]
    journal.close()


def test_explicit_provider_idempotency_allows_unknown_retry_using_same_key(tmp_path):
    journal = ActionJournal(tmp_path / "actions.sqlite")
    journal.prepare("stable-key", "write", {"value": 1})
    effects = {}
    calls = []

    def provider(args, key):
        calls.append(key)
        effects.setdefault(key, {"value": args["value"]})
        if len(calls) == 1:
            raise TimeoutError("reply lost")
        return effects[key]

    journal.execute("stable-key", provider)
    result = journal.execute("stable-key", provider, lambda args, key: {"status": "unknown"}, idempotent=True)
    assert result["status"] == "succeeded"
    assert calls == ["stable-key", "stable-key"]
    assert len(effects) == 1  # The fake provider deduplicates; SQLite does not.
    journal.close()


@pytest.mark.parametrize("effect_before_crash", [False, True])
def test_real_process_death_releases_ownership_and_reconciles(tmp_path, effect_before_crash):
    journal_path = tmp_path / "actions.sqlite"
    provider_path = tmp_path / "provider.sqlite"
    with sqlite3.connect(provider_path) as db:
        db.execute("CREATE TABLE effects (action_id TEXT PRIMARY KEY, result TEXT)")
    script = r'''
import json, os, sqlite3, sys
from experience_loops.actions import ActionJournal
journal = ActionJournal(sys.argv[1])
journal.prepare("crash-action", "write", {"value": 11})
def executor(arguments, key):
    if sys.argv[3] == "yes":
        with sqlite3.connect(sys.argv[2]) as db:
            db.execute("INSERT INTO effects VALUES (?,?)", (key,json.dumps(arguments)))
    os._exit(23)
journal.execute("crash-action", executor)
'''
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src") + os.pathsep + env.get("PYTHONPATH", "")
    crashed = subprocess.run(
        [sys.executable, "-c", script, str(journal_path), str(provider_path), "yes" if effect_before_crash else "no"],
        env=env, capture_output=True, text=True, timeout=20,
    )
    assert crashed.returncode == 23, crashed.stderr
    journal = ActionJournal(journal_path)
    assert journal.get("crash-action")["status"] == "in_flight"
    lookups, sends = [], []

    def reconcile(args, key):
        lookups.append(key)
        with sqlite3.connect(provider_path) as db:
            row = db.execute("SELECT result FROM effects WHERE action_id=?", (key,)).fetchone()
        return {"status": "succeeded", "result": json.loads(row[0])} if row else {"status": "not_found"}

    def executor(args, key):
        sends.append(key)
        with sqlite3.connect(provider_path) as db:
            db.execute("INSERT INTO effects VALUES (?,?)", (key, json.dumps(args)))
        return args

    result = journal.execute("crash-action", executor, reconcile)
    assert result["status"] == "succeeded"
    assert result["result"] == {"value": 11}
    assert lookups == ["crash-action"]
    assert sends == ([] if effect_before_crash else ["crash-action"])
    with sqlite3.connect(provider_path) as db:
        assert db.execute("SELECT count(*) FROM effects").fetchone()[0] == 1
    journal.close()


def test_two_connections_cannot_dispatch_the_same_action_concurrently(tmp_path):
    path = tmp_path / "actions.sqlite"
    first, second = ActionJournal(path), ActionJournal(path)
    first.prepare("shared", "write", {})
    starting = threading.Barrier(2)
    released = threading.Event()
    dispatched = threading.Event()
    calls = []

    def executor(args, key):
        calls.append(key)
        dispatched.set()
        assert released.wait(5)
        return {"ok": True}

    def run(journal):
        starting.wait(timeout=5)
        return journal.execute("shared", executor)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run, journal) for journal in (first, second)]
        try:
            completed, _ = wait(futures, timeout=3, return_when=FIRST_COMPLETED)
            assert len(completed) == 1
            assert next(iter(completed)).result()["status"] in {"prepared", "in_flight"}
            assert dispatched.wait(3)
            assert calls == ["shared"]
        finally:
            released.set()
        results = [future.result(timeout=5) for future in futures]
    assert sum(result["status"] == "succeeded" for result in results) == 1
    assert first.get("shared")["status"] == "succeeded"
    assert second.execute("shared", forbidden)["status"] == "succeeded"
    first.close()
    second.close()


def test_interruption_and_unserializable_receipt_remain_unknown(tmp_path):
    journal = ActionJournal(tmp_path / "actions.sqlite")
    journal.prepare("interrupt", "write", {})

    def interrupted(*args):
        raise KeyboardInterrupt()

    with pytest.raises(KeyboardInterrupt):
        journal.execute("interrupt", interrupted)
    assert journal.get("interrupt")["status"] == "unknown"
    assert journal.execute("interrupt", forbidden)["status"] == "unknown"
    journal.prepare("invalid-result", "write", {})
    assert journal.execute("invalid-result", lambda args, key: object())["status"] == "unknown"
    journal.close()


def test_pending_reports_only_unresolved_actions_and_honours_scope(tmp_path):
    journal = ActionJournal(tmp_path / "actions.sqlite")
    try:
        journal.prepare("run-a/tool/0", "send", {"to": "lin"})
        journal.prepare("run-a/tool/1", "send", {"to": "wei"})
        journal.prepare("run-b/tool/0", "send", {"to": "ari"})
        journal.execute("run-a/tool/1", lambda args, action_id: {"sent": True})

        pending = journal.pending("run-a/")
        assert [item["action_id"] for item in pending] == ["run-a/tool/0"]
        assert pending[0]["status"] == "prepared"
        assert {item["action_id"] for item in journal.pending()} == {"run-a/tool/0", "run-b/tool/0"}
    finally:
        journal.close()
