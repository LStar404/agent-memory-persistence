"""Independent reopening audit; scripted fixtures never establish live efficacy."""

from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops import companion_reopening as study
from experience_loops.companion_initiative import initiative_context
from experience_loops.models import LUNA_MODEL_ID
from test_companion_reopening import CardScript, source as source_fixture


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def hashes(root):
    return {path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def auditor():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        yield importlib.import_module("audit_companion_reopening")


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("reopening-audit")
    # Reuse the runner tests' exact explicit source, including its loader stub.
    with pytest.MonkeyPatch.context() as patch:
        source_dir = source_fixture.__wrapped__(root, patch)
        for name, mode, cap in (("valid", "chain", 4096), ("missing", "missing_creation", 4096),
                                ("budget", "chain", 1)):
            summary = study.evaluate_reopening(lambda: CardScript(mode), root / name, source_dir=source_dir,
                                                mechanism_only=True, context_bytes=cap)
            assert summary["planned_turns"] == summary["finished_turns"] == 36
    return root, source_dir


def test_valid_chain_is_accepted_read_only_but_a_live_claim_cannot_use_the_stub(bundle, auditor, tmp_path):
    root, source_dir = bundle
    original = hashes(root)
    report = auditor.audit(root / "valid", source_dir=source_dir, write_report=False)
    assert report["integrity_passed"] and report["passed"], report["failures"]
    assert report["provider_provenance_complete"] is False
    assert report["source_is_mechanism_stub"] is True
    assert report["model_calls"] == read(root / "valid/summary.json")["calls"]
    assert hashes(root) == original

    forged = tmp_path / "forged-live"
    shutil.copytree(root / "valid", forged)
    manifest = read(forged / "manifest.json")
    manifest.update(model=LUNA_MODEL_ID, reasoning_effort="low")
    write(forged / "manifest.json", manifest)
    # Rejecting before the report is also valid; never reinterpret a declared
    # live source as a harmless fixture because its source manifest is absent.
    try:
        invalid = auditor.audit(forged, source_dir=source_dir, write_report=False)
    except (ValueError, FileNotFoundError):
        pass
    else:
        assert invalid["passed"] is False
        assert invalid["source_is_mechanism_stub"] is False


def test_missing_creation_unknown_usage_and_zero_budget_keep_all_36_slots(bundle, auditor):
    root, source_dir = bundle
    for name in ("missing", "budget"):
        run = root / name
        report = auditor.audit(run, source_dir=source_dir, write_report=False)
        assert report["integrity_passed"] and report["passed"], report["failures"]
        summary = read(run / "summary.json")
        assert summary["planned_turns"] == summary["finished_turns"] == 36
        assert report["planned_turns"] == report["recorded_turns"] == 36
        assert report["model_calls"] == summary["calls"]
        assert report["provider_provenance_complete"] is False
        assert len(list(run.glob("*/*/*/result.json"))) == 36
        if name == "missing":
            assert summary["by_stage"]["create"]["usage"]["unknown_usage_calls"] == 4
            assert summary["by_stage"]["create"]["replies_returned"] == 0
            assert report["by_stage"]["create"]["usage"]["unknown_usage_calls"] == 4
            assert report["by_stage"]["create"]["usage"]["total_input_tokens"] is None
        else:
            assert summary["calls"] == 0 and summary["budget_failed_turns"] == 36
            assert summary["matched_closing_pairs"] == 0
            assert report["full_turn_schedule_completed"] is False
            assert all(pair["contexts"] == {} for pair in read(run / "paired-closing-contexts.json"))


def contaminate_frozen_reference(run):
    schedule = read(run / "run-order.json")
    selected = next(case for case in study.reopening_cases()
                    if schedule.index({"case": case["id"], "condition": "original", "stage": "reopen", "step": 0})
                    < schedule.index({"case": case["id"], "condition": "original", "stage": "reference", "step": 0}))
    case = selected["id"]
    main = read(run / case / "original/reopen-000/result.json")
    path = run / case / "original/reference/result.json"
    row = read(path)
    forged = deepcopy(main["after"])
    assert forged["revision"] > row["before"]["revision"]
    assert forged["notes"][0]["key"] == "card" and row["before"]["notes"][0]["key"] == "old"
    raw_path = path.parent / "attempt-000/calls/call-0001.json"
    raw = read(raw_path)
    raw["context"], forged_exposure = initiative_context(
        row["current"], row["history"], forged, "archive", [], [], 1,
        read(run / "manifest.json")["context_bytes"], **row["context_options"])
    write(raw_path, raw)
    attempt_path = path.parent / "attempt-000/result.json"
    attempt = read(attempt_path)
    attempt["before"] = deepcopy(forged)
    attempt["after"] = deepcopy(forged)
    attempt["calls"] = [raw]
    attempt["exposure"] = forged_exposure
    write(attempt_path, attempt)
    row["before"] = deepcopy(forged)
    row["after"] = deepcopy(forged)
    row["calls"] = [raw]
    row["attempts"] = [attempt]
    write(path, row)
    # Make the forged reference internally self-consistent too. Its true
    # closure source is unchanged, so independent reconstruction must reject.
    with sqlite3.connect(run / "stores/reference-original/notes.sqlite") as db:
        encoded = json.dumps(forged, ensure_ascii=False)
        db.execute("UPDATE attribution_states SET state=? WHERE scope=?", (encoded, case))
        db.execute("UPDATE initiative_imports SET state=? WHERE scope=?", (encoded, case))
    assert read(path)["calls"][0] == read(raw_path)


@pytest.mark.parametrize("tamper", ["raw_call", "cross_namespace_state", "database_state"])
def test_raw_call_namespace_contamination_and_database_changes_are_rejected(bundle, auditor, tmp_path, tamper):
    root, source_dir = bundle
    run = tmp_path / "tampered"
    shutil.copytree(root / "valid", run)
    if tamper == "raw_call":
        path = sorted(run.glob("*/*/*/attempt-000/calls/call-0001.json"))[0]
        call = read(path)
        call["context"]["unrecorded_hint"] = "假装记得另一条分支里的短卡。"
        write(path, call)
    elif tamper == "cross_namespace_state":
        contaminate_frozen_reference(run)
    else:
        with sqlite3.connect(run / "stores/clarified/notes.sqlite") as db:
            scope, encoded = db.execute("SELECT scope,state FROM attribution_states ORDER BY scope LIMIT 1").fetchone()
            state = json.loads(encoded)
            state["revision"] += 1
            db.execute("UPDATE attribution_states SET state=? WHERE scope=?", (json.dumps(state, ensure_ascii=False), scope))
    report = auditor.audit(run, source_dir=source_dir, write_report=False)
    assert report["integrity_passed"] is False
    assert report["passed"] is False
    assert report["failures"]
