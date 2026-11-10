"""Actual-chain source validation with scripted, never live, model outputs."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sqlite3

import pytest

from experience_loops.companion_consolidation import evaluate_consolidation
from experience_loops.companion_initiative import evaluate_initiative
from experience_loops.companion_reopening_source import load_reopening_source
from experience_loops.companion_stance import evaluate_stance
from test_companion_consolidation import ConsolidationScript
from test_companion_initiative import InitiativeScript
from test_companion_stance import ReadingScript


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def hashes(root):
    return {path.relative_to(root).as_posix(): digest(path) for path in root.rglob("*") if path.is_file()}


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("reopening-source")
    evaluate_stance(ReadingScript, root / "stance", mechanism_only=True)
    evaluate_consolidation(ConsolidationScript, root / "consolidation", source_dir=root / "stance",
                           legacy_factory=lambda: ConsolidationScript("legacy"), mechanism_only=True)
    evaluate_initiative(InitiativeScript, root / "initiative", source_dir=root / "consolidation", mechanism_only=True)
    return root


def copied(bundle, tmp_path):
    for name in ("stance", "consolidation", "initiative"):
        shutil.copytree(bundle / name, tmp_path / name)
    return tmp_path / "initiative"


def sync_call(folder, call):
    """Change all projections too, so a context test is not just a copy mismatch."""
    row, attempt = read(folder / "result.json"), read(folder / "attempt-000/result.json")
    attempt["calls"] = [deepcopy(call)]
    row["calls"], row["attempts"] = [deepcopy(call)], [attempt]
    write(folder / "attempt-000/calls/call-0001.json", call)
    write(folder / "attempt-000/result.json", attempt)
    write(folder / "result.json", row)


def rehash_manifest(root, filename, field):
    manifest = read(root / "manifest.json")
    manifest[field] = digest(root / filename)
    write(root / "manifest.json", manifest)


def test_imports_all_four_archive_histories_with_exact_truthful_note_lag_without_mutation(bundle):
    before = hashes(bundle)
    root = bundle / "initiative"
    loaded = load_reopening_source(root, mechanism_only=True)
    source = read(root / "source-data.json")
    assert loaded["source_run"] == "initiative"
    assert len(loaded["cases"]) == 4
    assert any(name.startswith("../consolidation/") for name in loaded["source_files"])
    assert any(name.startswith("../stance/") for name in loaded["source_files"])
    assert len([p for p in loaded["source_files"] if p.endswith("attempt-000/calls/call-0001.json")]) == 96
    for name, sha in loaded["source_files"].items():
        actual = (root / name).resolve()
        assert actual.is_relative_to(bundle)
        assert digest(actual) == sha
    for case in loaded["cases"]:
        origin = next(item for item in source["cases"] if item["case"] == case["case"])
        actual = [read(root / case["case"] / "archive" / f"step-{step:03d}" / "result.json")["event"] for step in range(8)]
        assert case["source_arm"] == "archive"
        assert len(case["history"]) == 12
        assert case["history"] == origin["history"] + actual
        assert all(event["assistant"] is not None for event in case["history"])
        assert case["state"] == origin["state"]
        assert case["archive_through_event_id"] == actual[-1]["id"]
        assert case["note_state_through_event_id"] == origin["state_through_event_id"] == case["history"][2]["id"]
        assert case["state_lag_events"] == [event["id"] for event in case["history"][3:]]
        assert len(case["state_lag_events"]) == 9
    assert hashes(bundle) == before
    loaded["cases"][0]["state"]["notes"].clear()
    loaded["cases"][0]["history"][0]["assistant"] = "caller mutation"
    restored = load_reopening_source(root, mechanism_only=True)
    assert restored["cases"][0]["state"]["notes"]
    assert restored["cases"][0]["history"][0]["assistant"] != "caller mutation"


def test_scripted_source_cannot_be_reported_as_provider_authenticated(bundle):
    with pytest.raises(ValueError, match="matching complete initiative"):
        load_reopening_source(bundle / "initiative")


def test_inherited_failed_review_keeps_its_true_older_coverage_instead_of_forcing_nine_lag_events(bundle, tmp_path):
    shutil.copytree(bundle / "stance", tmp_path / "stance")
    evaluate_consolidation(lambda: ConsolidationScript(fault="invalid_update"), tmp_path / "consolidation",
                           source_dir=tmp_path / "stance", legacy_factory=lambda: ConsolidationScript("legacy"),
                           mechanism_only=True)
    evaluate_initiative(InitiativeScript, tmp_path / "initiative", source_dir=tmp_path / "consolidation", mechanism_only=True)
    loaded = load_reopening_source(tmp_path / "initiative", mechanism_only=True)
    for case in loaded["cases"]:
        assert case["state"]["revision"] == 1
        assert case["note_state_through_event_id"] == case["history"][1]["id"]
        assert case["state_lag_events"] == [event["id"] for event in case["history"][2:]]
        assert len(case["state_lag_events"]) == 10


@pytest.mark.parametrize("fault", [
    "hidden_hint", "future_context", "database_event", "pending_unfinished", "import_provenance",
    "state_modified", "extra_note_action", "extra_call", "commentary_only", "wrong_model",
    "tool_proposal", "source_escape", "transitive_escape", "imported_reply", "frozen_material", "source_code",
])
def test_rejects_changed_sources_contexts_states_and_transactions(bundle, tmp_path, fault):
    root = copied(bundle, tmp_path)
    folder = root / "folded_sentence" / "archive" / "step-000"
    if fault in ("hidden_hint", "future_context", "commentary_only", "wrong_model", "tool_proposal"):
        call = read(folder / "attempt-000/calls/call-0001.json")
        if fault == "hidden_hint":
            call["context"]["instructions"] += " Hidden evaluator advice."
        elif fault == "future_context":
            future = read(root / "folded_sentence/archive/step-007/result.json")["event"]
            call["context"]["history"].append(future)
        elif fault == "commentary_only":
            decision = deepcopy(call["response"]["decision"])
            decision["arguments_json"] = json.dumps(decision.pop("arguments"))
            call["response"]["metadata"]["visible_messages"] = [{"phase": "commentary", "text": json.dumps(decision)}]
        elif fault == "wrong_model":
            call["response"]["model"] = "unverified-other-model"
        else:
            call["response"]["decision"] = {"kind": "tool", "tool": "recall_events", "arguments": {"query": "old", "limit": 1},
                                             "answer": "", "evidence_ids": []}
        sync_call(folder, call)
    elif fault == "database_event":
        # Even an unselected window branch is checked: the declared source must
        # actually be the complete no-action study, not a cherry-picked subset.
        with sqlite3.connect(root / "conversations.sqlite") as db:
            action, raw = db.execute("SELECT action_id,payload FROM conversation_events WHERE scope='folded_sentence/window' AND sequence=0").fetchone()
            event = json.loads(raw)
            event["assistant"] = "invented actual reply"
            db.execute("UPDATE conversation_events SET payload=? WHERE action_id=?", (json.dumps(event), action))
    elif fault == "pending_unfinished":
        with sqlite3.connect(root / "pending.sqlite") as db:
            db.execute("UPDATE initiative_pending_turns SET finished=0 WHERE scope='folded_sentence/archive' AND sequence=7")
    elif fault in ("import_provenance", "state_modified", "extra_note_action"):
        with sqlite3.connect(root / "notes.sqlite") as db:
            scope = "folded_sentence/archive"
            if fault == "import_provenance":
                saved = json.loads(db.execute("SELECT source FROM initiative_imports WHERE scope=?", (scope,)).fetchone()[0])
                saved["state_through_event_id"] = "a-newer-event-that-was-never-reviewed"
                db.execute("UPDATE initiative_imports SET source=? WHERE scope=?", (json.dumps(saved), scope))
            elif fault == "state_modified":
                state = json.loads(db.execute("SELECT state FROM attribution_states WHERE scope=?", (scope,)).fetchone()[0])
                state["revision"] += 1
                db.execute("UPDATE attribution_states SET state=? WHERE scope=?", (json.dumps(state), scope))
            else:
                db.execute("INSERT INTO attribution_actions VALUES(?,?,?,?)", ("unrecorded-write", scope, "{}", "{}"))
    elif fault == "extra_call":
        shutil.copyfile(folder / "attempt-000/calls/call-0001.json", folder / "attempt-000/calls/call-0002.json")
    elif fault in ("source_escape", "transitive_escape", "imported_reply"):
        data = read(root / "source-data.json")
        if fault == "source_escape":
            data["source_run"] = ".."
        elif fault == "transitive_escape":
            data["source_files"]["../../outside-dependency.json"] = "0" * 64
        else:
            data["cases"][0]["history"][0]["assistant"] = "invented source appraisal"
        write(root / "source-data.json", data)
        rehash_manifest(root, "source-data.json", "source_data_sha256")
    elif fault == "frozen_material":
        data = read(root / "cases.json")
        data["cases"][0]["turns"][0]["text"] = "changed supposedly frozen message"
        write(root / "cases.json", data)
        rehash_manifest(root, "cases.json", "cases_sha256")
    else:
        path = root / "source_snapshot/src/experience_loops/companion_initiative.py"
        path.write_text(path.read_text(encoding="utf-8") + "\n# changed snapshot\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_reopening_source(root, mechanism_only=True)


def test_refuses_uncheckpointed_source_database(bundle, tmp_path):
    root = copied(bundle, tmp_path)
    # A nonempty sidecar is not read as authoritative immutable SQLite state.
    (root / "pending.sqlite-wal").write_bytes(b"uncheckpointed data")
    with pytest.raises(ValueError, match="checkpointed"):
        load_reopening_source(root, mechanism_only=True)
