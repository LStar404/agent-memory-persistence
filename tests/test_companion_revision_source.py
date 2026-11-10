"""Authentic scripted source chains exercise a read-only transfer importer."""

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import sys
import types

import pytest

from experience_loops.companion_revision_source import load_revision_source
from experience_loops.companion_stance import evaluate_stance
from experience_loops.companion_transfer import evaluate_transfer
from experience_loops.models import InvalidModelOutput
from test_companion_stance import ReadingScript
from test_companion_transfer import TransferScript


CASES = ("folded_sentence", "station_lights", "paper_boats", "leaf_bookmarks")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def hashes(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


class UnknownFirst(TransferScript):
    def generate(self, context, max_output_tokens):
        if context["current"]["day"] == 3:
            raise InvalidModelOutput("Scripted unknown outcome; no confirmed initial reply")
        return super().generate(context, max_output_tokens)


def make_source(parent, *, missing=False):
    """Reusable genuine scripted stance→transfer source; never a loader stub."""
    parent = Path(parent)
    parent.mkdir(parents=True, exist_ok=True)
    ancestor, source = parent / "stance", parent / "transfer"
    evaluate_stance(ReadingScript, ancestor, mechanism_only=True)
    evaluate_transfer(UnknownFirst if missing else TransferScript, source, source_dir=ancestor, mechanism_only=True)
    return source


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    root = tmp_path_factory.mktemp("revision-source")
    make_source(root / "valid")
    make_source(root / "missing", missing=True)
    write(root / "valid/transfer/post-run-validation.json", {"mechanism_only": True, "note": "Part of the complete current inventory"})
    return root


def cloned_source(bundle, tmp_path):
    target = tmp_path / "chain"
    shutil.copytree(bundle / "valid", target)
    return target / "transfer"


def test_all_four_actual_branches_preserve_full_originals_without_old_prefaces_or_writes(bundle):
    source = bundle / "valid/transfer"
    before = hashes(source.parent)
    result = load_revision_source(source, mechanism_only=True)
    assert [c["id"] for c in result["cases"]] == list(CASES)
    assert result["verification"]["checked_source_slots"] == result["verification"]["checked_model_calls"] == 48
    assert result["verification"]["source_is_mechanism_stub"]
    assert not result["verification"]["provider_provenance_complete"]
    assert "post-run-validation.json" in result["source_files"]
    assert any(p.startswith("../stance/") for p in result["source_files"])
    for case in result["cases"]:
        paths = [f"{case['id']}/own/forward/step-{step:03d}/result.json" for step in range(2)]
        rows = [read(source / path) for path in paths]
        assert case["result_paths"] == paths and case["events"] == [row["event"] for row in rows]
        assert len(case["events"]) == 2 and not ({e["id"] for e in case["events"]} & {e["id"] for e in rows[0]["history"]})
        assert all(set(e) == {"id", "day", "user", "assistant"} for e in case["events"])
        assert "observed_source_focus" not in json.dumps(case, ensure_ascii=False)
        assert all(p["reply_present"] and p["raw_call_sha256"] for p in case["event_provenance"])
    result["cases"][0]["events"][0]["assistant"] = "Changed returned copy"
    assert load_revision_source(source, mechanism_only=True)["cases"][0]["events"][0]["assistant"] != "Changed returned copy"
    assert hashes(source.parent) == before


def test_real_missing_replies_are_preserved_and_all_unselected_outcomes_still_audited(bundle):
    result = load_revision_source(bundle / "missing/transfer", mechanism_only=True)
    assert result["verification"]["checked_source_slots"] == 48
    assert len(result["verification"]["unknown_or_failed_calls"]) == 24
    assert len(result["verification"]["selected_missing_event_ids"]) == 4
    for case in result["cases"]:
        assert case["events"][0]["assistant"] is None and case["events"][1]["assistant"] is not None
        assert case["event_provenance"][0]["reply_present"] is False


@pytest.mark.parametrize("damage", ["unselected_raw", "missing_position", "snapshot"])
def test_saved_pass_cannot_hide_changed_unselected_source_or_missing_denominator(bundle, tmp_path, damage):
    source = cloned_source(bundle, tmp_path)
    write(source / "independent-audit.json", {"passed": True, "integrity_passed": True})
    slot = source / "leaf_bookmarks/fresh/reversed/step-001"
    if damage == "unselected_raw":
        raw = read(slot / "calls/call-0001.json")
        raw["context"]["unseen_fact"] = "Never part of this actual input"
        write(slot / "calls/call-0001.json", raw)
    elif damage == "missing_position":
        (slot / "result.json").unlink()
    else:
        path = source / "source_snapshot/src/experience_loops/companion_transfer.py"
        path.write_bytes(path.read_bytes() + b"\n# Source tamper\n")
    with pytest.raises(ValueError, match="audit failed|verification could not complete"):
        load_revision_source(source, mechanism_only=True)


def test_cached_auditor_names_are_not_trusted_and_are_restored(bundle, monkeypatch):
    fake = types.ModuleType("audit_companion_transfer")
    fake.audit = lambda *args, **kwargs: pytest.fail("Cached verifier must not execute")
    monkeypatch.setitem(sys.modules, "audit_companion_transfer", fake)
    result = load_revision_source(bundle / "valid/transfer", mechanism_only=True)
    assert result["verification"]["integrity_passed"]
    assert sys.modules["audit_companion_transfer"] is fake
    assert set(result["verification"]["verifier_files"]) == {
        "scripts/audit_companion_stance.py", "scripts/audit_companion_transfer.py",
        "src/experience_loops/companion_grounding_source.py"}


def test_scripted_sources_cannot_be_promoted_to_live_evidence(bundle):
    with pytest.raises(ValueError, match="scripted sources are not live evidence"):
        load_revision_source(bundle / "valid/transfer")


def test_pending_database_wal_is_rejected_before_source_use(bundle, tmp_path):
    source = cloned_source(bundle, tmp_path)
    (source / "conversations.sqlite-wal").write_bytes(b"Pending uncheckpointed bytes")
    with pytest.raises(ValueError, match="WAL"):
        load_revision_source(source, mechanism_only=True)
