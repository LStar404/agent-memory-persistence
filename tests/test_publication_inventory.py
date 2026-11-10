"""Small path-safety checks; no publication, model calls or source edits."""

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def inventory_module():
    path = Path(__file__).resolve().parents[1] / "scripts/prepare_publication_inventory.py"
    spec = importlib.util.spec_from_file_location("publication_inventory_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def workspace(tmp_path, inventory_module):
    for name in inventory_module.CORE_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("{}", encoding="utf-8")
    run, ancestor = tmp_path / "runs/finished", tmp_path / "runs/ancestor"
    save(ancestor / "event.json", {"fictional": True})
    save(run / "source-data.json", {"source_run": "ancestor"})
    save(run / "summary.json", {"finished_positions": 1, "evidence_level": "incomplete_luna_pilot"})
    save(run / "manifest.json", {"planned_positions": 1})
    save(run / "independent-audit.json", {"passed": False, "integrity_passed": True,
        "planned_positions": 1, "recorded_positions": 1, "provider_provenance_complete": False,
        "audited_run_file_sha256": {"summary.json": digest(run / "summary.json")},
        "source_dependency_sha256": {"event.json": digest(ancestor / "event.json")}})
    save(tmp_path / "docs/research-evidence-index.json", {"records": [
        {"id": "finished", "status": "finished_with_missing", "limitations": ["Original caveat"], "paths": {
            role: "runs/finished/" + name for role, name in (("summary", "summary.json"), ("manifest", "manifest.json"), ("independent_audit", "independent-audit.json"))}},
        {"id": "running", "status": "running", "paths": {"summary": "runs/running/summary.json"}}]})
    save(tmp_path / "runs/running/progress.json", {"finished_positions": 1, "planned_positions": 80})
    return tmp_path


def test_finished_closure_keeps_incomplete_provenance_and_does_not_claim_running_complete(workspace, inventory_module):
    save(workspace / "tests/__pycache__/private.py", {"not_source": True})
    report = inventory_module.build_inventory(workspace)
    assert report["completed_study_count"] == 1 and report["latest_completed_run"]["id"] == "finished"
    assert report["latest_completed_run"]["audit_passed_as_recorded"] is False
    assert report["latest_completed_run"]["provider_provenance_complete_as_recorded"] is False
    assert report["candidate_paths_complete"] and not report["privacy_content_review_completed"]
    assert not report["license_files_present"]
    assert "runs/ancestor/event.json" in {item["path"] for item in report["files"]}
    assert not any(item["path"].startswith("runs/running") for item in report["files"])
    assert len(report["excluded_core_directories"]) == 1 and not report["rejected_paths"]
    selected = inventory_module.build_inventory(workspace, latest_run="running")
    assert selected["latest_completed_run"] is None and not selected["candidate_paths_complete"]
    assert not (workspace / "docs/publication-readiness.json").exists()


def test_indexed_post_audit_support_is_included_without_sweeping_runs_and_checks_hashes(workspace, inventory_module):
    index_path = workspace / "docs/research-evidence-index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    record = index["records"][0]
    support = {
        "interaction_diagnostics": "runs/finished/interaction-diagnostics.json",
        "realized_treatment_check": "runs/finished/realized-treatment-check.json",
        "reference_notes": "docs/attention-reference-notes.json",
        "source_diagnostic": "runs/preflight/source-diagnostic.json",
        "preparation_validation": "runs/preflight/preparation-validation.json",
        "auditor_validation": "runs/finished/auditor-validation.json",
        "early_observation": "runs/finished/early-observation.json",
        "interface_diagnostics": "runs/finished/interface-diagnostics.json",
        "post_run_diagnostics": "runs/finished/post-run-diagnostics.json",
        "paired_probe_analysis": "runs/finished/paired-probe-analysis.json",
        "sources": "runs/finished/sources.json",
        "bindings": "runs/finished/bindings.json",
        "protocol": "docs/lifespan-protocol.md",
    }
    for role, relative in support.items():
        save(workspace / relative, {"role": role, "generated_after_audit": True})
    record["paths"].update(support)
    record["hashes"] = {role + "_sha256": digest(workspace / relative) for role, relative in support.items()}
    # Neither a directory neighbor, an unapproved role nor an unfinished
    # study's support record is authorization to include its contents.
    unselected = ("runs/finished/unindexed.json", "runs/finished/unrelated.json", "runs/running/diagnostics.json")
    for relative in unselected:
        save(workspace / relative, {"not_selected": True})
    record["paths"]["unrelated_attachment"] = unselected[1]
    index["records"][1]["paths"]["interaction_diagnostics"] = unselected[2]
    save(index_path, index)
    audit_before = digest(workspace / "runs/finished/independent-audit.json")
    report = inventory_module.build_inventory(workspace)
    selected = {entry["path"]: entry for entry in report["files"]}
    assert report["candidate_paths_complete"]
    assert all("paper_evidence" in selected[relative]["groups"] for relative in support.values())
    assert not any(relative in selected for relative in unselected)
    assert all(relative in selected for relative in (
        "docs/research-findings.md", "docs/constructive-memory-reference-notes.json", "docs/attention-reference-notes.json"))
    assert digest(workspace / "runs/finished/independent-audit.json") == audit_before
    # Existing audit maps cannot cover these later files: their own indexed
    # hashes and missing-path checks must still fail closed.
    save(workspace / support["interaction_diagnostics"], {"changed_after_indexing": True})
    record["paths"]["realized_treatment_check"] = "runs/finished/absent-treatment-check.json"
    save(index_path, index)
    changed = inventory_module.build_inventory(workspace)
    assert not changed["candidate_paths_complete"]
    assert any(entry["path"] == support["interaction_diagnostics"] for entry in changed["hash_or_metadata_errors"])
    assert any(entry["path"] == record["paths"]["realized_treatment_check"] for entry in changed["missing"])
    assert not (workspace / "docs/publication-readiness.json").exists()


def test_fresh_latest_keeps_explicit_old_anchor_closure_and_reports_invalid_anchors(workspace, inventory_module):
    index_path = workspace / "docs/research-evidence-index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    old = workspace / "runs/finished"
    save(old / "raw.json", {"actual_saved_old_call": True})
    old_audit = json.loads((old / "independent-audit.json").read_text(encoding="utf-8"))
    old_audit["audited_run_file_sha256"]["raw.json"] = digest(old / "raw.json")
    save(old / "independent-audit.json", old_audit)
    anchor = index["records"][0]
    anchor["hashes"] = {role + "_sha256": digest(workspace / path) for role, path in anchor["paths"].items()}
    fresh = workspace / "runs/fresh"
    save(fresh / "source-data.json", {"source_run": "fresh", "source_files": {}, "external_source": False})
    save(fresh / "raw.json", {"actual_saved_new_call": True})
    save(fresh / "summary.json", {"finished_positions": 1, "evidence_level": "luna_pilot"})
    save(fresh / "manifest.json", {"planned_positions": 1})
    save(fresh / "independent-audit.json", {"passed": True, "integrity_passed": True,
        "planned_positions": 1, "recorded_positions": 1, "provider_provenance_complete": True,
        "audited_run_file_sha256": {name: digest(fresh / name) for name in ("summary.json", "raw.json", "source-data.json")},
        "source_dependency_sha256": {}})
    index["records"].append({"id": "fresh", "status": "finished", "paths": {
        role: "runs/fresh/" + name for role, name in (("summary", "summary.json"), ("manifest", "manifest.json"), ("independent_audit", "independent-audit.json"))}})
    index["publication_anchor_runs"] = ["finished"]
    save(index_path, index)
    save(workspace / "runs/unindexed/raw.json", {"must_not_be_selected": True})
    report = inventory_module.build_inventory(workspace)
    selected = {entry["path"]: entry for entry in report["files"]}
    assert report["candidate_paths_complete"] and report["latest_completed_run"]["id"] == "fresh"
    assert [entry["id"] for entry in report["supporting_completed_runs"]] == ["finished"]
    assert report["supporting_completed_runs"][0]["provider_provenance_complete_as_recorded"] is False
    assert "supporting_run" in selected["runs/finished/raw.json"]["groups"]
    assert "latest_run" in selected["runs/fresh/raw.json"]["groups"]
    assert "source_dependency" in selected["runs/ancestor/event.json"]["groups"]
    assert "runs/unindexed/raw.json" not in selected and len(selected) == report["file_count"]
    assert report["groups"]["supporting_run"]["file_count"] > 0
    # An unavailable explicit anchor must never fall back to a different run,
    # even though the new cohort remains a valid latest completed study.
    for requested in ("unindexed", "running"):
        index["publication_anchor_runs"] = [requested]
        save(index_path, index)
        rejected = inventory_module.build_inventory(workspace)
        assert rejected["latest_completed_run"]["id"] == "fresh" and not rejected["candidate_paths_complete"]
        assert rejected["supporting_completed_runs"] == [] and rejected["hash_or_metadata_errors"]
        assert "runs/unindexed/raw.json" not in {entry["path"] for entry in rejected["files"]}
    index["publication_anchor_runs"] = ["finished"]
    save(index_path, index)
    save(old / "raw.json", {"tampered_after_audit": True})
    changed = inventory_module.build_inventory(workspace)
    assert not changed["candidate_paths_complete"]
    assert any(entry.get("path") == "runs/finished/raw.json" for entry in changed["hash_or_metadata_errors"])
    anchor["paths"]["independent_audit"] = "runs/finished/absent-audit.json"
    save(index_path, index)
    missing = inventory_module.build_inventory(workspace)
    assert not missing["candidate_paths_complete"] and missing["supporting_completed_runs"] == []
    assert any(entry["path"] == "runs/finished/absent-audit.json" for entry in missing["missing"])
    assert any("anchor incomplete" in entry["reason"] for entry in missing["hash_or_metadata_errors"])
    assert not (workspace / "docs/publication-readiness.json").exists()


def test_fresh_run_with_no_dependencies_or_source_data_is_selected_as_latest(workspace, inventory_module):
    fresh = workspace / "runs/fresh_without_source"
    save(fresh / "raw.json", {"actual_fresh_call": True})
    save(fresh / "summary.json", {"finished_positions": 1, "evidence_level": "luna_pilot"})
    save(fresh / "manifest.json", {"planned_positions": 1})
    save(fresh / "independent-audit.json", {"passed": True, "integrity_passed": True,
        "planned_positions": 1, "recorded_positions": 1, "provider_provenance_complete": True,
        "audited_run_file_sha256": {name: digest(fresh / name) for name in ("summary.json", "raw.json")},
        "source_dependency_sha256": {}})
    index_path = workspace / "docs/research-evidence-index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["records"].append({"id": "fresh_without_source", "status": "finished", "paths": {
        role: "runs/fresh_without_source/" + name for role, name in (
            ("summary", "summary.json"), ("manifest", "manifest.json"), ("independent_audit", "independent-audit.json"))}})
    save(index_path, index)
    audit_before = digest(fresh / "independent-audit.json")
    report = inventory_module.build_inventory(workspace)
    assert report["candidate_paths_complete"] and report["latest_completed_run"]["id"] == "fresh_without_source"
    assert report["latest_completed_run"]["source_dependency_base"] is None
    assert not report["ineligible_latest_candidates"] and not report["missing"] and not report["hash_or_metadata_errors"]
    selected = {item["path"]: item for item in report["files"]}
    assert "latest_run" in selected["runs/fresh_without_source/raw.json"]["groups"]
    assert "runs/fresh_without_source/source-data.json" not in selected
    assert not (fresh / "source-data.json").exists() and digest(fresh / "independent-audit.json") == audit_before
    assert not (workspace / "docs/publication-readiness.json").exists()


def test_nonempty_dependencies_without_source_data_still_fail_closed(workspace, inventory_module):
    broken = workspace / "runs/dependent_without_source"
    save(broken / "raw.json", {"cannot_publish_without_dependency_base": True})
    save(broken / "summary.json", {"finished_positions": 1, "evidence_level": "luna_pilot"})
    save(broken / "manifest.json", {"planned_positions": 1})
    save(broken / "independent-audit.json", {"passed": True, "integrity_passed": True,
        "planned_positions": 1, "recorded_positions": 1, "provider_provenance_complete": True,
        "audited_run_file_sha256": {name: digest(broken / name) for name in ("summary.json", "raw.json")},
        "source_dependency_sha256": {"event.json": digest(workspace / "runs/ancestor/event.json")}})
    index_path = workspace / "docs/research-evidence-index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["records"].append({"id": "dependent_without_source", "status": "finished", "paths": {
        role: "runs/dependent_without_source/" + name for role, name in (
            ("summary", "summary.json"), ("manifest", "manifest.json"), ("independent_audit", "independent-audit.json"))}})
    save(index_path, index)
    report = inventory_module.build_inventory(workspace, latest_run="dependent_without_source")
    assert report["latest_completed_run"] is None and not report["candidate_paths_complete"]
    assert any(item["path"] == "runs/dependent_without_source/source-data.json" for item in report["missing"])
    assert any("source dependency base is missing" in item["reason"] for item in report["ineligible_latest_candidates"])
    assert "runs/dependent_without_source/raw.json" not in {item["path"] for item in report["files"]}
    fallback = inventory_module.build_inventory(workspace)
    assert fallback["latest_completed_run"]["id"] == "finished" and not fallback["candidate_paths_complete"]
    assert not (broken / "source-data.json").exists()
    assert not (workspace / "docs/publication-readiness.json").exists()


@pytest.fixture
def reduced_audit_workspace(workspace):
    run = workspace / "runs/finished"
    save(run / "raw.json", {"actual_call": True})
    save(run / "independent-audit.json", {"passed": False, "integrity_passed": True,
        "positions": 1, "calls": 1, "retained_all_positions": True, "provider_provenance_complete": False})
    bindings = {"schema": "recorded_run_bindings_v1", "planned_positions": 1, "recorded_positions": 1,
        **{role + "_sha256": digest(run / name) for role, name in (
            ("manifest", "manifest.json"), ("summary", "summary.json"), ("independent_audit", "independent-audit.json"))},
        "audited_run_file_sha256": {name: digest(run / name) for name in ("raw.json", "summary.json", "source-data.json")},
        "source_dependency_sha256": {"event.json": digest(workspace / "runs/ancestor/event.json")}}
    save(run / "publication-bindings.json", bindings)
    index_path = workspace / "docs/research-evidence-index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["records"][0]["paths"]["publication_bindings"] = "runs/finished/publication-bindings.json"
    index["records"][0]["hashes"] = {"publication_bindings_sha256": digest(run / "publication-bindings.json")}
    save(index_path, index)
    return workspace


def test_explicit_sidecar_binds_reduced_audit_without_rewriting_or_reauditing(reduced_audit_workspace, inventory_module):
    workspace = reduced_audit_workspace
    audit_path = workspace / "runs/finished/independent-audit.json"
    before = digest(audit_path)
    report = inventory_module.build_inventory(workspace)
    assert report["inventory_version"] == 3 and report["candidate_paths_complete"]
    assert report["latest_completed_run"]["file_inventory_source"] == "indexed_publication_bindings_not_a_new_audit"
    assert report["latest_completed_run"]["audit_passed_as_recorded"] is False
    selected = {entry["path"]: entry for entry in report["files"]}
    assert "paper_evidence" in selected["runs/finished/publication-bindings.json"]["groups"]
    assert "latest_run" in selected["runs/finished/raw.json"]["groups"]
    assert "source_dependency" in selected["runs/ancestor/event.json"]["groups"]
    assert digest(audit_path) == before and not (workspace / "docs/publication-readiness.json").exists()


@pytest.mark.parametrize("fault", ["sidecar_hash", "manifest_binding", "summary_binding", "audit_binding", "missing_sidecar",
                                  "position_count", "retained_positions", "missing_raw", "legacy_not_overridden"])
def test_sidecar_hash_bindings_missing_files_and_original_audit_checks_fail_closed(reduced_audit_workspace, inventory_module, fault):
    workspace = reduced_audit_workspace
    run = workspace / "runs/finished"
    path = run / "publication-bindings.json"
    bindings = json.loads(path.read_text(encoding="utf-8"))
    index_path = workspace / "docs/research-evidence-index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if fault == "sidecar_hash":
        bindings["unindexed_change"] = True
    elif fault.endswith("_binding"):
        field = {"manifest_binding": "manifest_sha256", "summary_binding": "summary_sha256", "audit_binding": "independent_audit_sha256"}[fault]
        bindings[field] = "0" * 64
    elif fault == "missing_sidecar":
        index["records"][0]["paths"]["publication_bindings"] = "runs/finished/absent-bindings.json"
    elif fault == "position_count":
        bindings["recorded_positions"] = 2
    elif fault == "retained_positions":
        audit = json.loads((run / "independent-audit.json").read_text(encoding="utf-8"))
        audit["retained_all_positions"] = False
        save(run / "independent-audit.json", audit)
        bindings["independent_audit_sha256"] = digest(run / "independent-audit.json")
    elif fault == "missing_raw":
        bindings["audited_run_file_sha256"]["absent-raw.json"] = bindings["audited_run_file_sha256"].pop("raw.json")
    else:
        audit = json.loads((run / "independent-audit.json").read_text(encoding="utf-8"))
        audit.update(planned_positions=1, recorded_positions=0, audited_run_file_sha256={}, source_dependency_sha256={})
        save(run / "independent-audit.json", audit)
        bindings["independent_audit_sha256"] = digest(run / "independent-audit.json")
    save(path, bindings)
    if fault != "sidecar_hash":
        index["records"][0]["hashes"]["publication_bindings_sha256"] = digest(path)
    save(index_path, index)
    report = inventory_module.build_inventory(workspace)
    assert not report["candidate_paths_complete"]
    assert report["missing"] or report["hash_or_metadata_errors"] or report["ineligible_latest_candidates"]
    if fault != "missing_raw":
        assert report["latest_completed_run"] is None
        assert "runs/finished/raw.json" not in {entry["path"] for entry in report["files"]}


def test_dependency_escape_exclusions_missing_and_hash_changes_are_reported(workspace, inventory_module):
    run = workspace / "runs/finished"
    outside = workspace.parent / "outside-secret.json"
    outside.write_text("must not be selected", encoding="utf-8")
    for relative in (".chatgpt-plan-local/private.json", "practice-audit-8datktgh/keep.json", "runs/ancestor/host-id.json", "runs/ancestor/account-config.json"):
        save(workspace / relative, {"never_export": True})
    path = run / "independent-audit.json"
    audit = json.loads(path.read_text(encoding="utf-8"))
    audit["source_dependency_sha256"].update({"../../../outside-secret.json": "0" * 64,
        "../../.chatgpt-plan-local/private.json": "0" * 64, "../../practice-audit-8datktgh/keep.json": "0" * 64,
        "host-id.json": "0" * 64, "account-config.json": "0" * 64, "missing.json": "0" * 64, "event.json": "0" * 64})
    save(path, audit)
    report = inventory_module.build_inventory(workspace)
    assert len(report["rejected_paths"]) == 5 and report["missing"] and report["hash_or_metadata_errors"]
    assert not report["candidate_paths_complete"]
    assert not any("private.json" in entry["path"] or "keep.json" in entry["path"] or "host-id" in entry["path"] for entry in report["files"])
    assert (workspace / "practice-audit-8datktgh/keep.json").exists() and outside.read_text() == "must not be selected"


def test_symlink_is_not_followed_even_when_its_target_is_inside_workspace(workspace, inventory_module):
    link = workspace / "runs/ancestor/link.json"
    try:
        link.symlink_to(workspace / "runs/ancestor/event.json")
    except (OSError, NotImplementedError):
        pytest.skip("This host does not allow unprivileged symlink creation")
    guard = inventory_module.Inventory(workspace)
    assert guard.add(link, "source_dependency") is None
    assert guard.rejected[0]["reason"] == "symlink or directory junction is not followed"
    assert not guard.files


def test_detected_link_is_rejected_before_file_read_on_hosts_without_symlink_creation(workspace, inventory_module, monkeypatch):
    path = workspace / "runs/ancestor/event.json"
    original_is_symlink = Path.is_symlink
    original_open = Path.open
    monkeypatch.setattr(Path, "is_symlink", lambda value: value == path or original_is_symlink(value))

    def guarded_open(value, *args, **kwargs):
        if value == path:
            pytest.fail("A detected link must not be opened")
        return original_open(value, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    guard = inventory_module.Inventory(workspace)
    assert guard.add(path, "source_dependency") is None
    assert guard.rejected[0]["reason"] == "symlink or directory junction is not followed"


def test_publication_extra_files_include_only_explicit_hash_bound_files(workspace, inventory_module):
    index_path = workspace / "docs/research-evidence-index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    relative = "runs/publication-preflight/selected.json"
    neighbor = "runs/publication-preflight/unselected.json"
    save(workspace / relative, {"explicit_attachment": True})
    save(workspace / neighbor, {"not_authorized_by_directory": True})
    index["publication_extra_files"] = {relative: digest(workspace / relative)}
    save(index_path, index)
    before = digest(index_path)
    report = inventory_module.build_inventory(workspace)
    selected = {entry["path"]: entry for entry in report["files"]}
    assert report["candidate_paths_complete"]
    assert selected[relative]["groups"] == ["paper_evidence"]
    assert selected[relative]["sha256"] == index["publication_extra_files"][relative]
    assert neighbor not in selected
    assert all("core" in selected[path]["groups"] for path in (
        "docs/research-paper.md", "docs/memory-theory-reference-notes.json", "docs/next-self-continuity-design.md",
        "docs/research-conclusion-report.md", "docs/handoff-to-codex.md"))
    assert digest(index_path) == before and not (workspace / "docs/publication-readiness.json").exists()


def test_publication_extra_files_report_changed_and_missing_attachments(workspace, inventory_module):
    index_path = workspace / "docs/research-evidence-index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    changed, missing = "runs/extras/changed.json", "runs/extras/missing.json"
    save(workspace / changed, {"original": True})
    index["publication_extra_files"] = {changed: digest(workspace / changed), missing: "0" * 64}
    save(index_path, index)
    save(workspace / changed, {"different_bytes": True})
    report = inventory_module.build_inventory(workspace)
    assert not report["candidate_paths_complete"]
    assert any(item.get("path") == changed and item["reason"] == "recorded hash differs from actual bytes"
               for item in report["hash_or_metadata_errors"])
    assert {"path": missing, "purpose": "paper_evidence"} in report["missing"]


@pytest.mark.parametrize("extras", [None, [], "not a map", {"runs/extras/unread.json": None},
                                  {"runs/extras/unread.json": "z" * 64}, {"runs/extras/unread.json": "0" * 63}])
def test_publication_extra_files_reject_invalid_map_or_hash_without_reading(workspace, inventory_module, monkeypatch, extras):
    index_path = workspace / "docs/research-evidence-index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    index["publication_extra_files"] = extras
    save(index_path, index)
    forbidden = workspace / "runs/extras/unread.json"
    save(forbidden, {"must_not_be_opened": True})
    original_open = Path.open

    def guarded_open(value, *args, **kwargs):
        if value == forbidden:
            pytest.fail("An invalid attachment hash must not authorize reading the file")
        return original_open(value, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    report = inventory_module.build_inventory(workspace)
    assert not report["candidate_paths_complete"]
    assert any(item.get("field") == "publication_extra_files" for item in report["hash_or_metadata_errors"])
    assert "runs/extras/unread.json" not in {entry["path"] for entry in report["files"]}


def test_publication_extra_files_use_path_guard_and_never_expand_directories(workspace, inventory_module, monkeypatch):
    index_path = workspace / "docs/research-evidence-index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    directory, linked = "runs/extras/directory", "runs/extras/link.json"
    hidden, absolute = ".chatgpt-plan-local/private.json", workspace / "runs/extras/absolute.json"
    for path in (workspace / directory / "neighbor.json", workspace / linked, workspace / hidden, absolute):
        save(path, {"must_not_be_selected": True})
    index["publication_extra_files"] = {key: "0" * 64 for key in (
        "../outside.json", hidden, directory, linked, str(absolute), "C:relative-on-drive.json")}
    save(index_path, index)
    original_is_symlink = Path.is_symlink
    original_open = Path.open
    forbidden = {workspace / linked, workspace / hidden, absolute, workspace / directory / "neighbor.json"}
    monkeypatch.setattr(Path, "is_symlink", lambda value: value == workspace / linked or original_is_symlink(value))

    def guarded_open(value, *args, **kwargs):
        if value in forbidden or not value.is_relative_to(workspace):
            pytest.fail("An excluded attachment, directory neighbor or escaped path must not be read")
        return original_open(value, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guarded_open)
    report = inventory_module.build_inventory(workspace)
    assert not report["candidate_paths_complete"]
    assert len(report["rejected_paths"]) == 3
    assert sum(item.get("field") == "publication_extra_files" for item in report["hash_or_metadata_errors"]) == 2
    assert {"path": directory, "purpose": "paper_evidence"} in report["missing"]
    assert not any(entry["path"].startswith("runs/extras/") for entry in report["files"])
