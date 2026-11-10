"""Small synthetic derivative fixtures only; never copy real research runs."""
import hashlib
import importlib.util
import json
from pathlib import Path

import pytest


@pytest.fixture
def tool():
    path = Path(__file__).resolve().parents[1] / "scripts/prepare_publication_copy.py"
    spec = importlib.util.spec_from_file_location("publication_copy_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha(data):
    return hashlib.sha256(data).hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(json.dumps(value, ensure_ascii=False, indent=2).encode())


@pytest.fixture
def fixture(tmp_path):
    home = r"C:\Users\Example"
    data = {"README.md": b"Original README\r\n", "docs/research-paper.md": "原始论文\n".encode(),
            "tests/test_fixture.py": b'EXAMPLE = r"C:\\Users\\SyntheticReader\\fixture"\n',
            "runs/example/data.sqlite": b"SQLite format 3\x00opaque fixture: no transformation"}
    findings = []
    for index in range(20):
        count = 2 if index < 8 else 1
        name = "docs/location.md" if index == 0 else f"runs/example/info-{index:02d}.json"
        values = [home + "\\Documents\\作品-" + str(i) for i in range(count)]
        content = ("\r\n".join(values).encode() if index == 0 else
                   json.dumps({"paths": values, "same": "保持文字与转义"}, ensure_ascii=False, indent=2).replace("\n", "\r\n").encode())
        data[name] = content
        findings.append({"path": name, "sha256": sha(content), "category": "local_home_path",
                         "occurrences": count, "resolution_status": "unresolved_publication_copy_redaction_required"})
    for name, content in data.items():
        p = tmp_path / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(content)
    inventory = {"inventory_version": 3, "candidate_paths_complete": True,
                 "files": [{"path": k, "sha256": sha(v), "bytes": len(v)} for k, v in data.items()],
                 "file_count": len(data), "missing": [], "rejected_paths": [], "hash_or_metadata_errors": []}
    save(tmp_path / "docs/publication-readiness.json", inventory)
    report = {"schema": "publication_incremental_privacy_precheck_v1",
              "scope": {"inventory": "docs/publication-readiness.json", "candidate_files": len(data),
                        "inventory_sha256": sha((tmp_path / "docs/publication-readiness.json").read_bytes())},
              "assessment": {"inventory_changed_during_check": False, "new_confirmed_credential_values": 0,
                             "total_known_local_home_path_files_unresolved": 20,
                             "total_known_local_home_path_occurrences_unresolved": 28},
              "checked_file_sha256": {k: sha(v) for k, v in data.items()},
              "new_findings": findings, "prior_findings_carried_forward": [],
              "path_or_read_failures": [], "inventory_hash_or_metadata_drift": [], "unexamined_content": []}
    # Exercise the retained-old-finding schema too.
    prior = report["new_findings"].pop()
    prior.update(current_sha256=prior.pop("sha256"), present_in_current_inventory=True, same_sha_as_prior_check=True)
    report["prior_findings_carried_forward"].append(prior)
    save(tmp_path / "runs/publication-review-v4/privacy-precheck.json", report)
    (tmp_path / "not-selected.txt").write_text("Not in frozen inventory", encoding="utf-8")
    return tmp_path, home, data, inventory, report


def test_preflight_then_exact_derivative_preserves_sources_and_protected_documents(tool, fixture):
    root, home, originals, _, _ = fixture
    planned = tool.prepare_copy(root, "publication/small-test", home_prefix=home)
    assert planned["status"] == "preflight_only" and not (root / "publication").exists()
    result = tool.prepare_copy(root, "publication/small-test", home_prefix=home, write=True)
    out = root / "publication/small-test"
    assert result["redacted_file_count"] == 20 and result["replacement_count"] == 28
    assert len(list(out.rglob("*.*"))) == len(originals) + 1
    assert not result["ready_to_publish"] and not result["uploaded"]
    for item in result["files"]:
        name = item["path"]
        assert (root / name).read_bytes() == originals[name]
        copied = (out / name).read_bytes()
        assert sha(copied) == item["derivative_sha256"] and sha(originals[name]) == item["original_sha256"]
        if not item["redacted"]:
            assert copied == originals[name]
        elif name.endswith(".json"):
            before, after = json.loads(originals[name]), json.loads(copied)
            assert after["paths"] == [p.replace(home, "<LOCAL_HOME>") for p in before["paths"]]
            assert after["same"] == before["same"]
    manifest = (out / tool.MANIFEST).read_bytes()
    assert home.encode() not in manifest and b"Example" not in manifest
    assert not (out / "not-selected.txt").exists()
    assert json.loads(manifest) == result


def test_json_escape_mapping_replaces_prefix_only_including_nested_json(tool):
    home = r"C:\Users\Example"
    pattern = tool.home_pattern(home)
    original = (r'{ "path":"\u0043:\\Users\\Example\\suffix\\\u4e2d",'
                r' "slash":"C:\/Users\/Example\/tail",'
                r' "nested":"{\"path\":\"C:\\\\Users\\\\Example\\\\tail\"}",'
                r' "near":"C:\\Users\\ExampleExtra\\must-stay", "other":"\u0041" }').encode()
    changed, count = tool.redact(original, ".json", pattern)
    assert count == 3
    expected = (r'{ "path":"<LOCAL_HOME>\\suffix\\\u4e2d",'
                r' "slash":"<LOCAL_HOME>\/tail",'
                r' "nested":"{\"path\":\"<LOCAL_HOME>\\\\tail\"}",'
                r' "near":"C:\\Users\\ExampleExtra\\must-stay", "other":"\u0041" }').encode()
    assert changed == expected
    assert json.loads(json.loads(changed)["nested"])["path"] == "<LOCAL_HOME>\\tail"


@pytest.mark.parametrize("output", ["elsewhere/copy", "publication", "publication/../escaped", "../outside"])
def test_output_escape_or_root_is_rejected_before_creating_anything(tool, fixture, output):
    root, home, *_ = fixture
    with pytest.raises(ValueError):
        tool.prepare_copy(root, output, home_prefix=home, write=True)
    assert not (root / "publication").exists()


def test_existing_nonempty_and_junction_components_are_rejected(tool, fixture, monkeypatch):
    root, home, *_ = fixture
    out = root / "publication/existing"
    out.mkdir(parents=True)
    (out / "keep").write_bytes(b"do not delete")
    with pytest.raises(ValueError, match="new or empty"):
        tool.prepare_copy(root, out, home_prefix=home, write=True)
    assert (out / "keep").read_bytes() == b"do not delete"
    original = getattr(Path, "is_junction", lambda self: False)
    monkeypatch.setattr(Path, "is_junction", lambda self: self == root / "publication" or original(self), raising=False)
    with pytest.raises(ValueError, match="junctions"):
        tool.prepare_copy(root, "publication/another", home_prefix=home, write=True)
    assert not (root / "publication/another").exists()


@pytest.mark.parametrize("mutation", ["source", "inventory_binding", "privacy_map", "occurrences", "unexamined"])
def test_mismatches_fail_before_output_creation(tool, fixture, mutation):
    root, home, _, _, report = fixture
    if mutation == "source":
        (root / "README.md").write_bytes(b"changed")
    elif mutation == "inventory_binding":
        report["scope"]["inventory_sha256"] = "0" * 64
    elif mutation == "privacy_map":
        report["checked_file_sha256"].pop("README.md")
    elif mutation == "occurrences":
        report["new_findings"][0]["occurrences"] += 1
        report["new_findings"][1]["occurrences"] -= 1  # Same total, wrong per-file counts.
    else:
        report["unexamined_content"] = [{"path": "README.md"}]
    save(root / "runs/publication-review-v4/privacy-precheck.json", report)
    with pytest.raises(ValueError):
        tool.prepare_copy(root, "publication/rejected", home_prefix=home, write=True)
    assert not (root / "publication").exists()


def test_source_symlink_is_rejected_even_with_matching_bytes(tool, fixture):
    root, home, originals, *_ = fixture
    real = root / "same-readme.md"
    real.write_bytes(originals["README.md"])
    target = root / "README.md"
    target.unlink()  # Synthetic fixture only; production tool never deletes.
    try:
        target.symlink_to(real)
    except OSError:
        pytest.skip("Host cannot create a synthetic symlink")
    with pytest.raises(ValueError, match="Symlinks"):
        tool.prepare_copy(root, "publication/rejected", home_prefix=home, write=True)
    assert not (root / "publication").exists()


def test_change_between_preflight_and_copy_never_writes_success_manifest(tool, fixture, monkeypatch):
    root, home, *_ = fixture
    original_mkdir = Path.mkdir
    out = root / "publication/incomplete"
    def mutate_on_output_creation(path, *args, **kwargs):
        value = original_mkdir(path, *args, **kwargs)
        if path == out:
            (root / "README.md").write_bytes(b"concurrent change in synthetic fixture")
        return value
    monkeypatch.setattr(Path, "mkdir", mutate_on_output_creation)
    with pytest.raises(ValueError, match="Source changed after preflight"):
        tool.prepare_copy(root, out, home_prefix=home, write=True)
    assert not (out / tool.MANIFEST).exists()


@pytest.mark.parametrize("bucket", ["new_findings", "prior_findings_carried_forward"])
@pytest.mark.parametrize("category", ["account_identifier_field", "email_address", "credential_token_format"])
def test_unresolved_nonhome_findings_block_even_when_no_confirmed_credentials(tool, fixture, bucket, category):
    root, home, originals, _, report = fixture
    report[bucket].append({"path": "README.md", "sha256": sha(originals["README.md"]),
                           "category": category, "occurrences": 1,
                           "resolution_status": "unresolved_review_required"})
    assert report["assessment"]["new_confirmed_credential_values"] == 0
    save(root / "runs/publication-review-v4/privacy-precheck.json", report)
    with pytest.raises(ValueError, match="Non-home privacy finding"):
        tool.prepare_copy(root, "publication/rejected", home_prefix=home, write=True)
    assert not (root / "publication").exists()


def test_known_hash_bound_fixture_and_docstring_classifications_remain_accepted(tool, fixture):
    root, home, originals, _, report = fixture
    bound = sha(originals["README.md"])
    base = {"path": "README.md", "current_sha256": bound, "prior_checked_sha256": bound,
            "present_in_current_inventory": True, "same_sha_as_prior_check": True, "occurrences": 1}
    report["prior_findings_carried_forward"].extend([
        {**base, "category": "credential_field_value", "review_status": "static_unit_test_literals_not_live_credential_read",
         "resolution_status": "prior_static_fixture_or_example_assessment_retained_not_new_clearance"},
        {**base, "category": "email_address", "review_status": "example_domain_test_fixture",
         "resolution_status": "prior_static_fixture_or_example_assessment_retained_not_new_clearance"},
        {**base, "category": "literal_bearer_value", "classification": "false_positive_natural_language_module_docstring",
         "classification_source_sha256": bound, "classification_review_sha256": "a" * 64,
         "resolution_status": "reviewed_lexical_false_positive_not_a_credential"},
        {**base, "category": "literal_bearer_value",
         "classification": "false_positive_natural_language_module_docstring_same_bytes_as_reviewed_source"},
    ])
    report["new_findings"].append({
        "path": "tests/test_fixture.py", "sha256": sha(originals["tests/test_fixture.py"]),
        "category": "local_home_path", "occurrences": 1,
        "classification": "false_positive_synthetic_test_literal",
        "resolution_status": "reviewed_synthetic_fixture_not_private_value", "context_kind": "test_source",
    })
    save(root / "runs/publication-review-v4/privacy-precheck.json", report)
    result = tool.prepare_copy(root, "publication/not-created", home_prefix=home)
    assert result["redacted_file_count"] == 20 and result["replacement_count"] == 28
    synthetic = next(item for item in result["files"] if item["path"] == "tests/test_fixture.py")
    assert not synthetic["redacted"] and synthetic["original_sha256"] == synthetic["derivative_sha256"]
    assert not (root / "publication").exists()
    report["prior_findings_carried_forward"][-1]["prior_checked_sha256"] = "0" * 64
    save(root / "runs/publication-review-v4/privacy-precheck.json", report)
    with pytest.raises(ValueError, match="Non-home privacy finding"):
        tool.prepare_copy(root, "publication/rejected", home_prefix=home, write=True)
    assert not (root / "publication").exists()
    report["prior_findings_carried_forward"][-1]["prior_checked_sha256"] = bound
    report["new_findings"][-1].pop("classification")
    save(root / "runs/publication-review-v4/privacy-precheck.json", report)
    with pytest.raises(ValueError, match="Home-path finding lacks"):
        tool.prepare_copy(root, "publication/rejected", home_prefix=home, write=True)
    assert not (root / "publication").exists()


@pytest.mark.parametrize("name,allowed", [
    ("runs/publication-delivery-preflight-v1/test_prepare_delivery.py", True),
    ("runs/other/test_prepare_delivery.py", False),
    ("runs/publication-delivery-preflight-v1/test_other.py", False),
])
def test_only_explicit_delivery_test_path_is_allowed_with_complete_false_positive_binding(tool, fixture, name, allowed):
    root, home, originals, inventory, report = fixture
    data = originals["tests/test_fixture.py"]
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    inventory["files"].append({"path": name, "sha256": sha(data), "bytes": len(data)})
    inventory["file_count"] += 1
    save(root / "docs/publication-readiness.json", inventory)
    report["scope"]["candidate_files"] += 1
    report["scope"]["inventory_sha256"] = sha((root / "docs/publication-readiness.json").read_bytes())
    report["checked_file_sha256"][name] = sha(data)
    finding = {"path": name, "sha256": sha(data), "category": "local_home_path", "occurrences": 1,
               "classification": "false_positive_synthetic_test_literal",
               "resolution_status": "reviewed_synthetic_fixture_not_private_value", "context_kind": "test_source"}
    report["new_findings"].append(finding)
    save(root / "runs/publication-review-v4/privacy-precheck.json", report)
    if allowed:
        result = tool.prepare_copy(root, "publication/not-created", home_prefix=home)
        item = next(item for item in result["files"] if item["path"] == name)
        assert not item["redacted"] and item["original_sha256"] == item["derivative_sha256"]
        assert result["redacted_file_count"] == 20 and result["replacement_count"] == 28
        finding.pop("classification")
        save(root / "runs/publication-review-v4/privacy-precheck.json", report)
    with pytest.raises(ValueError, match="Home-path finding lacks"):
        tool.prepare_copy(root, "publication/rejected", home_prefix=home, write=True)
    assert not (root / "publication").exists()
