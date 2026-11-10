import pytest

from experience_loops.action_evidence import policy_evidence_validator
from experience_loops.memory import MemoryStore


@pytest.fixture
def store(tmp_path):
    memory = MemoryStore(tmp_path / "memory.sqlite")
    yield memory
    memory.close()


def evidence(store, record_id, dimension, *, subject="Mira", accepted=True):
    store.put_evidence(record_id, record_id, subject, dimension, "trusted fixture", accepted)


def decision(restrict, deadline, *ids):
    return {"arguments": {"restrict_access": restrict, "deadline_check": deadline}, "evidence_ids": list(ids)}


def test_true_and_false_need_their_own_cited_support(store):
    evidence(store, "old", "confidentiality")
    evidence(store, "clearance", "confidentiality")
    evidence(store, "late", "timeliness")
    check = policy_evidence_validator(store, {"old": {"restrict_access": True},
                                              "clearance": {"restrict_access": False},
                                              "late": {"deadline_check": True}})
    assert check(decision(True, True, "old", "late"), {}) == []
    assert "conflict" in check(decision(True, True, "old", "clearance", "late"), {})[0]
    store.retract("old", "clearance")

    assert check(decision(False, True, "clearance", "late"), {}) == []
    for value in (True, False):
        proposal = decision(value, True, "old", "late", "receipt-123")
        proposal["claims"] = {"late": {"restrict_access": value}}
        errors = check(proposal, {})
        assert len(errors) == 1 and f"restrict_access={str(value).lower()}" in errors[0]


def test_active_derived_record_loses_only_the_revoked_claim(store):
    evidence(store, "access", "confidentiality")
    evidence(store, "delivery", "timeliness")
    store.derive("review", "Review flag", "Mira", "coordination", [["access"], ["delivery"]])
    evidence(store, "correction", "confidentiality")
    store.derive("new_access", "Clearance", "Mira", "confidentiality", [["correction"]])
    check = policy_evidence_validator(store, {
        "review": {"restrict_access": True, "deadline_check": True},
        "access": {"restrict_access": True}, "delivery": {"deadline_check": True},
        "correction": {"restrict_access": False}, "new_access": {"restrict_access": False},
    })
    assert check(decision(True, True, "review"), {}) == []
    store.retract("access", "correction")
    assert store.get("review")["status"] == "active"
    errors = check(decision(True, True, "review"), {})
    assert len(errors) == 1 and "restrict_access=true" in errors[0]
    assert check(decision(False, True, "new_access", "review"), {}) == []


@pytest.mark.parametrize("second_subject,second_dimension,accepted,annotation", [
    ("Theo", "confidentiality", True, True),
    ("Mira", "timeliness", True, True),
    ("Mira", "confidentiality", False, True),
    ("Mira", "confidentiality", True, False),
    ("Mira", "confidentiality", True, None),
])
def test_every_member_of_derived_branch_must_support_the_same_scoped_claim(
    store, second_subject, second_dimension, accepted, annotation,
):
    evidence(store, "first", "confidentiality")
    evidence(store, "second", second_dimension, subject=second_subject, accepted=accepted)
    evidence(store, "delay", "confidentiality")
    store.derive("conclusion", "Two audits", "Mira", "confidentiality", [["first", "second"]])
    claims = {"first": {"restrict_access": True}, "conclusion": {"restrict_access": True},
              "delay": {"deadline_check": True}}
    if annotation is not None:
        claims["second"] = {"restrict_access": annotation}
    check = policy_evidence_validator(store, claims)
    assert check(decision(True, True, "first", "delay"), {"focus_subject": "Mira"}) == []
    assert "restrict_access=true" in check(
        decision(True, True, "conclusion", "delay"), {"focus_subject": "Mira", "dimension": "confidentiality"},
    )[0]


@pytest.mark.parametrize("arguments", [
    {"restrict_access": True},
    {"restrict_access": 1, "deadline_check": False},
    {"restrict_access": True, "deadline_check": False, "extra": False},
    [True, False],
])
def test_malformed_policy_cannot_reach_commit(store, arguments):
    check = policy_evidence_validator(store, {})
    assert "as booleans" in check({"arguments": arguments}, {})[0]
