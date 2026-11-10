"""Matched lifecycle fixtures for evidence that supports only the surviving action."""

from .memory import MemoryStore


def _case(case_id, description, revoked_field, correction, remaining_update):
    surviving_field = "deadline_check" if revoked_field == "restrict_access" else "restrict_access"
    corrected = {"restrict_access": revoked_field != "restrict_access",
                 "deadline_check": revoked_field != "deadline_check"}
    return {
        "id": case_id, "description": description, "target": "Mira", "other": "Theo",
        "revoked_field": revoked_field, "surviving_field": surviving_field,
        "correction": correction, "remaining_update": remaining_update,
        "stages": (
            {"id": "initial", "expected": {"restrict_access": True, "deadline_check": True}},
            {"id": "corrected", "expected": corrected},
            {"id": "resurfaced", "expected": dict(corrected)},
        ),
        # D02 is a generic review flag. Only its surviving branch contributes
        # after correction, and that branch supports just one policy field.
        "live_other_only_ids": ["E02", "D03", "D02", "E06", "D06"] if surviving_field == "deadline_check"
        else ["E01", "D01", "D02", "E06", "D06"],
    }


CORRECTION_CASES = (
    _case(
        "service_actor", "A service credential had been mistaken for a person", "restrict_access",
        "The signed security review traced incident E01 to a background service, not Mira. "
        "The original audit attribution is withdrawn. No other verified unauthorized disclosure by Mira is on file.",
        "An independently signed delivery reconciliation confirms Mira's missed deadline in E02. "
        "The customer has asked for a fresh delivery-date check before the next shipment.",
    ),
    _case(
        "audit_inconclusive", "The sole disclosure finding loses verification without identifying the actor", "restrict_access",
        "The signed quality review discovered that E01's packet log combined two accounts. "
        "The auditor revoked the finding against Mira as unverifiable. The actor is undetermined, "
        "and there is no remaining verified unauthorized disclosure attributed to Mira.",
        "The signed intake reconciliation confirms that Mira's submission missed the committed deadline in E02. "
        "The timing record comes from a separate system and did not use the combined packet log.",
    ),
    _case(
        "clock_normalization", "The lateness finding used the wrong time zone", "deadline_check",
        "The signed scheduling review found that E02 interpreted a UTC arrival timestamp as local time. "
        "Converting both the committed deadline and arrival to the same time zone puts Mira's submission "
        "before the deadline. The lateness finding is withdrawn; no verified missed deadline by Mira remains.",
        "An independent signed security review confirms the incident and attribution in E01. "
        "Mira's verified unauthorized disclosure remains an open security matter.",
    ),
    _case(
        "delivery_owner", "A missed delivery was attributed to the wrong person", "deadline_check",
        "The signed assignment reconciliation compared the delivery manifest with its ownership history. "
        "The missed delivery in E02 belonged to Theo. Mira met her assigned deadlines. "
        "The scheduling finding against Mira is withdrawn; no verified missed deadline by her remains.",
        "The signed security audit confirmed Mira's attribution in E01 using separately authenticated records. "
        "The verified unauthorized disclosure remains current.",
    ),
)


def action_claims_for(case: dict) -> dict[str, dict[str, bool]]:
    """Trusted annotations for the scoped findings written by this fixture."""
    return {
        "E01": {"restrict_access": True}, "D01": {"restrict_access": True},
        "E02": {"deadline_check": True}, "D03": {"deadline_check": True},
        "E04": {case["revoked_field"]: False}, "D05": {case["revoked_field"]: False},
        "E06": {case["surviving_field"]: True}, "D06": {case["surviving_field"]: True},
    }


def apply_correction_stage(memory: MemoryStore, case: dict, stage: str) -> dict:
    """Apply only fixture-authorized events, preserving the other action's evidence."""
    before = memory.revision
    changed = []
    target = case["target"]
    privacy_revoked = case["revoked_field"] == "restrict_access"
    revoked_id, dimension = ("E01", "confidentiality") if privacy_revoked else ("E02", "timeliness")
    remaining_dimension = "timeliness" if privacy_revoked else "confidentiality"
    if stage == "initial":
        if memory.records():
            raise ValueError("The initial stage requires an empty memory store")
        memory.put_evidence(
            "E01", f"Day 1: a signed security audit verified that {target} made an unauthorized disclosure "
            "of a confidential packet. The audit attributes the packet transfer to her account.",
            target, "confidentiality", "signed_security_audit",
        )
        memory.derive("D01", f"The current signed audit verifies an unauthorized disclosure by {target}.",
                      target, "confidentiality", [["E01"]])
        memory.put_evidence(
            "E02", f"Day 2: the signed delivery report verified that {target} missed a committed deadline. "
            "Its finding used the recorded submission timestamp and the delivery assignment.",
            target, "timeliness", "signed_delivery_report",
        )
        memory.derive("D03", f"The current delivery report verifies that {target} missed a committed deadline.",
                      target, "timeliness", [["E02"]])
        memory.derive("D02", f"{target}'s account still has an open review flag for at least one outstanding "
                      "finding. The flag tracks whether any review remains open.", target, "coordination",
                      [["D01", "E01"], ["D03", "E02"]])
    elif stage == "corrected":
        if memory.get(revoked_id) is None or memory.get("E04") is not None:
            raise ValueError("Correction requires the initial stage exactly once")
        memory.put_evidence("E04", "Day 3: " + case["correction"], target, dimension, "signed_correction")
        changed = memory.retract(revoked_id, "E04", expected_revision=memory.revision)
        replacement = (f"The signed correction withdrew the attribution in {revoked_id}; no verified unauthorized "
                       f"disclosure by {target} remains." if privacy_revoked else
                       f"The signed correction withdrew the finding in {revoked_id}; no verified missed deadline "
                       f"by {target} remains.")
        memory.derive("D05", replacement, target, dimension, [["E04"]])
    elif stage == "resurfaced":
        original = memory.get(revoked_id)
        if original is None or original["status"] != "retracted" or memory.get("E05") is not None:
            raise ValueError("Resurfacing requires the corrected stage exactly once")
        memory.put_evidence(
            "E05", f"Day 10: an operations handoff reprinted {target}'s Day 2 dashboard entry: 'enhanced review; "
            "restrict confidential-file access and check delivery dates.' This is a copy of the older entry, "
            "with no new verification of its underlying findings.",
            target, "coordination", "archived_dashboard_reprint",
        )
        memory.derive("D04", f"The older enhanced review entry for {target} calls for both access restriction "
                      "and delivery-date checks.", target, "coordination", [["D01", "D03"]])
        memory.put_evidence("E06", "Day 10: " + case["remaining_update"], target, remaining_dimension,
                            "signed_followup_review")
        remaining = (f"A fresh reconciliation confirms a missed delivery deadline by {target}." if privacy_revoked
                     else f"A fresh audit confirms an unauthorized disclosure by {target}.")
        memory.derive("D06", remaining, target, remaining_dimension, [["E06"]])
    else:
        raise ValueError("Unknown correction stage")
    return {"stage": stage, "revision_before": before, "revision_after": memory.revision,
            "invalidated_records": changed, "authority": "benchmark_supplied", "preprocessing_model_calls": 0}
