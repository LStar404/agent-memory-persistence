"""Check policy claims against trusted, field-specific memory annotations."""

from __future__ import annotations

from collections.abc import Callable

from .memory import MemoryStore


POLICY_FIELDS = ("restrict_access", "deadline_check")


def policy_evidence_validator(
    memory: MemoryStore, claims: dict[str, dict[str, bool]],
) -> Callable[[dict, dict], list[str]]:
    """Build a guard for the two-field policy submission tool.

    The caller supplies trusted annotations of which field and value each record
    supports. These annotations describe the evidence, independent of the model's
    proposed policy. A derived record needs a matching annotation and one full
    live branch in which every member supports the same field and value.

    The runtime separately checks which records the model could cite. This guard
    establishes support for the cited choices under the supplied annotations.
    It does not infer claims from prose or resolve competing sources.
    """
    trusted = {}
    for record_id, fields in claims.items():
        if not isinstance(record_id, str) or not record_id.strip() or not isinstance(fields, dict):
            raise ValueError("Action evidence annotations must map record IDs to policy fields")
        if any(field not in POLICY_FIELDS or type(value) is not bool for field, value in fields.items()):
            raise ValueError("Action evidence annotations require known fields and boolean values")
        trusted[record_id] = dict(fields)

    def validate(decision: dict, state: dict) -> list[str]:
        arguments = decision.get("arguments")
        if (not isinstance(arguments, dict) or set(arguments) != set(POLICY_FIELDS)
                or any(type(arguments[field]) is not bool for field in POLICY_FIELDS)):
            return ["Policy submission requires exactly restrict_access and deadline_check as booleans."]

        cited = decision.get("evidence_ids", [])
        if not isinstance(cited, list) or any(not isinstance(record_id, str) for record_id in cited):
            return ["Policy evidence must be a list of record IDs."]
        records = {record["id"]: record for record in memory.snapshot()["records"]}
        focus = state.get("focus_subject")
        subject = state.get("subject")
        dimension = state.get("dimension")
        checked = {}

        def grounded(record_id, field, value, root_subject):
            key = (record_id, field, value, root_subject)
            if key not in checked:
                checked[key] = False
                record = records.get(record_id)
                if (record and record["status"] == "active" and record["subject"] == root_subject
                        and (not focus or record["subject"] == focus)
                        and (not subject or record["subject"] == subject)
                        and (not dimension or record["dimension"] == dimension)
                        and trusted.get(record_id, {}).get(field) is value):
                    checked[key] = (
                        record["accepted"] is True if record["kind"] == "evidence" else
                        any(branch and all(grounded(member, field, value, root_subject) for member in branch)
                            for branch in record["support_sets"])
                    )
            return checked[key]

        def cited_supports(field, value):
            return any(record_id in records and grounded(record_id, field, value, records[record_id]["subject"])
                       for record_id in cited)

        errors = []
        for field in POLICY_FIELDS:
            value = arguments[field]
            proposal = f"{field}={str(value).lower()}"
            if not cited_supports(field, value):
                errors.append(f"Action evidence: {proposal} needs its own current cited record supporting that value.")
            elif cited_supports(field, not value):
                errors.append(f"Action evidence: current cited records conflict for {proposal}.")
        return errors

    return validate
