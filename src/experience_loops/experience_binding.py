"""Resolve archive links using persisted work and durable action receipts."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence


def _label(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _version(record: Mapping) -> tuple[str, int] | None:
    file, revision = record.get("file"), record.get("revision")
    if _label(file) and type(revision) is int and revision >= 0:
        return file, revision
    return None


def _well_formed_receipt(receipt: Mapping) -> bool:
    version = _version(receipt)
    base = receipt.get("base_revision")
    fields = receipt.get("set_fields")
    return bool(version and type(base) is int and base >= 0 and base + 1 == version[1]
                and _label(receipt.get("action_id")) and isinstance(fields, Mapping)
                and fields and all(_label(field) for field in fields))


def _witnessed(fields: Mapping, rows: Mapping) -> bool:
    if not fields.keys() <= rows.keys():
        return False
    try:
        # Exact JSON comparison avoids treating true, 1 and 1.0 as equal.
        return json.dumps(dict(fields), sort_keys=True, allow_nan=False) == json.dumps(
            {field: rows[field] for field in fields}, sort_keys=True, allow_nan=False,
        )
    except (TypeError, ValueError):
        return False


def resolve_bindings(
    workspaces: Sequence[Mapping], archive_receipts: Sequence[Mapping], proposed_links: object,
) -> tuple[list[dict], dict]:
    """Return only proven anchor/index pairs and a separate host-only audit.

    The caller loads snapshots and successful receipts from its trusted store.
    This checks the witnesses in that data; a model-proposed link or the note
    in a receipt does not establish provenance. Missing or wrong links may be
    rebuilt from a unique receipt for the exact current file and revision.
    Conflicting or duplicated versions remain unresolved.
    """
    known_workspaces = [record if isinstance(record, Mapping) else {} for record in workspaces]
    anchors = Counter(record["anchor"] for record in known_workspaces if _label(record.get("anchor")))
    versions = Counter(version for record in known_workspaces if (version := _version(record)) is not None)
    receipts_by_version = defaultdict(list)
    receipt_ids = Counter()
    invalid_receipts = []
    for position, receipt in enumerate(archive_receipts):
        if not isinstance(receipt, Mapping):
            invalid_receipts.append(position)
            continue
        version = _version(receipt)
        if version is not None:
            receipts_by_version[version].append((position, receipt))
        if _label(receipt.get("action_id")):
            receipt_ids[receipt["action_id"]] += 1
        if not _well_formed_receipt(receipt):
            invalid_receipts.append(position)

    invalid_links, bad_anchors = [], set()
    proposals = defaultdict(list)
    if proposed_links is None:
        proposed_links = ()
    elif not isinstance(proposed_links, Sequence) or isinstance(proposed_links, (str, bytes, bytearray)):
        invalid_links.append({"position": None, "reason": "invalid_collection"})
        proposed_links = ()
    for position, link in enumerate(proposed_links):
        anchor = link.get("anchor") if isinstance(link, Mapping) else None
        index = link.get("archive_index") if isinstance(link, Mapping) else None
        if not isinstance(link, Mapping) or set(link) != {"anchor", "archive_index"} or not _label(anchor):
            reason = "malformed_link"
        elif anchor not in anchors:
            reason = "unknown_anchor"
        elif type(index) is not int or not 0 <= index < len(archive_receipts):
            reason = "invalid_archive_index"
        else:
            proposals[anchor].append(index)
            continue
        invalid_links.append({"position": position, "reason": reason})
        if _label(anchor) and anchor in anchors:
            bad_anchors.add(anchor)

    bindings, links = [], []
    counts = {"retained": 0, "rebound": 0, "unresolved": 0}
    for position, workspace in enumerate(known_workspaces):
        anchor, version, rows = workspace.get("anchor"), _version(workspace), workspace.get("rows")
        status, index = "unresolved", None
        candidates = receipts_by_version.get(version, ())
        if not _label(anchor) or version is None or not isinstance(rows, Mapping):
            reason = "malformed_workspace"
        elif anchors[anchor] != 1 or versions[version] != 1:
            reason = "ambiguous_workspace"
        elif not candidates:
            reason = "missing_receipt"
        elif len(candidates) != 1:
            reason = "ambiguous_receipts"
        else:
            candidate_index, receipt = candidates[0]
            if not _well_formed_receipt(receipt):
                reason = "malformed_receipt"
            elif receipt_ids[receipt["action_id"]] != 1:
                reason = "duplicate_action_id"
            elif not _witnessed(receipt["set_fields"], rows):
                reason = "receipt_fields_mismatch"
            else:
                index = candidate_index
                proposed = proposals[anchor]
                if proposed == [index] and anchor not in bad_anchors:
                    status, reason = "retained", "verified"
                else:
                    status = "rebound"
                    if len(proposed) > 1:
                        reason = "duplicate_link"
                    elif anchor in bad_anchors:
                        reason = "malformed_link"
                    elif proposed:
                        reason = "wrong_target"
                    else:
                        reason = "missing_link"
                links.append({"anchor": anchor, "archive_index": index})
        counts[status] += 1
        bindings.append({"workspace_index": position, "anchor": anchor if _label(anchor) else None,
                         "status": status, "reason": reason, "archive_index": index})
    return links, {**counts, "invalid_links": invalid_links, "invalid_receipts": invalid_receipts,
                   "bindings": bindings}
