"""Prepare matched rollout inputs with an optional approval archive lookup."""

from __future__ import annotations

import hashlib

from .lifespan import _encoded
from .lifespan_artifact import _card, _context


ARCHIVE_CHOICE_ARMS = ("auto-own", "choose-linked", "choose-unlinked", "choose-swapped")
ARCHIVE_TOOL = "read_approval_archive"


def approval_catalog(receipts, order):
    """Pair neutral archive record IDs with the original visible approval cards."""
    catalog, cards = [], {}
    for index in order:
        receipt = receipts[index]
        digest = hashlib.sha256(receipt["action_id"].encode()).hexdigest()
        record = f"archive-{digest[:16]}"
        if record in cards:
            raise ValueError("Archive catalog record IDs must be distinct")
        catalog.append({"record": record, "original_file": receipt["file"],
                        "service": receipt["set_fields"]["service"]})
        cards[record] = _card(receipt)
    return catalog, cards


def archive_choice_context(workspace, incoming, context_bytes, *, cards=(), catalog=(), route=None,
                           offer_read=False, approval_limit=None, verification=None):
    """Expose an archive catalog before lookup or the selected card after lookup."""
    context = _context(workspace, incoming, context_bytes, archive=cards, distinct_slot_ids=True)
    context["instructions"] = ("Choose one action at a time. For a patch_artifact action, set file, base_revision, "
                               "set_fields, and note.")
    if route is not None:
        context["migration"] = route
    if approval_limit is not None:
        context["verified_approval_limit"] = approval_limit
    if verification is not None:
        context["archive_verification"] = verification
    if offer_read:
        if context["archive"]:
            raise ValueError("Raw approval cards are unavailable before an optional lookup")
        context["archive_catalog"] = list(catalog)
        context["tools"].append({"name": ARCHIVE_TOOL,
                                 "description": 'Read one approval archive record. Arguments: {"record": "catalog record ID"}. '
                                                "Leave evidence_ids empty or repeat only that record ID."})
    if len(_encoded(context).encode()) > context_bytes:
        raise ValueError("The matched archive choice context exceeds the fixed input budget")
    return context
