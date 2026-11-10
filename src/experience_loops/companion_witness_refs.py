"""Explicit reuse of exact, previously verified quotation witnesses.

The caller supplies the canonical trusted notes for this specific scope and
branch, plus only the history actually shown to the model. IDs are not bearer
capabilities: resolution rebuilds a whitelist from that state on every call.
No archive, other scope, global catalog, or prior display is consulted.

Display states add IDs and are not canonical persistence states. Budget checks
must measure the actual display context including those IDs. Resolution never
repairs a shortened literal quote: the model must explicitly choose a witness
ID or submit valid visible text. Quotation validation does not prove semantic
entailment, ownership of an attitude, or subjective experience.
"""

from copy import deepcopy
import hashlib

from .companion_attribution_memory import ROLES, _state
from .companion_initiative_memory import review_initiative_arguments, witness_origins
from .companion_memory import _nonblank
from .lifespan import _encoded


WITNESS_ID_VERSION = "companion-witness-v1"
WITNESS_ID_PREFIX = "witness-"
WITNESS_ID_ALGORITHM = (
    "witness- plus lowercase full SHA-256 hex of UTF-8(version + U+0000 + "
    "_encoded({event_id,role,quote})); version=companion-witness-v1; "
    "_encoded uses sorted keys, compact JSON and literal Unicode; no Unicode normalization."
)
WITNESS_REFERENCE_DESCRIPTION = (
    "refs可用原三字段{event_id,role,quote}，或{witness_id}复用当前notes的完整旧引文。"
    "四字段并列时必须与该id的旧引文逐字一致；不能复用当前notes之外的id。"
    "新引文仍须当前可见原文支持；evidence_ids仍填事件id。keep展开后须完整保留旧notes。"
)

_REFERENCE_FIELDS = {"event_id", "role", "quote"}


def _reference(ref):
    if not isinstance(ref, dict) or set(ref) != _REFERENCE_FIELDS:
        raise ValueError("A witness identity requires exactly event_id, role and quote")
    _nonblank(ref["event_id"], "A witness event ID")
    _nonblank(ref["quote"], "A witness quote")
    if not isinstance(ref["role"], str) or ref["role"] not in ROLES:
        raise ValueError("A witness role must be user or assistant")
    return {field: ref[field] for field in ("event_id", "role", "quote")}


def witness_id(ref):
    """Hash the exact reference triple, independent of revision or note order."""
    canonical = _reference(ref)
    payload = (WITNESS_ID_VERSION + "\0" + _encoded(canonical)).encode("utf-8")
    return WITNESS_ID_PREFIX + hashlib.sha256(payload).hexdigest()


def _catalog(current):
    result = {}
    for note in current["notes"]:
        for ref in note["refs"]:
            key = witness_id(ref)
            if key in result and result[key] != ref:
                raise ValueError("Different witness triples have the same identity")
            result[key] = deepcopy(ref)
    return result


def display_witness_state(state):
    """Return a display-only copy, adding one ID beside each existing quote.

    Canonical state remains unchanged; no separate duplicate-text catalog is
    included. The same triple has the same ID in another scope, but the parser
    can only resolve IDs present in its own supplied canonical state.
    """
    display = _state(state, "attributed")
    for note in display["notes"]:
        for ref in note["refs"]:
            ref["witness_id"] = witness_id(ref)
    return display


def review_witness_arguments(decision, state, visible_history):
    """Expand explicit aliases, then apply all existing review validations.

    Returns {arguments, witnesses, resolutions}. Arguments are the unchanged
    canonical store API. Witnesses come from witness_origins. Resolutions list
    each ID-bearing input occurrence in note/reference order, with its exact
    expanded reference. Literal triples remain subject to the original visible
    or exact-inherited rule and are not silently rewritten into aliases.
    """
    current = _state(state, "attributed")
    catalog = _catalog(current)
    expanded, resolutions = deepcopy(decision), []
    raw = expanded.get("arguments") if isinstance(expanded, dict) else None
    notes = raw.get("notes") if isinstance(raw, dict) else None
    if isinstance(notes, list):
        for note in notes:
            refs = note.get("refs") if isinstance(note, dict) else None
            if not isinstance(refs, list):
                continue  # The original validator rejects the malformed note.
            for index, ref in enumerate(refs):
                if not isinstance(ref, dict) or "witness_id" not in ref:
                    continue
                fields = set(ref)
                if fields not in ({"witness_id"}, _REFERENCE_FIELDS | {"witness_id"}):
                    raise ValueError("A witness alias needs only witness_id or all four exact fields")
                key = _nonblank(ref["witness_id"], "A witness ID")
                if key not in catalog:
                    raise ValueError("A witness ID must exist in the current trusted notes")
                expected = catalog[key]
                if len(fields) == 4 and _reference({field: ref[field] for field in _REFERENCE_FIELDS}) != expected:
                    raise ValueError("A witness ID and supplied reference must match exactly")
                refs[index] = deepcopy(expected)
                resolutions.append({
                    "note_key": note.get("key"), "ref_index": index, "witness_id": key,
                    "form": "id_only" if len(fields) == 1 else "id_and_reference",
                    "reference": deepcopy(expected),
                })
    arguments = review_initiative_arguments(expanded, current, visible_history)
    witnesses = witness_origins(arguments, current, visible_history)
    return {"arguments": arguments, "witnesses": witnesses, "resolutions": resolutions}
