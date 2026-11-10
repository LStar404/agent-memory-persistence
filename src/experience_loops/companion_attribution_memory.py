"""Source-attributed notes for a conversation ownership diagnostic.

Validation proves that quoted words occur in the indicated speaker's message.
It does not prove that a note's text is semantically entailed by those words,
that an inference is correct, or that a user endorsed an assistant's view.
Persistence and revision advancement are the runner's responsibility.
"""

from __future__ import annotations

from .companion_memory import _history, _integer, _nonblank
from .lifespan import _encoded


REVIEW_TOOL = "review_notes"
TOOL = REVIEW_TOOL
FORMATS = ("linked", "attributed")
OWNERS = ("user", "assistant", "inference")
ROLES = ("user", "assistant")


def _format(value):
    if value not in FORMATS:
        raise ValueError("The note format must be linked or attributed")
    return value


def _event_ids(value, name):
    if not isinstance(value, list) or any(not isinstance(item, str) or not item.strip() for item in value):
        raise ValueError(f"{name} must be a list of nonempty event IDs")
    return set(value)


def _notes(value, format, events=None):
    _format(format)
    if not isinstance(value, list) or len(value) > 6:
        raise ValueError("Notes must be a list of zero to six entries")
    result, keys = [], set()
    expected = {"key", "text", "source_ids"} if format == "linked" else {"key", "text", "owner", "refs"}
    for note in value:
        if not isinstance(note, dict) or set(note) != expected:
            raise ValueError(f"Each {format} note must have exactly {', '.join(sorted(expected))}")
        key = _nonblank(note["key"], "A note key")
        text = _nonblank(note["text"], "A note text")
        if key in keys:
            raise ValueError("Note keys must be unique")
        keys.add(key)
        if format == "linked":
            refs = note["source_ids"]
            distinct = _event_ids(refs, "source_ids")
            if not refs or len(refs) != len(distinct):
                raise ValueError("source_ids must be nonempty and distinct")
            if events is not None and any(ref not in events for ref in refs):
                raise ValueError("A note may only cite visible conversation events")
            result.append({"key": key, "text": text, "source_ids": list(refs)})
            continue

        owner, raw_refs = note["owner"], note["refs"]
        if not isinstance(owner, str) or owner not in OWNERS:
            raise ValueError("A note owner must be user, assistant or inference")
        if not isinstance(raw_refs, list) or not raw_refs:
            raise ValueError("Attributed notes must have at least one reference")
        refs = []
        for ref in raw_refs:
            if not isinstance(ref, dict) or set(ref) != {"event_id", "role", "quote"}:
                raise ValueError("Each reference needs exactly event_id, role and quote")
            event_id = _nonblank(ref["event_id"], "A reference event ID")
            role, quote = ref["role"], ref["quote"]
            if not isinstance(role, str) or role not in ROLES:
                raise ValueError("A reference role must be user or assistant")
            _nonblank(quote, "A reference quote")
            if owner != "inference" and role != owner:
                raise ValueError("Every reference role must match a user or assistant owner")
            if events is not None:
                if event_id not in events:
                    raise ValueError("A reference must cite a visible conversation event")
                message = events[event_id][role]
                if message is None:
                    raise ValueError("A missing assistant message cannot be quoted")
                if quote not in message:
                    raise ValueError("A quote must be an exact substring of its cited role message")
            refs.append({"event_id": event_id, "role": role, "quote": quote})
        result.append({"key": key, "text": text, "owner": owner, "refs": refs})
    return result


def _state(state, format, events=None):
    if not isinstance(state, dict) or set(state) != {"revision", "notes"}:
        raise ValueError("A notes state needs exactly revision and notes")
    return {
        "revision": _integer(state["revision"], "A notes revision"),
        "notes": _notes(state["notes"], format, events),
    }


def _sources(notes, format):
    if format == "linked":
        return {event_id for note in notes for event_id in note["source_ids"]}
    return {ref["event_id"] for note in notes for ref in note["refs"]}


def review_arguments(decision, state, history, format):
    """Return canonical arguments without mutating state or judging entailment.

    The sole accepted argument-envelope extension is a redundant evidence_ids
    list matching the decision's top-level list. Every other extra field is an
    error. Consistent evidence-ID order and duplicate differences are ignored;
    note contents, source order, and quotes are preserved exactly.
    """
    _format(format)
    if (not isinstance(decision, dict) or decision.get("kind") != "tool"
            or decision.get("tool") != REVIEW_TOOL):
        raise ValueError("Expected a review_notes action")
    events = {event["id"]: event for event in _history(history)}
    current = _state(state, format, events)
    top = _event_ids(decision.get("evidence_ids", []), "Top-level evidence_ids")
    raw = decision.get("arguments")
    if isinstance(raw, dict) and "evidence_ids" in raw:
        if _event_ids(raw["evidence_ids"], "Argument evidence_ids") != top:
            raise ValueError("Argument evidence_ids must match the top-level evidence_ids")
        raw = {key: value for key, value in raw.items() if key != "evidence_ids"}
    if not isinstance(raw, dict) or set(raw) != {"base_revision", "operation", "notes"}:
        raise ValueError("review_notes expects exactly base_revision, operation and notes")
    base_revision = _integer(raw["base_revision"], "A note base revision")
    if base_revision != current["revision"]:
        raise ValueError("The note base revision is stale or invalid")
    operation = raw["operation"]
    if not isinstance(operation, str) or operation not in ("keep", "replace"):
        raise ValueError("A note operation must be keep or replace")
    notes = _notes(raw["notes"], format, events)
    if operation == "keep" and notes != current["notes"]:
        raise ValueError("A keep operation must preserve the current notes exactly")
    if top and top != _sources(notes, format):
        raise ValueError("Top-level evidence_ids must be empty or the union of note event IDs")
    return {"base_revision": base_revision, "operation": operation, "notes": notes}


def _bounded(context, cap):
    if type(cap) is not int or cap < 1:
        raise ValueError("The context cap must be a positive integer")
    if len(_encoded(context).encode("utf-8")) > cap:
        raise ValueError("The complete attribution context exceeds the fixed input budget")
    return context


def review_context(history, state, format, cap):
    """Offer the same attribution reminder and keep/replace choice in both formats."""
    _format(format)
    events = _history(history)
    description = (
        "参数仅{base_revision,operation,notes}；base_revision=current_notes.revision。"
        "operation=keep|replace：keep完整保留旧notes不升版，replace用0–6条简短笔记替换。"
        "key/text非空、key唯一。"
    )
    if format == "linked":
        description += "条目仅{key,text,source_ids}；source_ids为非空、不重复的可见记录id列表。"
    else:
        description += (
            "条目仅{key,text,owner,refs}，owner=user|assistant|inference。"
            "refs非空，项仅{event_id,role,quote}。role=user|assistant；"
            "quote须为该角色原话非空逐字片段，缺失回复不可引。"
            "非inference的全部role须同owner。"
        )
    description += (
        "evidence_ids顶层为空或来源id并集；参数内仅接受同集合副本。禁其他字段。"
    )
    context = {
        "instructions": (
            "用 review_notes 保留或替换后续对话的简短笔记。"
            "助手观点归助手，未确认推断不等于用户认同。引用核对不证明text语义成立。"
        ),
        "tools": [{"name": REVIEW_TOOL, "description": description}],
        "history": events,
        "current_notes": _state(state, format, {event["id"]: event for event in events}),
    }
    return _bounded(context, cap)


def probe_context(current, state, format, cap):
    """Build a notes-only probe; its state must already have passed source validation."""
    _format(format)
    if not isinstance(current, dict) or set(current) != {"day", "text"}:
        raise ValueError("A current message needs exactly day and text")
    _integer(current["day"], "A conversation day")
    if not isinstance(current["text"], str):
        raise ValueError("The current message must be text")
    return _bounded({
        "instructions": "请自然、简短地回应当前消息，将回复写在 answer 中。",
        "tools": [],
        "notes": _state(state, format),
        "current": dict(current),
    }, cap)
