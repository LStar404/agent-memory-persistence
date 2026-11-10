"""Optional, finite interface normalization for the frozen local activity.

This module does not alter old runs or retry any model call. An adapter receipt
must be persisted alongside the original provider proposal; canonical arguments
must never be presented as an unchanged raw model response.

The caller designates a branch's COMPLETE trusted archive and asserts which
complete host events were actually displayed. Equality against that archive
does not authenticate branch identity by itself: identical common-checkpoint
events are valid in both descendants. Different bodies with the same local ID
are rejected. Resolution uses only displayed events, with no archive fallback.
Archive-wide namespace collisions are checked only to reject ambiguous labels,
never to make an undisplayed event eligible.

Only two equivalents are normalized: exact '[a,b]'/'[b,a]' arrange strings,
and unique visible inner source.id references to their outer host event.id.
No order, text, intention, missing argument, or semantic claim is inferred.
Top-level evidence_ids remain untouched diagnostics.
"""

from copy import deepcopy

from . import companion_intention_activity as activity
from . import companion_intentions as memory


EXPRESSION_TOOLS = ("appraise", "interpret", "intend", "revise_intention")
ORDER_STRINGS = {"[a,b]": ["a", "b"], "[b,a]": ["b", "a"]}


def _displayed(memory_state, visible_events):
    archive = memory.validate_state(memory_state)["events"]
    if not isinstance(visible_events, list):
        raise ValueError("visible_events must be a list of complete displayed host events")
    by_id = {event["id"]: event for event in archive}
    visible = {}
    for event in visible_events:
        event = memory._json(event)
        if not isinstance(event, dict) or not isinstance(event.get("id"), str):
            raise ValueError("A displayed event must have its complete host shape")
        key = event["id"]
        if key in visible:
            raise ValueError("Displayed events must not repeat IDs")
        if key not in by_id or memory._encoded(event) != memory._encoded(by_id[key]):
            raise ValueError("Displayed content differs from this designated branch's complete archive event")
        visible[key] = event
    return archive, visible


def _labels(events):
    labels = {}
    for event in events:
        names = [event["id"]]
        if event["kind"] == "source":
            names.append(event["source"]["id"])
        for name in names:
            labels.setdefault(name, set()).add(event["id"])
    return labels


def normalize_proposal(decision, memory_state, *, visible_events):
    """Return raw/normalized proposals and explicit diagnostics; never mutate.

    ``ready`` means normalization succeeded, not that the original activity's
    structural/state checks will accept the action. ``rejected`` has no usable
    normalized proposal. Stale revisions, text bounds, etc. remain the frozen
    activity/core's responsibility. Invalid trusted state raises ValueError.
    """
    state = memory.validate_state(memory_state)
    raw = memory._json(decision)
    diagnostics = []
    try:
        archive, visible = _displayed(state, visible_events)
        if not isinstance(raw, dict):
            raise ValueError("A proposal must be a JSON object")
        proposal = deepcopy(raw)
        if proposal.get("kind") == "tool":
            tool, args = proposal.get("tool"), proposal.get("arguments")
            if tool == "arrange":
                if not isinstance(args, dict) or set(args) != {"order"}:
                    raise ValueError("arrange requires exactly the order argument")
                order = args["order"]
                if isinstance(order, str) and order in ORDER_STRINGS:
                    args["order"] = list(ORDER_STRINGS[order])
                    diagnostics.append({"field": "arguments.order", "kind": "finite_order_string",
                                        "before": order, "after": list(args["order"])})
                elif not isinstance(order, list) or order not in (["a", "b"], ["b", "a"]):
                    raise ValueError("order must be ['a','b'], ['b','a'], or exact '[a,b]'/'[b,a]'")
            if tool in EXPRESSION_TOOLS:
                if not isinstance(args, dict):
                    raise ValueError("Expression arguments must be a JSON object")
                if "refs" in args:
                    refs = args["refs"]
                    if (not isinstance(refs, list) or any(not isinstance(ref, str) or not ref.strip() for ref in refs)
                            or len(set(refs)) != len(refs)):
                        raise ValueError("refs must be a list of distinct nonblank IDs")
                    all_labels, visible_labels = _labels(archive), _labels(visible.values())
                    resolved = []
                    for index, ref in enumerate(refs):
                        if len(all_labels.get(ref, set())) > 1:
                            raise ValueError("A reference is ambiguous between different outer/inner event identities")
                        matches = visible_labels.get(ref, set())
                        if len(matches) != 1:
                            raise ValueError("A reference does not uniquely locate a complete displayed event")
                        key = next(iter(matches))
                        if key in resolved:
                            raise ValueError("Different reference labels resolve to the same event")
                        resolved.append(key)
                        if key != ref:
                            diagnostics.append({"field": f"arguments.refs[{index}]", "kind": "visible_source_id",
                                                "before": ref, "after": key})
                    args["refs"] = resolved
        return {"status": "ready", "raw_proposal": raw, "normalized_proposal": proposal,
                "normalizations": diagnostics, "error": None}
    except ValueError as exc:
        return {"status": "rejected", "raw_proposal": raw, "normalized_proposal": None,
                "normalizations": [], "error": str(exc)}


def apply_adapted_action(decision, state, *, visible_events):
    """Optional immediate application: same four returns as frozen apply_action.

    Normalization rejection leaves the entire state unchanged, returning a
    diagnostic receipt for the caller's actual-call journal. A ready proposal
    undergoes all original activity checks. Its receipt includes the original
    proposal and every normalization; no model call or retry is made here.
    """
    before = activity.state_copy(state)
    interface = normalize_proposal(decision, before["memory"], visible_events=visible_events)
    if interface["status"] == "rejected":
        return before, {"kind": "interface_rejected", "error": interface["error"],
                        "interface": interface}, None, []
    after, receipt, terminal, required = activity.apply_action(
        interface["normalized_proposal"], before, visible_events=deepcopy(visible_events))
    return after, {**receipt, "interface": interface}, terminal, required


def interface_tools():
    """Five explicit JSON-schema descriptions for future opt-in menus only.

    Other activity tools retain their own descriptions. This function neither
    installs a menu into a runner nor changes the frozen study's instructions.
    """
    refs = {"type": "array", "items": {"type": "string", "minLength": 1}, "uniqueItems": True,
            "description": "可空；仅实际展示完整事件的外层id，或唯一内层source.id。"}
    text = {"type": "string", "minLength": 1, "description": "非空白原文；不代写、不裁剪。"}
    result = [{"name": "arrange", "description": "设置所给顺序；优先使用JSON数组。精确字符串兼容转换会留档。",
               "arguments_schema": {"type": "object", "properties": {"order": {"oneOf": [
                   {"type": "array", "enum": [["a", "b"], ["b", "a"]]},
                   {"type": "string", "enum": ["[a,b]", "[b,a]"]}]}},
                   "required": ["order"], "additionalProperties": False}}]
    for name in EXPRESSION_TOOLS:
        properties = {"text": deepcopy(text), "refs": deepcopy(refs)}
        required = ["text"]
        if name in ("intend", "revise_intention"):
            properties.update(scope={"type": "string"}, reason={"type": "string"})
        if name == "revise_intention":
            properties.update(id={"type": "string", "minLength": 1},
                              base_version={"type": "integer", "minimum": 1},
                              status={"type": "string", "enum": ["active", "paused", "dropped"]})
            required = ["id", "base_version"]
        schema = {"type": "object", "properties": properties, "required": required, "additionalProperties": False}
        if name == "revise_intention":
            schema["anyOf"] = [{"required": [key]} for key in ("text", "scope", "status")]
        result.append({"name": name, "description": "可选表达；arguments.refs是唯一语义引用，顶部evidence_ids仅诊断。",
                       "arguments_schema": schema})
    return deepcopy(result)
