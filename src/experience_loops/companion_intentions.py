"""Pure, append-only expression and intention records; no personality inference.

The host adds complete source objects with ``append_source`` and passes the
complete host events actually displayed to ``apply_expression``. The module
checks exact equality against that branch's archive; it cannot itself observe
the screen/request, authenticate imported history, or certify semantic truth.
Current expression is itself a source: refs and reasons may be empty.

Only ``intend`` creates an intention. ``appraise`` and ``interpret`` never do,
regardless of their wording. ``revise_intention`` explicitly changes/reaffirms
text, scope or status (active/paused/dropped). Restoring active is an explicit
revision. No completed/fulfilled state is provided: observed consequences
belong in separate actual source events, not a self-report of success.

IDs and sequences are host-generated and local to this archive. The complete
prefix must be retained. Every accepted revision receives a new version, even
an unchanged reaffirmation; the receipt distinguishes changed content/state.
No text is summarized or truncated and there is no implicit time passage.
The caller owns UTF-8 exposure limits, durable transactions and raw call logs.

Both views contain exactly the same complete events, once each, under the same
key. Only order changes. This matches information fields, not psychological
salience, retrieval effort, or a subjective self. Validation/replay alone is
not cryptographic provenance; validate_extension checks a trusted old prefix.
"""

from copy import deepcopy
import json
import math


EMPTY = {"events": []}
STATUSES = ("active", "paused", "dropped")
MODES = ("chronological", "linked")
TOOLS = (
    {"name": "appraise", "description": "可选记录评价。参数{text,refs?}；refs可空。"},
    {"name": "interpret", "description": "可选记录解释或想象。参数{text,refs?}；不自动成为意向。"},
    {"name": "intend", "description": "可选新建意向。参数{text,scope?,reason?,refs?}；理由与refs可空。"},
    {"name": "revise_intention", "description": (
        "可选修订已有意向。参数{id,base_version,text?,scope?,status?,reason?,refs?}；"
        "至少给text、scope或status之一。status为active、paused或dropped；active可恢复。"
        "refs仅引用实际展示的完整事件；顶部evidence_ids只作诊断。")},
)


def _json(value):
    """Require actual JSON values; do not coerce tuples, keys, NaN or text."""
    def visit(item):
        if item is None or type(item) in (bool, int):
            return
        if type(item) is float and math.isfinite(item):
            return
        if isinstance(item, str):
            try:
                item.encode("utf-8")
            except UnicodeError as exc:
                raise ValueError("Text must be valid UTF-8") from exc
            return
        if isinstance(item, list):
            for child in item:
                visit(child)
            return
        if isinstance(item, dict) and all(isinstance(key, str) for key in item):
            for key, child in item.items():
                visit(key)
                visit(child)
            return
        raise ValueError("Records must contain only complete JSON values")
    visit(value)
    return deepcopy(value)


def _encoded(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _text(value, name, *, empty=False):
    if not isinstance(value, str) or not empty and not value.strip():
        raise ValueError(name + " must be " + ("text" if empty else "nonblank text"))
    _json(value)
    return value


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(name + " must be an integer >= " + str(minimum))
    return value


def _identity(sequence):
    return {"id": "event-" + str(sequence + 1).zfill(6), "sequence": sequence}


def _refs(value):
    if not isinstance(value, list):
        raise ValueError("refs must be a list of distinct displayed event IDs")
    result = [_text(ref, "Reference ID") for ref in value]
    if len(result) != len(set(result)):
        raise ValueError("refs must not repeat event IDs")
    return result


def _source(source):
    source = _json(source)
    if not isinstance(source, dict) or "id" not in source:
        raise ValueError("A complete source object requires its original id")
    _text(source["id"], "Original source ID")
    return source


def _current(events):
    current = {}
    for event in events:
        if event["kind"] != "intention":
            continue
        args, key = event["arguments"], event["intention_id"]
        if event["operation"] == "intend":
            item = {"id": key, "text": args["text"], "scope": args.get("scope", ""),
                    "status": "active", "text_event_id": event["id"],
                    "scope_event_id": event["id"] if "scope" in args else None,
                    "status_event_id": event["id"]}
        else:
            item = deepcopy(current[key])
            for field in ("text", "scope", "status"):
                if field in args:
                    item[field] = args[field]
                    item[field + "_event_id"] = event["id"]
        item.update(version=event["version"], latest_event_id=event["id"],
                    reason=args.get("reason", ""), refs=deepcopy(args.get("refs", [])))
        current[key] = item
    return current


def _make_expression(events, decision, shown_ids):
    if not isinstance(decision, dict) or decision.get("kind") != "tool":
        raise ValueError("Expected an explicit expression tool action")
    operation, args = decision.get("tool"), decision.get("arguments")
    if not isinstance(args, dict):
        raise ValueError("Expression arguments must be an object")
    fields = set(args)
    if operation in ("appraise", "interpret"):
        required, optional = {"text"}, {"refs"}
    elif operation == "intend":
        required, optional = {"text"}, {"scope", "reason", "refs"}
    elif operation == "revise_intention":
        required, optional = {"id", "base_version"}, {"text", "scope", "status", "reason", "refs"}
        if not fields & {"text", "scope", "status"}:
            raise ValueError("A revision must explicitly supply text, scope or status")
    else:
        raise ValueError("Unknown expression tool")
    if not required <= fields or not fields <= required | optional:
        raise ValueError("Unexpected or missing expression argument fields")
    args = _json(args)
    if "text" in args:
        _text(args["text"], "Expression text")
    for field in ("scope", "reason"):
        if field in args:
            _text(args[field], field, empty=True)
    refs = _refs(args.get("refs", []))
    known = {event["id"] for event in events}
    shown_ids = _refs(shown_ids)
    if not set(shown_ids) <= known or not set(refs) <= set(shown_ids):
        raise ValueError("References must locate complete events actually displayed from this archive")
    event = {**_identity(len(events)), "kind": {"appraise": "appraisal", "interpret": "interpretation"}.get(operation, "intention"),
             "arguments": args, "shown_ids": list(shown_ids),
             "diagnostics": {"evidence_ids": _json(decision.get("evidence_ids", []))}}
    if operation in ("intend", "revise_intention"):
        previous = None
        if operation == "revise_intention":
            key = _text(args["id"], "Intention ID")
            version = _integer(args["base_version"], "Base version", 1)
            previous = _current(events).get(key)
            if previous is None:
                raise ValueError("Only an existing intention can be revised")
            if version != previous["version"]:
                raise ValueError("The intention base version is stale")
            if "status" in args and args["status"] not in STATUSES:
                raise ValueError("Status must be active, paused or dropped")
        event.update(operation=operation,
                     intention_id=previous["id"] if previous else event["id"],
                     version=previous["version"] + 1 if previous else 1,
                     previous_id=previous["latest_event_id"] if previous else None)
    return event


def validate_state(state):
    """Validate a complete host sequence and replay every intention version.

    shown_ids records the host's exposure assertion, not independent proof of
    it. Use a trusted previous state/actual input log to verify imported data.
    """
    state = _json(state)
    if not isinstance(state, dict) or set(state) != {"events"} or not isinstance(state["events"], list):
        raise ValueError("State must contain exactly the complete events list")
    prefix, original_ids = [], set()
    for event in state["events"]:
        if not isinstance(event, dict):
            raise ValueError("Every archive event must be an object")
        _integer(event.get("sequence"), "Event sequence")
        if event.get("id") != _identity(len(prefix))["id"] or event["sequence"] != len(prefix):
            raise ValueError("Host event IDs and sequences must form the unchanged complete prefix")
        if event.get("kind") == "source":
            if set(event) != {"id", "sequence", "kind", "source"}:
                raise ValueError("A source event must retain its complete source object")
            source = _source(event["source"])
            if source["id"] in original_ids:
                raise ValueError("Original source IDs must be unique within this archive")
            original_ids.add(source["id"])
        elif event.get("kind") in ("appraisal", "interpretation", "intention"):
            if not isinstance(event.get("diagnostics"), dict) or set(event["diagnostics"]) != {"evidence_ids"}:
                raise ValueError("Expression diagnostics must retain evidence_ids separately")
            operation = {"appraisal": "appraise", "interpretation": "interpret"}.get(event["kind"], event.get("operation"))
            expected = _make_expression(prefix, {"kind": "tool", "tool": operation,
                "arguments": event.get("arguments"), "evidence_ids": event["diagnostics"]["evidence_ids"]}, event.get("shown_ids"))
            if _encoded(event) != _encoded(expected):
                raise ValueError("Stored expression fields, intention identity or version edge differ from replay")
        else:
            raise ValueError("Unknown archive event kind")
        prefix.append(deepcopy(event))
    return {"events": prefix}


def validate_extension(before, after):
    """Check append-only preservation against a trusted previous full state."""
    before, after = validate_state(before), validate_state(after)
    if len(after["events"]) < len(before["events"]) or _encoded(after["events"][:len(before["events"])]) != _encoded(before["events"]):
        raise ValueError("An extension cannot remove or rewrite any prior event")
    return after


def append_source(state, source):
    """Host-only: preserve one complete actual object, without inventing roles.

    The original object's fields and id remain under source. References use
    the returned host event id. Completeness/authenticity of that supplied
    object is the caller's responsibility, not inferred from its arbitrary
    application-specific schema.
    """
    before = validate_state(state)
    event = {**_identity(len(before["events"])), "kind": "source", "source": _source(source)}
    after = validate_extension(before, {"events": before["events"] + [event]})
    return after, deepcopy(event)


def apply_expression(decision, state, *, visible_events):
    """Return (state, receipt, recorded/rejected); rejection installs nothing.

    Only arguments.refs are semantic references. Top-level evidence_ids are
    preserved as raw JSON diagnostics even when unknown, duplicated, or not a
    list. They never create references or block an otherwise valid action.
    """
    before = validate_state(state)
    try:
        if not isinstance(visible_events, list):
            raise ValueError("visible_events must contain complete displayed host events")
        by_id = {event["id"]: event for event in before["events"]}
        shown = []
        for visible in visible_events:
            if not isinstance(visible, dict) or not isinstance(visible.get("id"), str):
                raise ValueError("A displayed event must be complete")
            if visible["id"] not in by_id or _encoded(_json(visible)) != _encoded(by_id[visible["id"]]):
                raise ValueError("Displayed events must exactly match their complete archived content")
            shown.append(visible["id"])
        event = _make_expression(before["events"], decision, shown)
        after = validate_extension(before, {"events": before["events"] + [event]})
        changed = None
        if event["kind"] == "intention":
            prior = _current(before["events"]).get(event["intention_id"])
            current = _current(after["events"])[event["intention_id"]]
            changed = prior is None or any(prior[key] != current[key] for key in ("text", "scope", "status"))
        return after, {"kind": "expression_recorded", "event": deepcopy(event), "changed": changed}, "recorded"
    except ValueError as exc:
        return before, {"kind": "expression_rejected", "error": str(exc), "proposal": deepcopy(decision)}, "rejected"


def current_intentions(state):
    """Derived latest versions, including inactive ones, in creation order.

    Carried text/scope/status retain their actual originating event IDs. reason
    and refs belong to the latest explicit revision, with empty defaults; an
    old justification is not silently asserted again as a present reason.
    """
    state = validate_state(state)
    return deepcopy(list(_current(state["events"]).values()))


def _bounded_view(view, cap):
    size = len(_encoded(view).encode("utf-8"))
    if size > cap:
        return {"view": None, "bytes": size, "error": "input_budget_exceeded"}
    return {"view": view, "bytes": size, "error": None}


def intention_directory(state, *, cap=4096, limit=6):
    """List latest revisions first, including paused and dropped intentions.

    Only view goes into the request. The host reserves room for the surrounding
    request before setting cap and checks the complete serialized input.
    """
    _integer(cap, "Byte cap")
    _integer(limit, "Entry limit")
    events = validate_state(state)["events"]
    heads = _current(events)
    entries = []
    view = {"intentions": entries, "omitted": len(heads)}
    for event in reversed(events):
        if len(entries) == limit:
            break
        head = heads.pop(event.get("intention_id"), None)
        if head is None:
            continue
        entries.append({k: head[k] for k in ("id", "version", "status")})
        view["omitted"] -= 1
        if _bounded_view(view, cap)["error"]:
            entries.pop()
            view["omitted"] += 1
            break
    return _bounded_view(view, cap)


def _intention_view(events, key, version):
    revisions = [e for e in events if e["kind"] == "intention" and e["intention_id"] == key
                 and (version is None or e["version"] <= version)]
    if not revisions or (version is not None and revisions[-1]["version"] != version):
        return None
    item = _current(revisions)[key]
    origins = {item[k] for k in ("text_event_id", "scope_event_id", "status_event_id", "latest_event_id")}
    return {"intention": item, "events": [e for e in revisions if e["id"] in origins]}


def open_intention(state, intention_id, *, version=None, cap=4096):
    """Open exactly one version and its complete field origins, or show nothing.

    Omit version for the current head. References inside events remain pointers.
    On overflow bytes is the cost of the whole refused view.
    """
    _text(intention_id, "Intention ID")
    if version is not None:
        _integer(version, "Version", 1)
    _integer(cap, "Byte cap")
    view = _intention_view(validate_state(state)["events"], intention_id, version)
    if view is None:
        return {"view": None, "bytes": 0, "error": "not_found"}
    return _bounded_view(view, cap)


def revise_opened_intention(decision, state, *, displayed, cap=4096, other_visible_events=None):
    """Optional stricter revision path using the host's actual displayed view.

    The host must supply the view from the decision input, never model claims.
    Matching the archive alone cannot prove that the model received the view.
    Additional complete events (e.g. a new notice) must come from the same input.
    The host reserves space for them before passing the remaining view cap.
    """
    _integer(cap, "Byte cap")
    before = validate_state(state)
    try:
        if (not isinstance(decision, dict) or decision.get("kind") != "tool"
                or decision.get("tool") != "revise_intention"
                or not isinstance(decision.get("arguments"), dict)):
            raise ValueError("Expected an explicit intention revision")
        if other_visible_events is not None and not isinstance(other_visible_events, list):
            raise ValueError("Additional displayed events must be a list")
        args = decision["arguments"]
        key = _text(args.get("id"), "Intention ID")
        base = _integer(args.get("base_version"), "Base version", 1)
        view = _intention_view(before["events"], key, None)
        if view is None or view["intention"]["version"] != base:
            raise ValueError("Unknown intention or stale base version")
        if _bounded_view(view, cap)["error"] or _encoded(_json(displayed)) != _encoded(view):
            raise ValueError("Expected the complete displayed current intention and its field origins")
    except ValueError as exc:
        return before, {"kind": "expression_rejected", "error": str(exc), "proposal": deepcopy(decision)}, "rejected"
    return apply_expression(decision, before,
                            visible_events=displayed["events"] + (other_visible_events or []))


def project_view(state, mode="chronological"):
    """Same whole event set/fields, once each; linked order adds no assertions."""
    state = validate_state(state)
    if mode not in MODES:
        raise ValueError("View mode must be chronological or linked")
    if mode == "chronological":
        return state
    events = {event["id"]: event for event in state["events"]}
    current = list(_current(state["events"]).values())
    current.sort(key=lambda item: (item["status"] != "active", -events[item["latest_event_id"]]["sequence"]))
    result, seen = [], set()

    def emit(key):
        pending = [key]
        while pending:
            key = pending.pop()
            if key in seen:
                continue
            seen.add(key)
            event = events[key]
            result.append(deepcopy(event))
            links = ([event["previous_id"]] if event.get("previous_id") is not None else [])
            links += event.get("arguments", {}).get("refs", [])
            pending.extend(reversed(links))

    for item in current:
        emit(item["latest_event_id"])
    for event in state["events"]:
        emit(event["id"])
    return {"events": result}


def view_comparison(state):
    """Report literal information/byte equality separately from order changes."""
    views = {mode: project_view(state, mode) for mode in MODES}
    maps = [{event["id"]: _encoded(event) for event in views[mode]["events"]} for mode in MODES]
    return {"same_event_fields": maps[0] == maps[1],
            "each_event_once": all(len(mapping) == len(views[mode]["events"]) for mapping, mode in zip(maps, MODES)),
            "event_count": len(maps[0]), "order_equal": views["chronological"] == views["linked"],
            "utf8_bytes": {mode: len(_encoded(view).encode("utf-8")) for mode, view in views.items()},
            "scope": "Equal complete event fields; ordering/organization remains an intervention, not evidence of subjective identity."}
