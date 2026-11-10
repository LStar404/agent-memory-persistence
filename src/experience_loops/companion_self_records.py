"""Voluntary current self-reports and their pure typed archive projections.

``remember_self`` authors a new report; it need not quote an earlier assistant
utterance, assert an emotion, or certify a fact about the outside world. The
host supplies identity, day and sequence. Text and references are never silently
rewritten. Record creation checks structure and visible provenance, not meaning,
truth, entailment, subjective experience, or whether an intention is fulfilled.

The one authoritative reference field is ``arguments.refs`` (optional, defaults
to []). These are actual visible event IDs, not quotation-witness IDs. A common
decision envelope may leave ``evidence_ids`` empty, or repeat the same set; it
never supplies additional references and is not required to repeat them.

All helpers are pure. The caller owns persistence, trusted branch import and the
actual display boundary. Archive order is supplied order, never sorted by day
or sequence. The latest self-report is the last such item in that order; earlier
reports remain intact. Sequence values are retained host metadata and must be
distinct within the self-report archive. No record is a valid voluntary outcome.
"""

from copy import deepcopy

from .companion_activity_memory import activity_records, activity_witnesses
from .companion_memory import _history, _integer, _nonblank
from .lifespan import _encoded


SELF_RECORD_TOOL = "remember_self"
SELF_RECORD_TEXT_BYTES = 384
SELF_RECORD_EVENT_BYTES = 512
SELF_RECORD_DESCRIPTION = (
    "可选：留下此刻自己写的评价、兴趣、意向或改变；不要求情绪标签或过去自述。"
    "参数{text:非空文字,refs?:最多2个当前可见事件id}。text至多384个UTF-8字节，"
    "完整记录至多512字节。refs可省略；evidence_ids留空或等于refs，勿填引文witness_id。"
    "这保存当前表达，不认证外部事实。也可以不记录。"
)

_FIELDS = {"id", "day", "sequence", "text", "refs"}


def _refs(value, name="Self-report refs"):
    if not isinstance(value, list) or len(value) > 2:
        raise ValueError(f"{name} must be a list of at most two event IDs")
    result = [_nonblank(ref, f"{name} event ID") for ref in value]
    if len(result) != len(set(result)):
        raise ValueError(f"{name} must contain distinct event IDs")
    return list(result)


def _arguments(value, available_ids=None):
    if not isinstance(value, dict) or set(value) not in ({"text"}, {"text", "refs"}):
        raise ValueError("remember_self expects exactly text and optional refs")
    text = _nonblank(value["text"], "A current self-report")
    if len(text.encode("utf-8")) > SELF_RECORD_TEXT_BYTES:
        raise ValueError("A self-report text exceeds its UTF-8 byte bound")
    refs = _refs(value.get("refs", []))
    if available_ids is not None and any(ref not in available_ids for ref in refs):
        raise ValueError("A self-report may only reference currently visible event IDs")
    return {"text": text, "refs": refs}


def self_records(value):
    """Validate complete reports, returning independent copies in supplied order.

    This structural validator permits refs whose sources are not in this list,
    as a source can be a dialogue/activity or absent from a retrieved slice.
    Creation additionally checks the actual visible source boundary.
    """
    if not isinstance(value, list):
        raise ValueError("Self-report records must be a list")
    result, seen_ids, seen_sequences = [], set(), set()
    for item in value:
        if not isinstance(item, dict) or set(item) != _FIELDS:
            raise ValueError("Each self-report needs exactly id, day, sequence, text and refs")
        event_id = _nonblank(item["id"], "A self-report ID")
        day = _integer(item["day"], "A self-report day")
        sequence = _integer(item["sequence"], "A self-report sequence")
        args = _arguments({"text": item["text"], "refs": item["refs"]})
        if event_id in seen_ids:
            raise ValueError("Self-report IDs must be unique")
        if sequence in seen_sequences:
            raise ValueError("Self-report sequences must be unique")
        event = {"id": event_id, "day": day, "sequence": sequence, **args}
        if len(_encoded(event).encode("utf-8")) > SELF_RECORD_EVENT_BYTES:
            raise ValueError("A complete self-report event exceeds its UTF-8 byte bound")
        seen_ids.add(event_id)
        seen_sequences.add(sequence)
        result.append(deepcopy(event))
    return result


def validate_self_archive(value):
    """Copy a typed dialogue/activity/self_record archive without reordering.

    Each kind requires its own complete event shape. IDs are unique across all
    kinds; self-report sequences are unique among self-report events. Slices
    need not include the sources of a self-report's refs. This does not certify
    that the records really came from this branch or were shown to the model.
    """
    if not isinstance(value, list):
        raise ValueError("A typed self-report archive must be a list")
    result, seen_ids, seen_sequences = [], set(), set()
    for item in value:
        if not isinstance(item, dict) or set(item) != {"kind", "event"}:
            raise ValueError("Each typed archive item needs exactly kind and event")
        kind = item["kind"]
        if kind == "dialogue":
            event = _history([item["event"]])[0]
        elif kind == "activity":
            event = activity_records([item["event"]])[0]
        elif kind == "self_record":
            event = self_records([item["event"]])[0]
            if event["sequence"] in seen_sequences:
                raise ValueError("Self-report sequences must be unique")
            seen_sequences.add(event["sequence"])
        else:
            raise ValueError("An archive kind must be dialogue, activity or self_record")
        if event["id"] in seen_ids:
            raise ValueError("Archive IDs must be unique across all event kinds")
        seen_ids.add(event["id"])
        result.append({"kind": kind, "event": deepcopy(event)})
    return result


def build_self_archive(dialogue, activities, records=None):
    """Build the initial supplied dialogue, then activities, then self-reports.

    Use validate_self_archive for an already interleaved chronological archive.
    ``records=None`` means no reports; missing activity results remain None.
    """
    if not isinstance(dialogue, list):
        raise ValueError("The initial dialogue archive must be a list")
    return validate_self_archive(
        [{"kind": "dialogue", "event": event} for event in _history(dialogue)]
        + [{"kind": "activity", "event": event} for event in activity_records(activities)]
        + [{"kind": "self_record", "event": event}
           for event in self_records([] if records is None else records)]
    )


def remember_self_arguments(decision, visible_archive):
    """Validate a new report using only the typed events actually displayed.

    ``arguments.refs`` is authoritative. Empty top-level evidence_ids is valid;
    a nonempty list must repeat exactly those IDs, without duplicates. No source
    quote is required, and no content-level appraisal judgment is made here.
    """
    if (not isinstance(decision, dict) or decision.get("kind") != "tool"
            or decision.get("tool") != SELF_RECORD_TOOL):
        raise ValueError("Expected a remember_self action")
    visible = validate_self_archive(visible_archive)
    args = _arguments(decision.get("arguments"), {item["event"]["id"] for item in visible})
    top = _refs(decision.get("evidence_ids", []), "Top-level evidence_ids")
    if top and set(top) != set(args["refs"]):
        raise ValueError("Top-level evidence_ids must be empty or repeat the self-report refs")
    return deepcopy(args)


def append_self_record(archive, *, event_id, day, sequence, arguments, visible_archive):
    """Return an append-only copy with one host-identified, newly authored event.

    Every supplied visible item must equal the archived item with that ID and
    kind. A source cannot be replaced with altered text or a cross-kind alias.
    References must be currently visible, even if an older archive has them.
    This append boundary requires the complete self-report prefix: existing
    sequences must be 0..n-1 in supplied order, and the new sequence must be n.
    Read/validate helpers also accept slices and never impose that prefix rule.
    Reusing an ID is rejected, including identical text. The caller handles
    durable idempotency and verifies actual display history.
    """
    records = validate_self_archive(archive)
    visible = validate_self_archive(visible_archive)
    by_id = {item["event"]["id"]: item for item in records}
    if any(by_id.get(item["event"]["id"]) != item for item in visible):
        raise ValueError("Visible events must exactly match their archived kind and content")
    sequences = [item["event"]["sequence"] for item in records if item["kind"] == "self_record"]
    if sequences != list(range(len(sequences))):
        raise ValueError("Appending requires the complete ordered self-report sequence prefix")
    _integer(sequence, "A self-report sequence")
    if sequence != len(sequences):
        raise ValueError("A new self-report sequence must immediately follow the existing prefix")
    args = _arguments(arguments, {item["event"]["id"] for item in visible})
    event = self_records([{"id": event_id, "day": day, "sequence": sequence, **args}])[0]
    return validate_self_archive(records + [{"kind": "self_record", "event": event}])


def current_self_record(archive):
    """Project the latest supplied report, or None, without deleting old events.

    The returned complete record includes its archive ID, allowing compact
    current state to point to the exact immutable event rather than revise it.
    """
    records = validate_self_archive(archive)
    for item in reversed(records):
        if item["kind"] == "self_record":
            return deepcopy(item["event"])
    return None


def recall_self_archive(archive, query, limit=2):
    """Retrieve whole typed events by literal OR score, then supplied recency.

    Each distinct casefolded query term scores once as a substring of the ID or
    actual role/report text. Kinds, refs, dates, sequence and None are not text.
    """
    records = validate_self_archive(archive)
    _nonblank(query, "An archive recall query")
    if type(limit) is not int or limit not in (1, 2):
        raise ValueError("An archive recall limit must be integer 1 or 2")
    terms = set(query.casefold().split())
    matches = []
    for index, item in enumerate(records):
        event = item["event"]
        if item["kind"] == "dialogue":
            user, assistant = event["user"], event["assistant"]
        elif item["kind"] == "activity":
            user, assistant = event["user_request"], event["body"]
        else:
            user, assistant = "", event["text"]
        text = (event["id"] + "\n" + (user or "") + "\n" + (assistant or "")).casefold()
        score = sum(term in text for term in terms)
        if score:
            matches.append((score, index, item))
    matches.sort(key=lambda match: (match[0], match[1]), reverse=True)
    return [deepcopy(item) for _, _, item in matches[:limit]]


def archive_witnesses(archive):
    """Temporarily project actual role text for quotation validation only.

    Self-reports have assistant text and an empty user string, never a fabricated
    user turn. Activity no-request/missing distinctions remain in typed originals.
    This projection does not treat a self-report's optional refs as quotations.
    """
    result = []
    for item in validate_self_archive(archive):
        event = item["event"]
        if item["kind"] == "dialogue":
            result.append(deepcopy(event))
        elif item["kind"] == "activity":
            result.extend(activity_witnesses([event]))
        else:
            result.append({"id": event["id"], "day": event["day"],
                           "user": "", "assistant": event["text"]})
    return result
