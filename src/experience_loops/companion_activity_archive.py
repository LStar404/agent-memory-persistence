"""Pure typed archive and literal retrieval for dialogue and local activities.

Structure validation does not authenticate a source. The caller must bind the
correct branch's actual records through trusted import and independent audit.
The builder's dialogue-then-activity order describes the known initial source
ordering only. General typed archives may interleave kinds; retrieval and
quotation projection preserve their supplied order and never sort by day.

Stored/returned records stay typed. A temporary role projection is solely for
quotation checks and does not turn a request-free opportunity into a user turn.
No persistence, window management, model call or autonomous scheduler is here.
"""

from copy import deepcopy

from .companion_activity_memory import activity_records, activity_witnesses
from .companion_memory import _history, _nonblank


def _archive(value):
    if not isinstance(value, list):
        raise ValueError("A typed activity archive must be a list")
    result, seen = [], set()
    for item in value:
        if not isinstance(item, dict) or set(item) != {"kind", "event"}:
            raise ValueError("Each typed archive item needs exactly kind and event")
        kind = item["kind"]
        if kind == "dialogue":
            event = _history([item["event"]])[0]
        elif kind == "activity":
            event = activity_records([item["event"]])[0]
        else:
            raise ValueError("An archive kind must be dialogue or activity")
        if event["id"] in seen:
            raise ValueError("Archive IDs must be unique across dialogue and activity records")
        seen.add(event["id"])
        result.append({"kind": kind, "event": deepcopy(event)})
    return result


def build_activity_archive(dialogue, activities):
    """Build the known initial order: supplied dialogue, then actual activities.

    No text, request, kind or missing result is invented. Even identical IDs
    across different kinds are rejected rather than merged or overwritten.
    """
    if not isinstance(dialogue, list):
        raise ValueError("The initial dialogue archive must be a list")
    return _archive(
        [{"kind": "dialogue", "event": event} for event in _history(dialogue)]
        + [{"kind": "activity", "event": event} for event in activity_records(activities)]
    )


def recall_activity_archive(archive, query, limit=2):
    """Return whole typed events using the existing literal OR ranking rule.

    Each distinct whitespace-separated casefolded term scores once if it is a
    substring of the ID or actual role text. Higher scores rank first; equal
    scores prefer later positions in the supplied archive. Kind labels, day
    numbers and the string representation of None are not searchable text.
    """
    records = _archive(archive)
    _nonblank(query, "An archive recall query")
    if type(limit) is not int or limit not in (1, 2):
        raise ValueError("An archive recall limit must be integer 1 or 2")
    terms = set(query.casefold().split())
    matches = []
    for index, item in enumerate(records):
        event = item["event"]
        if item["kind"] == "dialogue":
            user, assistant = event["user"], event["assistant"]
        else:
            user, assistant = event["user_request"], event["body"]
        text = (event["id"] + "\n" + (user or "") + "\n" + (assistant or "")).casefold()
        score = sum(term in text for term in terms)
        if score:
            matches.append((score, index, item))
    matches.sort(key=lambda match: (match[0], match[1]), reverse=True)
    return [deepcopy(item) for _, _, item in matches[:limit]]


def archive_witnesses(archive):
    """Project actual role text in supplied order, retaining no fabricated user.

    Keep the typed archive as the authoritative record. An activity's missing
    request projects to the empty user string, which cannot witness a nonempty
    user quotation. Textual end reasons remain reasons in the typed original.
    """
    result = []
    for item in _archive(archive):
        if item["kind"] == "dialogue":
            result.append(deepcopy(item["event"]))
        else:
            result.extend(activity_witnesses([item["event"]]))
    return result
