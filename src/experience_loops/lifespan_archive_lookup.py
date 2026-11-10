"""Run an optional archive lookup and verify its binding before disclosure."""

from .lifespan import _attempt
from .lifespan_archive_choice_context import ARCHIVE_TOOL


def attempt_archive_action(model_factory, context, out, output_tokens, *, mechanism_only, records, after_recall,
                           verified_origin=None, after_rejection=None):
    """Return the final work decision and the preceding lookup attempts."""
    first, calls, error = _attempt(model_factory, context, out, output_tokens, mechanism_only=mechanism_only)
    decision = first
    requested = bool(records is not None and first and first["kind"] == "tool" and first["tool"] == ARCHIVE_TOOL)
    selected = None
    lookup_attempts = []
    lookup_limit = 2 if verified_origin is not None else 1
    for lookup_index in range(lookup_limit):
        if not requested or not decision or decision["kind"] != "tool" or decision["tool"] != ARCHIVE_TOOL:
            break
        arguments = decision["arguments"]
        record = arguments.get("record")
        if (set(arguments) != {"record"} or not isinstance(record, str)
                or record not in records or decision["evidence_ids"] not in ([], [record])):
            error = "The archive read requires one listed record with no conflicting evidence IDs"
            break
        candidate = records[record]
        if verified_origin is not None and (candidate["file"], candidate["revision"]) != verified_origin:
            lookup_attempts.append({"record": record, "file": candidate["file"], "status": "rejected_binding"})
            error = "The archive record does not match the verified migration origin"
            if lookup_index + 1 == lookup_limit:
                break
            decision, later, error = _attempt(model_factory, after_rejection(record, error), out / "after_rejection",
                                              output_tokens, mechanism_only=mechanism_only)
            calls.extend(later)
            continue
        selected = candidate
        lookup_attempts.append({"record": record, "file": candidate["file"], "status": "retrieved"})
        decision, later, error = _attempt(model_factory, after_recall(selected), out / "after_recall", output_tokens,
                                          mechanism_only=mechanism_only)
        calls.extend(later)
        break

    return {"first_decision": first, "decision": decision, "calls": calls, "error": error, "requested": requested,
            "selected": selected, "lookup_attempts": lookup_attempts}
