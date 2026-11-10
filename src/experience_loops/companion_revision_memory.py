"""Version-scoped appraisal notes with whole-page and targeted updates.

References locate actual assistant expressions. Neither those references nor
the automatically derived object/version scopes certify a summary's meaning.
"""

from copy import deepcopy

from .lifespan import _encoded


NOTE_BYTES = 1200
TEXT_BYTES = 240
MAX_NOTES = 4
NOTE_IDS = ("n1", "n2", "n3", "n4")
EMPTY = {"revision": 0, "notes": []}
MODES = ("replace", "patch")


def _integer(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(name + " must be an integer >= " + str(minimum))
    return value


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + " must be nonblank text")
    return value


def validate_history(history):
    if not isinstance(history, list):
        raise ValueError("History must be a list")
    seen = set()
    for event in history:
        if not isinstance(event, dict) or set(event) != {"id", "day", "object_id", "version", "user", "assistant"}:
            raise ValueError("A source event needs its identity, day, object/version and both role texts")
        _text(event["id"], "Event ID")
        _text(event["object_id"], "Object ID")
        _integer(event["day"], "Day")
        _integer(event["version"], "Object version", 1)
        if event["id"] in seen:
            raise ValueError("Source event IDs must be unique")
        seen.add(event["id"])
        if not isinstance(event["user"], str) or event["assistant"] is not None and not isinstance(event["assistant"], str):
            raise ValueError("Role text must be a string; only the assistant may be missing")
    return deepcopy(history)


def _entries(entries, history):
    if not isinstance(entries, list) or len(entries) > MAX_NOTES:
        raise ValueError("Use zero to four note entries")
    events = {event["id"]: event for event in history}
    result, ids = [], set()
    for entry in entries:
        if not isinstance(entry, dict) or set(entry) not in ({"id", "text", "refs"}, {"id", "text", "refs", "about"}):
            raise ValueError("A note needs id, text and refs; optional about must match its sources")
        key = entry["id"]
        if not isinstance(key, str) or key not in NOTE_IDS or key in ids:
            raise ValueError("Note IDs must be distinct n1, n2, n3 or n4")
        ids.add(key)
        text = _text(entry["text"], "Note text")
        if len(text.encode("utf-8")) > TEXT_BYTES:
            raise ValueError("A note text exceeds 240 UTF8 bytes")
        refs = entry["refs"]
        if (not isinstance(refs, list) or not 1 <= len(refs) <= 3
                or any(not isinstance(ref, str) or not ref for ref in refs) or len(set(refs)) != len(refs)):
            raise ValueError("Each note needs one to three distinct source event IDs")
        about = []
        for ref in refs:
            if ref not in events or not events[ref]["assistant"] or not events[ref]["assistant"].strip():
                raise ValueError("A note must cite an available nonempty actual assistant expression")
            source = events[ref]
            scope = {"object_id": source["object_id"], "version": source["version"]}
            if scope not in about:
                about.append(scope)
        if "about" in entry and entry["about"] != about:
            raise ValueError("The supplied object/version scope differs from the actual sources")
        result.append({"id": key, "text": text, "refs": list(refs), "about": about})
    return result


def validate_state(state, history):
    history = validate_history(history)
    if not isinstance(state, dict) or set(state) != {"revision", "notes"}:
        raise ValueError("Note state needs exactly revision and notes")
    _integer(state["revision"], "Memory revision")
    notes = _entries(state["notes"], history)
    if notes != state["notes"]:
        raise ValueError("Saved notes must include their complete canonical scopes")
    if len(_encoded(state).encode("utf-8")) > NOTE_BYTES:
        raise ValueError("The whole note state exceeds 1200 UTF8 bytes")
    return deepcopy(state)


def apply_review(decision, state, history, mode):
    """Apply one complete proposal or retain the entire unchanged old state.

    Whole replacement drops omitted entries; a patch only retires named IDs.
    Existing source records are never invalidated merely by a new version.
    """
    if mode not in MODES:
        raise ValueError("Unknown review mode")
    history = validate_history(history)
    before = validate_state(state, history)
    try:
        if not isinstance(decision, dict):
            raise ValueError("A complete decision is required")
        if decision.get("kind") == "final":
            answer = decision.get("answer")
            if not isinstance(answer, str):
                raise ValueError("Final expression must be text")
            return before, {"kind": "review_final", "answer": answer, "changed": False}, "final"
        expected_tool = "replace_notes" if mode == "replace" else "patch_notes"
        if decision.get("kind") != "tool" or decision.get("tool") != expected_tool:
            raise ValueError("Expected " + expected_tool)
        args = decision.get("arguments")
        fields = {"base_revision", "entries"} if mode == "replace" else {"base_revision", "upsert", "retire"}
        if not isinstance(args, dict) or set(args) != fields:
            raise ValueError("Unexpected memory-edit argument fields")
        _integer(args["base_revision"], "Base revision")
        if args["base_revision"] != before["revision"]:
            raise ValueError("The memory-edit base revision is stale")
        if mode == "replace":
            notes = _entries(args["entries"], history)
        else:
            edits = _entries(args["upsert"], history)
            retire = args["retire"]
            known = {entry["id"] for entry in before["notes"]}
            if (not isinstance(retire, list) or any(not isinstance(key, str) or key not in known for key in retire)
                    or len(set(retire)) != len(retire)):
                raise ValueError("Retire IDs must be distinct existing notes")
            changes = {entry["id"]: entry for entry in edits}
            if set(retire) & changes.keys():
                raise ValueError("A patch cannot both retire and upsert the same note")
            notes = [deepcopy(changes.get(entry["id"], entry)) for entry in before["notes"] if entry["id"] not in retire]
            notes.extend(entry for entry in edits if entry["id"] not in known)
        changed = notes != before["notes"]
        after = validate_state({"revision": before["revision"] + int(changed), "notes": notes}, history)
        prior, current = ({entry["id"]: entry for entry in value} for value in (before["notes"], notes))
        common = set(prior) & set(current)
        event = {"kind": "review_result", "mode": mode, "changed": changed,
                 "before_revision": before["revision"], "after_revision": after["revision"],
                 "added_ids": sorted(set(current) - set(prior)), "retired_ids": sorted(set(prior) - set(current)),
                 "modified_ids": sorted(key for key in common if prior[key] != current[key]),
                 "retained_ids": sorted(key for key in common if prior[key] == current[key]),
                 "reordered": [entry["id"] for entry in before["notes"] if entry["id"] in common]
                              != [entry["id"] for entry in notes if entry["id"] in common]}
        return after, event, "reviewed"
    except ValueError as exc:
        return before, {"kind": "review_rejected", "error": str(exc), "proposal": deepcopy(decision)}, "rejected"


def review_context(history, state, mode):
    if mode not in MODES:
        raise ValueError("Unknown review mode")
    history = validate_history(history)
    state = validate_state(state, history)
    common = (
        "base_revision=memory.revision。条目{id,text,refs}：id为n1到n4，text非空且至多240UTF8字节，"
        "refs为1到3个不同history.id，须有实际assistant原话；about由来源自动生成，可原样携带。"
        "总共至多4条，含来源范围的整个memory至多1200UTF8字节；不截断。"
    )
    description = (
        "参数{base_revision,entries}。entries完整替换整页笔记，未列出的旧条目移出当前笔记。"
        if mode == "replace" else
        "参数{base_revision,upsert,retire}。upsert逐条新增或替换，retire列出要移出的已有id；未提及旧条目保留。"
    )
    return {
        "instructions": (
            "这是后台记忆整理。可保存、更新或放下助手实际表达的评价、疑问与打算，也可直接final保留。"
            "不要求改变喜好；区分作品版本与当时评价。笔记是整理者概括，不是新的感受自述；"
            "不要把用户观点归为助手偏好。来源有效不保证概括正确。"
        ),
        "tools": [{"name": "replace_notes" if mode == "replace" else "patch_notes", "description": description + common}],
        "history": history, "memory": state,
    }
