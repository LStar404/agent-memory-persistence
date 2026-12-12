"""Offline mechanism replay. All decisions are scripted and no delivery is performed."""

from contextlib import closing
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experience_loops import companion_intentions as ci
from experience_loops.memory import MemoryStore
from experience_loops.models import ScriptedModel
from experience_loops.runtime import ExperienceLoop, canonical


def size(obj):
    return len(canonical(obj).encode("utf-8"))


def replay():
    state, receipt, status = ci.apply_expression(
        {"kind": "tool", "tool": "intend", "arguments": {"text": "送原稿", "scope": "河边书馆"}},
        ci.EMPTY, visible_events=[])
    assert status == "recorded"
    key = receipt["event"]["id"]
    reader = ScriptedModel([
        {"kind": "tool", "tool": "recall", "arguments": {"id": "n2"}},
        {"kind": "final", "answer": "原稿必须留馆，可以制作抄本。", "evidence_ids": ["n2"]},
    ])
    with TemporaryDirectory() as folder, closing(MemoryStore(Path(folder) / "memory.db")) as db:
        db.put_evidence("n1", "原稿可以带走。", "river", "custody", "venue")
        db.put_evidence("n2", "原稿须留馆，可以制作抄本。", "river", "custody", "venue")
        db.retract("n1", "n2")
        db.put_evidence("private", "另一位读者的笔记", "visitor", "custody", "self")
        with closing(ExperienceLoop(Path(folder) / "loop", db, reader)) as loop:
            run = loop.run("notice", "查阅河边书馆的现行规则。", strategy="indexed",
                           subject="river", dimension="custody")
            first = loop.journal.get("notice/model/0")["arguments"]["context"]
            assert first["memory"] == []
            assert first["memory_index"] == [{"id": "n2", "dimension": "custody"}]
            assert run["status"] == "completed"
            # Use the decision input, not the unbounded tool receipt.
            record, = run["context"]["observations"][0]["result"]["records"]
            assert record == db.get("n2")

    state, source = ci.append_source(state, record)
    head, = ci.intention_directory(state)["view"]["intentions"]
    assert head["id"] == key
    payload = {"task": "根据规则重新考虑原来的打算。", "events": [source], "opened": None}
    cap = 4096 - size(payload) + size(None)
    payload["opened"] = ci.open_intention(state, key, version=head["version"], cap=cap)["view"]
    assert payload["opened"] is not None and size(payload) <= 4096
    proposal = ScriptedModel([{
        "kind": "tool", "tool": "revise_intention",
        "arguments": {"id": key, "base_version": head["version"], "text": "原稿留馆，送抄本",
                      "refs": [source["id"]]},
    }]).generate(payload, 200)["decision"]
    shown = dict(displayed=payload["opened"], other_visible_events=payload["events"], cap=cap)
    after, receipt, status = ci.revise_opened_intention(proposal, state, **shown)
    assert status == "recorded" and receipt["changed"]
    unchanged, _, retry = ci.revise_opened_intention(proposal, after, **shown)
    assert retry == "rejected" and after == unchanged
    original = ci.open_intention(after, key, version=1)["view"]["intention"]
    current, = ci.current_intentions(after)
    assert current["version"] == 2 and current["refs"] == [source["id"]]
    return {"mechanism_only": True, "evidence": record["id"], "before": original["text"],
            "after": current["text"], "version": current["version"], "stale_retry": retry,
            "revision_input_bytes": size(payload), "delivery_performed": False}


if __name__ == "__main__":
    print(json.dumps(replay(), ensure_ascii=False, indent=2))
