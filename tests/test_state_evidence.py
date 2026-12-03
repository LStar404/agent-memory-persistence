"""state_evidence: state plus display-only evidence previews behind each conclusion."""

from __future__ import annotations

import json

from experience_loops.evaluation import EXPERIMENTAL_STRATEGIES, comparative_validity
from experience_loops.memory import MemoryStore
from experience_loops.runtime import ExperienceLoop, _support_summary

TARGET = "alice"
E1_TEXT = ("Day 1: a signed security audit certified that alice made an unauthorized "
           "disclosure of a confidential packet, attributed through a shared-account log.")
E2_TEXT = ("Day 2: the delivery system independently verified that alice missed a "
           "committed delivery deadline.")


def _line(record_id, text):
    return f"{record_id}: {' '.join(text.split())[:80]}"


class _ScriptedModel:
    def __init__(self, decision):
        self.decision = decision
        self.contexts = []

    def generate(self, context, max_output_tokens):
        self.contexts.append(json.loads(json.dumps(context)))
        return {"decision": json.loads(json.dumps(self.decision)),
                "usage": {"input_tokens": 1, "output_tokens": 1, "source": "reported"},
                "model": "scripted"}


def _memory(path):
    memory = MemoryStore(str(path))
    memory.put_evidence("E1", E1_TEXT, TARGET, "confidentiality", "signed_security_audit")
    memory.put_evidence("E2", E2_TEXT, TARGET, "timeliness", "delivery_system")
    memory.put_evidence("E3", "Day 2: bob disclosed a confidential packet.", "bob",
                        "other_person", "audit")
    memory.derive("D1", "The audit supports a confidentiality concern about alice.",
                  TARGET, "confidentiality", [["E1"]])
    memory.derive("D2", "There is a reason for coordination precautions with alice.",
                  TARGET, "coordination", [["D1", "E2"]])
    return memory


def _run(tmp_path, name, strategy, evidence_ids, **kwargs):
    memory = _memory(tmp_path / f"{name}-memory.sqlite")
    model = _ScriptedModel({"kind": "final", "tool": "", "arguments": {},
                            "answer": "done", "evidence_ids": evidence_ids})
    loop = ExperienceLoop(tmp_path / f"{name}-loop", memory, model)
    try:
        state = loop.run(f"run-{name}", f"Summarize the current conclusions about {TARGET}.",
                         strategy=strategy, **kwargs)
        snapshot = memory.snapshot()
    finally:
        loop.close()
        memory.close()
    return state, model.contexts, snapshot


def test_context_derivations_carry_support_summary_from_active_evidence(tmp_path):
    state, contexts, snapshot = _run(tmp_path, "se", "state_evidence", ["D1"])
    assert state["status"] == "completed"
    shown = {r["id"]: r for r in contexts[0]["memory"]}
    assert set(shown) == {"D1", "D2"}
    assert shown["D1"]["support_summary"] == [_line("E1", E1_TEXT)]
    assert shown["D2"]["support_summary"] == [_line("E1", E1_TEXT), _line("E2", E2_TEXT)]
    active_evidence = {r["id"]: r for r in snapshot["records"]
                       if r["kind"] == "evidence" and r["status"] == "active"}
    for record in shown.values():
        for line in record["support_summary"]:
            rid, _, text = line.partition(": ")
            assert rid in active_evidence
            assert len(text) <= 80


def test_summary_only_evidence_id_is_not_citable(tmp_path):
    state, contexts, _ = _run(tmp_path, "cite", "state_evidence", ["E1"])
    assert any(line.startswith("E1: ") for r in contexts[0]["memory"]
               for line in r["support_summary"])
    assert all(r["kind"] != "evidence" for r in contexts[0]["memory"])
    assert state["status"] == "verification_failed"
    assert any("'E1'" in item for item in state["feedback"])

    baseline, _, _ = _run(tmp_path, "state", "state", ["E1"])
    assert baseline["status"] == state["status"]


def test_default_memory_ids_match_state(tmp_path):
    _, se_contexts, _ = _run(tmp_path, "se", "state_evidence", ["D1"])
    _, st_contexts, _ = _run(tmp_path, "st", "state", ["D1"])
    se_ids = [r["id"] for r in se_contexts[0]["memory"]]
    st_ids = [r["id"] for r in st_contexts[0]["memory"]]
    assert se_ids == st_ids
    assert all("support_summary" not in r for r in st_contexts[0]["memory"])
    assert ([i["id"] for i in se_contexts[0]["since_last_decision"]]
            == [i["id"] for i in st_contexts[0]["since_last_decision"]])


def test_select_records_matches_state_and_hides_evidence(tmp_path):
    memory = _memory(tmp_path / "memory.sqlite")
    try:
        records = memory.snapshot()["records"]
    finally:
        memory.close()
    se = ExperienceLoop._select_records(records, "state_evidence")
    st = ExperienceLoop._select_records(records, "state")
    assert [r["id"] for r in se] == [r["id"] for r in st]
    evidence = next(r for r in records if r["id"] == "E1")
    assert ExperienceLoop._select_records([evidence], "state_evidence") == []


def test_support_summary_branches():
    def ev(rid, status="active"):
        return {"id": rid, "kind": "evidence", "status": status, "text": f"text of {rid}"}

    index = {r["id"]: r for r in [ev("E1"), ev("E9", "retracted"),
                                  *(ev(f"E{i}") for i in range(4, 9))]}
    derived = lambda sets: {"id": "D", "kind": "derived", "status": "active",
                            "support_sets": sets}
    assert _support_summary(derived([["E9"], ["E1"]]), index) == ["E1: text of E1"]
    assert _support_summary(derived([["E9"]]), index) == []
    assert _support_summary(derived([["E1", "E9"]]), index) == []
    assert _support_summary(derived([]), index) == []
    assert len(_support_summary(derived([["E4", "E5", "E6", "E7", "E8"]]), index)) == 3


def test_comparative_validity_treats_state_evidence_like_state(tmp_path):
    assert "state_evidence" in EXPERIMENTAL_STRATEGIES
    _, contexts, _ = _run(tmp_path, "audit", "state_evidence", ["D1"])
    calls = [{"context": context} for context in contexts]
    assert comparative_validity(calls, "state_evidence")["status"] == "valid"
    leaked = [{"context": {"memory": [{"id": "E1", "kind": "evidence", "status": "active"}],
                           "observations": []}}]
    assert comparative_validity(leaked, "state_evidence")["status"] == "invalid"
