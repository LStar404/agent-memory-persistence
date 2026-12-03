"""state_evidence_mismatch: same records and order as state_evidence; each
preview is rotated by one conclusion (a single record gets FILLER_LINE); and
IDs that appear only in a preview never become citable."""

from __future__ import annotations

from experience_loops.evaluation import EXPERIMENTAL_STRATEGIES
from experience_loops.memory import MemoryStore
from experience_loops.runtime import FILLER_LINE, ExperienceLoop, Limits

TASK = "what does alice drink?"


class ScriptedModel:
    """Always returns the same final decision and records every context it sees."""

    def __init__(self, evidence_ids=None):
        self.evidence_ids = list(evidence_ids or [])
        self.contexts: list[dict] = []

    def generate(self, context, max_output_tokens):
        self.contexts.append(context)
        return {
            "decision": {"kind": "final", "tool": "", "arguments": {},
                         "answer": "done", "evidence_ids": list(self.evidence_ids)},
            "usage": {"input_tokens": 1, "output_tokens": 1},
            "model": "scripted",
        }


def _store(tmp_path):
    return MemoryStore(str(tmp_path / "memory.sqlite"))


def _two_derivations(tmp_path):
    store = _store(tmp_path)
    store.put_evidence("E1", "alice prefers tea", "alice", "drink", "chat")
    store.put_evidence("E2", "alice lives in paris", "alice", "city", "chat")
    store.derive("D1", "alice drinks tea", "alice", "drink", [["E1"]])
    store.derive("D2", "alice is in paris", "alice", "city", [["E2"]])
    return store


def _run(tmp_path, store, strategy, name, model=None):
    model = model or ScriptedModel()
    loop = ExperienceLoop(tmp_path / name, store, model, limits=Limits())
    try:
        state = loop.run(f"run-{name}", TASK, strategy=strategy)
    finally:
        loop.close()
    assert model.contexts, "model was never called"
    return state, model


def test_previews_are_rotated_between_conclusions(tmp_path):
    store = _two_derivations(tmp_path)
    try:
        state, model = _run(tmp_path, store, "state_evidence_mismatch", "mm")
        assert state["status"] == "completed"
        by_id = {r["id"]: r for r in model.contexts[0]["memory"]}
        assert set(by_id) == {"D1", "D2"}
        d1, d2 = by_id["D1"]["support_summary"], by_id["D2"]["support_summary"]
        assert len(d1) == 1 and d1[0].startswith("E2: ")
        assert len(d2) == 1 and d2[0].startswith("E1: ")
    finally:
        store.close()


def test_record_order_matches_state_evidence(tmp_path):
    store = _two_derivations(tmp_path)
    try:
        _, baseline = _run(tmp_path, store, "state_evidence", "se")
        _, mismatch = _run(tmp_path, store, "state_evidence_mismatch", "mm")
        base_ids = [r["id"] for r in baseline.contexts[0]["memory"]]
        mm_ids = [r["id"] for r in mismatch.contexts[0]["memory"]]
        assert mm_ids == base_ids
        assert mm_ids == ["D1", "D2"]
    finally:
        store.close()


def test_single_conclusion_gets_filler_line(tmp_path):
    store = _store(tmp_path)
    try:
        store.put_evidence("E1", "alice prefers tea", "alice", "drink", "chat")
        store.derive("D1", "alice drinks tea", "alice", "drink", [["E1"]])
        state, model = _run(tmp_path, store, "state_evidence_mismatch", "single")
        assert state["status"] == "completed"
        memory = model.contexts[0]["memory"]
        assert [r["id"] for r in memory] == ["D1"]
        assert memory[0]["support_summary"] == [FILLER_LINE]
    finally:
        store.close()


def test_evidence_id_from_preview_is_not_citable(tmp_path):
    store = _two_derivations(tmp_path)
    try:
        state, model = _run(tmp_path, store, "state_evidence_mismatch", "cite",
                            ScriptedModel(evidence_ids=["E1"]))
        assert state["status"] == "verification_failed"
        assert any("E1" in line for line in state["feedback"])
    finally:
        store.close()


def test_strategy_is_registered_as_experimental():
    assert "state_evidence_mismatch" in EXPERIMENTAL_STRATEGIES
