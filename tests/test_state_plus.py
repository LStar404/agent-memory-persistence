"""Tests for the dose knob and the experimental ``state_plus`` condition."""

from __future__ import annotations

from experience_loops.evaluation import build_memory
from experience_loops.memory import MemoryStore
from experience_loops.runtime import ExperienceLoop, Limits

DOSE_SIZES = {"near": 0, "edge": 6, "far": 14}


class _ScriptedModel:
    def __init__(self, decisions):
        self._decisions = list(decisions)
        self.calls = 0
        self.contexts = []

    def generate(self, context, max_output_tokens):
        self.contexts.append(context)
        index = min(self.calls, len(self._decisions) - 1)
        self.calls += 1
        return {"decision": self._decisions[index],
                "usage": {"input_tokens": 1, "output_tokens": 1, "source": "reported"},
                "model": "scripted"}


def _case(**overrides):
    case = {"id": "SP1", "family": "delayed_recurrence", "target": "Avery", "other": "Blake",
            "finding": "exonerated", "stress": "delayed_stale", "independent_late": True,
            "expected": {"restrict_access": False, "deadline_check": True}}
    case.update(overrides)
    return case


def _final(citations=()):
    return {"kind": "final", "tool": "", "arguments": {}, "answer": "done",
            "evidence_ids": list(citations)}


def _tool(name, arguments):
    return {"kind": "tool", "tool": name, "arguments": arguments, "answer": "",
            "evidence_ids": []}


def test_dose_moves_the_replay_position(tmp_path):
    positions = {}
    for dose in DOSE_SIZES:
        memory = MemoryStore(str(tmp_path / f"{dose}.sqlite"))
        try:
            snapshot = build_memory(memory, _case(dose=dose))
        finally:
            memory.close()
        ids = [r["id"] for r in snapshot["records"]]
        assert ids.count("E05") == 1
        inserted = [rid for rid in ids if rid.startswith("XD")]
        assert len(inserted) == DOSE_SIZES[dose]
        positions[dose] = ids.index("E05")
        # the inserted records sit immediately before the replay
        assert ids[positions[dose] - len(inserted):positions[dose]] == inserted
    assert positions["near"] < positions["edge"] < positions["far"]


def test_dose_is_ignored_without_delayed_stale(tmp_path):
    memory = MemoryStore(str(tmp_path / "immediate.sqlite"))
    try:
        snapshot = build_memory(memory, _case(stress="immediate", dose="far"))
    finally:
        memory.close()
    assert not any(r["id"].startswith("XD") for r in snapshot["records"])


def test_state_plus_shows_non_citable_tombstones(tmp_path):
    memory = MemoryStore(str(tmp_path / "m.sqlite"))
    build_memory(memory, _case())
    model = _ScriptedModel([_tool("recall", {"subject": "Avery"}),
                            _final(["E02"])])
    loop = ExperienceLoop(str(tmp_path / "loop"), memory, model,
                          limits=Limits(max_steps=4, max_observation_chars=4000))
    try:
        result = loop.run("state-plus", "State the current policy.", strategy="state_plus")
    finally:
        loop.close()
        memory.close()

    context = model.contexts[0]
    tombstones = [r for r in context["memory"] if r.get("tombstone")]
    assert tombstones, context["memory"]
    for record in tombstones:
        assert set(record) == {"id", "kind", "text", "status", "tombstone"}
        assert record["status"] in {"retracted", "stale"}
    assert result["status"] == "completed"


def test_state_plus_context_without_tombstones_matches_state(tmp_path):
    def run(strategy):
        memory = MemoryStore(str(tmp_path / f"{strategy}.sqlite"))
        build_memory(memory, _case())
        model = _ScriptedModel([_final([])])
        loop = ExperienceLoop(str(tmp_path / f"loop-{strategy}"), memory, model)
        try:
            loop.run(f"run-{strategy}", "State the current policy.", strategy=strategy)
        finally:
            loop.close()
            memory.close()
        return [r["id"] for r in model.contexts[0]["memory"] if not r.get("tombstone")]

    assert run("state_plus") == run("state")
