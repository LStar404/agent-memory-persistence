"""state_filler: the length/format control for state_evidence.

Every conclusion gets one extra line, exactly as in state_evidence, but the line
carries no evidence content. If state_filler scored like state_evidence, the
gain would come from the extra line rather than from the evidence itself.
"""

from __future__ import annotations

import json

from experience_loops.evaluation import EXPERIMENTAL_STRATEGIES
from experience_loops.memory import MemoryStore
from experience_loops.runtime import ExperienceLoop, FILLER_LINE

TARGET = "alice"


class _ScriptedModel:
    def __init__(self, evidence_ids):
        self.evidence_ids = list(evidence_ids)
        self.contexts = []

    def generate(self, context, max_output_tokens):
        self.contexts.append(json.loads(json.dumps(context)))
        return {"decision": {"kind": "final", "tool": "", "arguments": {},
                             "answer": "done", "evidence_ids": self.evidence_ids},
                "usage": {"input_tokens": 1, "output_tokens": 1, "source": "reported"},
                "model": "scripted"}


def _memory(path):
    memory = MemoryStore(str(path))
    memory.put_evidence("E1", "Day 1: a signed audit certified an unauthorized disclosure.",
                        TARGET, "confidentiality", "audit")
    memory.put_evidence("E2", "Day 2: the delivery system verified a missed deadline.",
                        TARGET, "timeliness", "delivery")
    memory.derive("D1", "The audit supports a confidentiality concern.",
                  TARGET, "confidentiality", [["E1"]])
    memory.derive("D2", "There is a reason for coordination precautions.",
                  TARGET, "coordination", [["D1", "E2"]])
    return memory


def _run(tmp_path, name, strategy, evidence_ids):
    memory = _memory(tmp_path / f"{name}.sqlite")
    model = _ScriptedModel(evidence_ids)
    loop = ExperienceLoop(tmp_path / f"{name}-loop", memory, model)
    try:
        state = loop.run(f"run-{name}", "Summarize the current conclusions.",
                         strategy=strategy)
    finally:
        loop.close()
        memory.close()
    return state, model.contexts


def test_filler_lines_replace_evidence_previews(tmp_path):
    state, contexts = _run(tmp_path, "filler", "state_filler", ["D1"])
    assert state["status"] == "completed"
    for record in contexts[0]["memory"]:
        assert record["support_summary"] == [FILLER_LINE]
        assert "E" not in FILLER_LINE


def test_same_records_as_state(tmp_path):
    _, filler_contexts = _run(tmp_path, "f", "state_filler", ["D1"])
    _, state_contexts = _run(tmp_path, "s", "state", ["D1"])
    assert ([r["id"] for r in filler_contexts[0]["memory"]]
            == [r["id"] for r in state_contexts[0]["memory"]])


def test_evidence_id_still_not_citable(tmp_path):
    state, contexts = _run(tmp_path, "cite", "state_filler", ["E1"])
    assert all(record["kind"] != "evidence" for record in contexts[0]["memory"])
    assert state["status"] == "verification_failed"


def test_registered_as_experimental(tmp_path):
    assert "state_filler" in EXPERIMENTAL_STRATEGIES
