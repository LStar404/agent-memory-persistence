"""Regression tests for citations after an oversized tool observation.

A truncated observation is still something the model was shown: the runtime has
to keep the record IDs it contained citable, while still rejecting IDs that never
appeared. Before the fix, the result string replaced the structured result and
every recall citation was rejected.
"""

from __future__ import annotations

from experience_loops.memory import MemoryStore
from experience_loops.runtime import ExperienceLoop, Limits, ToolSpec, _result_record_ids

RECORDS = [f"ev-{index:03d}" for index in range(1, 6)]


class _ScriptedModel:
    """Returns the queued decisions in order, repeating the last one."""

    def __init__(self, decisions):
        self._decisions = list(decisions)
        self.calls = 0

    def generate(self, context, max_output_tokens):
        index = min(self.calls, len(self._decisions) - 1)
        self.calls += 1
        return {
            "decision": self._decisions[index],
            "usage": {"input_tokens": 1, "output_tokens": 1, "source": "reported"},
            "model": "scripted",
        }


def _tool(name, arguments, evidence_ids=()):
    return {
        "kind": "tool",
        "tool": name,
        "arguments": arguments,
        "answer": "",
        "evidence_ids": list(evidence_ids),
    }


def _final(evidence_ids, answer="done"):
    return {
        "kind": "final",
        "tool": "",
        "arguments": {},
        "answer": answer,
        "evidence_ids": list(evidence_ids),
    }


def _memory(tmp_path):
    memory = MemoryStore(str(tmp_path / "memory.sqlite"))
    for record_id in RECORDS:
        memory.put_evidence(
            record_id,
            f"evidence text for {record_id} " + "padding " * 12,
            "Lin",
            "confidentiality",
            "audit",
        )
    return memory


def _loop(tmp_path, decisions, tools=()):
    memory = _memory(tmp_path)
    loop = ExperienceLoop(
        str(tmp_path / "loop"),
        memory,
        _ScriptedModel(decisions),
        tools=list(tools),
        limits=Limits(max_observation_chars=1200),
    )
    return loop, memory


def test_truncated_recall_ids_stay_citable(tmp_path):
    loop, memory = _loop(
        tmp_path, [_tool("recall", {}), _final(["ev-001"])]
    )
    try:
        result = loop.run("truncated-cite", "State the collaboration policy.", strategy="state")
    finally:
        loop.close()
        memory.close()

    observations = result["observations"]
    assert observations and observations[0]["tool"] == "recall"
    assert observations[0]["truncated"] is True
    assert isinstance(observations[0]["result"], str)
    assert "ev-001" in observations[0]["result_ids"]
    assert result["status"] == "completed"


def test_id_absent_from_the_result_is_still_rejected(tmp_path):
    loop, memory = _loop(
        tmp_path, [_tool("recall", {}), _final(["ev-999"])]
    )
    try:
        result = loop.run("truncated-reject", "State the collaboration policy.", strategy="state")
    finally:
        loop.close()
        memory.close()

    assert result["status"] == "verification_failed"
    assert result["observations"][0]["truncated"] is True


def test_result_record_ids_caps_and_counts_omitted():
    ids, omitted = _result_record_ids([{"id": f"rec-{index}"} for index in range(250)])
    assert len(ids) == 200
    assert omitted == 50
    assert ids[0] == "rec-0" and ids[-1] == "rec-199"

    ids, omitted = _result_record_ids({"records": [{"id": "b"}, {"id": "a"}, {"id": "b"}]})
    assert ids == ["b", "a"]
    assert omitted == 0


def test_non_recall_long_result_still_truncates_as_before(tmp_path):
    big = {"payload": "y" * 2000}

    class _Read:
        @staticmethod
        def executor(arguments, action_id):
            return big

    loop, memory = _loop(
        tmp_path,
        [_tool("read", {})],
        tools=[ToolSpec("read", "read the payload", _Read.executor, terminal=True)],
    )
    try:
        result = loop.run("long-read", "Read the payload and answer.", strategy="dependency")
    finally:
        loop.close()
        memory.close()

    observation = result["observations"][-1]
    assert observation["tool"] == "read"
    assert observation["truncated"] is True
    assert isinstance(observation["result"], str)
