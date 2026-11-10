import json
from pathlib import Path
import subprocess
import tempfile

import pytest

from experience_loops.models import (
    CODEX_DECISION_SCHEMA, CodexModel, CommandModel, ContaminatedModelRun,
    InvalidModelOutput, ModelError, ModelTimeout, ScriptedModel,
)


@pytest.fixture(autouse=True)
def model_temp_directory(monkeypatch, tmp_path):
    # Keep provider fixture files in pytest's isolated writable workspace.
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def final(answer="allow with deadline check", evidence_ids=None):
    return {"kind": "final", "answer": answer, "evidence_ids": evidence_ids or []}


def codex_final(answer="allow", arguments_json="{}"):
    return {"kind": "final", "tool": "", "arguments_json": arguments_json,
            "answer": answer, "evidence_ids": ["audit"]}


def stream(decision=None, *, extra=None, usage=True, model=None):
    events = [{"type": "thread.started", "thread_id": "fresh-thread"}, {"type": "turn.started"}]
    if model:
        events[1]["model"] = model
    events.extend(extra or [])
    events.append({"type": "item.completed", "item": {"id": "answer", "type": "agent_message",
                   "text": json.dumps(decision or codex_final())}})
    completed = {"type": "turn.completed"}
    if usage:
        completed["usage"] = {"input_tokens": 120, "cached_input_tokens": 30, "output_tokens": 25}
    events.append(completed)
    return "\n".join(json.dumps(e) for e in events)


def fake_process(stdout, returncode=0):
    return subprocess.CompletedProcess(["fake"], returncode, stdout, "diagnostic not echoed")


def test_scripted_repeats_last_without_mutable_aliases():
    decisions = [{"kind": "tool", "tool": "recall", "arguments": {"subject": "Lin"}}, final()]
    model = ScriptedModel(decisions)
    decisions[0]["arguments"]["subject"] = "changed"
    first = model.generate({}, 40)
    assert first["decision"]["arguments"] == {"subject": "Lin"}
    assert first["usage"] == {"source": "scripted", "input_tokens": 0, "output_tokens": 0}
    second = model.generate({}, 40)
    second["decision"]["answer"] = "changed"
    assert model.generate({}, 40)["decision"]["answer"] == "allow with deadline check"
    assert model.calls == 3
    assert first["metadata"]["behavioral_evidence"] is False


@pytest.mark.parametrize("decision", [{"kind": "exec"}, {"kind": "tool"},
    {"kind": "final", "answer": "ok", "tool": "shell"}, {"kind": "final", "answer": "ok", "evidence_ids": [1]}])
def test_rejects_structurally_invalid_decisions(decision):
    with pytest.raises(InvalidModelOutput):
        ScriptedModel([decision])


def test_command_uses_json_stdin_and_no_shell(monkeypatch):
    observed = {}
    def run(argv, **kwargs):
        observed.update(argv=argv, **kwargs)
        return fake_process(json.dumps({"decision": final("done"), "usage": {"input_tokens": 6, "output_tokens": 3}, "model": "test-provider"}))
    monkeypatch.setattr(subprocess, "run", run)
    result = CommandModel(["provider", "--label", "space ; $literal"]).generate({"text": "中文"}, 20)
    assert observed["argv"] == ["provider", "--label", "space ; $literal"]
    assert observed["shell"] is False
    assert json.loads(observed["input"]) == {"context": {"text": "中文"}, "max_output_tokens": 20}
    assert result["usage"]["source"] == "reported"
    assert result["model"] == "test-provider"


def test_command_missing_usage_is_unknown_not_estimated(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: fake_process(json.dumps({"decision": final()})))
    result = CommandModel(["provider"]).generate({"long": "x" * 1000}, 100)
    assert result["usage"] == {"input_tokens": None, "output_tokens": None, "source": "unknown"}


@pytest.mark.parametrize(("receipt", "verified"), [
    ({"status": 200, "id": "resp_1"}, True),
    ({"status": 503, "id": "resp_1"}, False),
    (None, False),
])
def test_command_provider_receipt_gates_verification(monkeypatch, receipt, verified):
    payload = {"decision": final(), "usage": {"input_tokens": 1, "output_tokens": 1}}
    if receipt is not None:
        payload["receipt"] = receipt
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: fake_process(json.dumps(payload)))
    result = CommandModel(["provider"]).generate({}, 20)
    assert result["metadata"]["provider_receipt_verified"] is verified


@pytest.mark.parametrize("receipt", [{"status": "200", "id": "x"}, {"status": 200, "id": ""},
                                     {"status": 200}, "ok"])
def test_command_rejects_malformed_receipt(monkeypatch, receipt):
    payload = {"decision": final(), "receipt": receipt}
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: fake_process(json.dumps(payload)))
    with pytest.raises(InvalidModelOutput):
        CommandModel(["provider"]).generate({}, 20)


def test_command_timeout_is_ambiguous_not_zero_cost(monkeypatch):
    def run(*args, **kwargs):
        raise subprocess.TimeoutExpired(args[0], 1)
    monkeypatch.setattr(subprocess, "run", run)
    with pytest.raises(ModelTimeout) as caught:
        CommandModel(["provider"], timeout=1).generate({}, 100)
    assert caught.value.usage["input_tokens"] is None
    assert caught.value.metadata["provider_outcome"] == "unknown"


@pytest.mark.parametrize("stdout", ["not json", "[]", '{"decision": {"kind":"final", "answer":"ok"}, "usage":{"input_tokens":-1}}'])
def test_command_rejects_malformed_response(monkeypatch, stdout):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: fake_process(stdout))
    with pytest.raises(InvalidModelOutput):
        CommandModel(["provider"]).generate({}, 100)


def test_command_preserves_usage_on_bad_decision(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: fake_process(json.dumps({"decision": {"kind": "bogus"}, "usage": {"input_tokens": 9, "output_tokens": 2}})))
    with pytest.raises(InvalidModelOutput) as caught:
        CommandModel(["provider"]).generate({}, 100)
    assert caught.value.usage["input_tokens"] == 9


def test_command_rejects_shell_string():
    with pytest.raises(ValueError):
        CommandModel("provider --model whatever")


def test_codex_fresh_workspaces_schema_and_reported_usage(monkeypatch, tmp_path):
    directories = []
    def run(argv, **kwargs):
        directory = Path(kwargs["cwd"])
        directories.append(directory)
        assert directory.parent == tmp_path
        assert "--ephemeral" in argv and "--json" in argv
        assert argv[argv.index("--sandbox") + 1] == "read-only"
        assert not ({"--model", "-m", "resume", "fork"} & set(argv))
        assert json.loads(Path(argv[argv.index("--output-schema") + 1]).read_text()) == CODEX_DECISION_SCHEMA
        assert "Do not read files" in kwargs["input"]
        assert "中文" in kwargs["input"]
        return fake_process(stream(model="reported-model"))
    monkeypatch.setattr(subprocess, "run", run)
    model = CodexModel("fake-codex", temp_root=tmp_path)
    first = model.generate({"task": "中文"}, 10)
    second = model.generate({"task": "中文"}, 10)
    assert first["decision"]["arguments"] == {}
    assert first["usage"]["input_tokens"] == 120
    assert first["usage"]["cached_input_tokens"] == 30  # included, not added again
    assert first["model"] == "reported-model"
    assert first["metadata"]["output_limit_enforced"] is False
    assert first["usage"]["output_tokens"] > first["metadata"]["requested_output_tokens"]
    assert directories[0] != directories[1]
    assert not any(p.exists() for p in directories)
    assert first["metadata"]["context_sha256"] == second["metadata"]["context_sha256"]


@pytest.mark.parametrize("item_type", ["command_execution", "mcp_tool_call", "web_search", "file_change", "unexpected_new_tool"])
def test_codex_rejects_observed_tool_contamination_with_usage(monkeypatch, item_type):
    extra = [{"type": "item.started", "item": {"id": "external", "type": item_type}}]
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: fake_process(stream(extra=extra)))
    with pytest.raises(ContaminatedModelRun) as caught:
        CodexModel("fake-codex").generate({}, 100)
    assert caught.value.usage["input_tokens"] == 120
    assert caught.value.metadata["contaminating_item_types"] == [item_type]


def test_codex_does_not_invent_model_identity_or_token_usage(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: fake_process(stream(usage=False)))
    result = CodexModel("fake-codex").generate({}, 100)
    assert result["model"] == "codex:configured-default"
    assert result["metadata"]["model_identity_verified"] is False
    assert result["usage"]["source"] == "unknown"
    assert result["usage"]["output_tokens"] is None


def test_codex_actual_output_file_supported(monkeypatch):
    def run(argv, **kwargs):
        Path(argv[argv.index("--output-last-message") + 1]).write_text(json.dumps(codex_final("from-file")), encoding="utf-8")
        return fake_process(json.dumps({"type": "turn.completed"}))
    monkeypatch.setattr(subprocess, "run", run)
    assert CodexModel("fake-codex").generate({}, 100)["decision"]["answer"] == "from-file"


@pytest.mark.parametrize("stdout", ["progress prose", '{"type":"item.completed","item":{"type":"agent_message","text":"{}"}}'])
def test_codex_rejects_unverifiable_event_stream(monkeypatch, stdout):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: fake_process(stdout))
    with pytest.raises(InvalidModelOutput):
        CodexModel("fake-codex").generate({}, 100)


def test_codex_rejects_failed_turn_even_with_valid_answer(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: fake_process(stream(extra=[{"type": "turn.failed"}])))
    with pytest.raises(ModelError):
        CodexModel("fake-codex").generate({}, 100)


def test_codex_rejects_invalid_encoded_arguments(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: fake_process(stream(codex_final(arguments_json="not-json"))))
    with pytest.raises(InvalidModelOutput) as caught:
        CodexModel("fake-codex").generate({}, 100)
    assert caught.value.usage["output_tokens"] == 25


@pytest.mark.parametrize("event", [{"type": "future.tool_call", "tool": "shell"},
                                  {"type": "item.started", "item": "unreadable"}])
def test_codex_fails_closed_on_unaudited_events(monkeypatch, event):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: fake_process(stream(extra=[event])))
    with pytest.raises(InvalidModelOutput) as caught:
        CodexModel("fake-codex").generate({}, 100)
    assert caught.value.usage["input_tokens"] == 120
