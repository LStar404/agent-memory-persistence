"""Mechanism checks. These fixtures do not produce model evidence."""

from copy import deepcopy
import hashlib
import json

import pytest

from experience_loops import luna
from experience_loops.models import ContaminatedModelRun, InvalidModelOutput, ModelError


def _response(model=luna.LUNA_MODEL_ID):
    return {
        "id": "resp_fixture", "model": model, "status": "completed",
        "usage": {"input_tokens": 83, "output_tokens": 22, "output_tokens_details": {"reasoning_tokens": 4}},
        "output": [
            {"type": "reasoning"},
            {"type": "message", "role": "assistant", "content": [{"type": "output_text", "text": json.dumps({
                "kind": "tool", "tool": "commit", "arguments_json": '{"choice":"A"}', "answer": "",
                "evidence_ids": ["event-7"],
            })}]},
        ],
    }


def test_luna_sends_stateless_fixed_model_request_and_uses_provider_identity(monkeypatch):
    calls = []

    def send(payload, timeout):
        calls.append((payload, timeout))
        return _response()

    monkeypatch.setattr(luna, "_post_response", send)
    result = luna.LunaModel(timeout=15).generate({"task": "提交本地选择"}, 200)
    payload, timeout = calls[0]
    assert timeout == 15
    assert payload["model"] == "gpt-5.6-luna"
    assert payload["store"] is False and payload["truncation"] == "disabled"
    assert payload["reasoning"] == {"effort": "low"}
    assert payload["max_output_tokens"] == 200
    assert not {"tools", "previous_response_id", "conversation"} & payload.keys()
    assert json.loads(payload["input"][0]["content"]) == {"task": "提交本地选择"}
    assert result["decision"]["arguments"] == {"choice": "A"}
    assert result["model"] == "gpt-5.6-luna"
    assert result["metadata"]["model_identity_verified"] is True
    assert result["metadata"]["provider_receipt_id"] == "resp_fixture"
    assert result["usage"] == {"source": "reported", "input_tokens": 83, "output_tokens": 22,
                               "reasoning_output_tokens": 4}


@pytest.mark.parametrize("model", ["gpt-6-luna", "gpt-5.6", None])
def test_luna_fails_closed_on_missing_or_different_response_model(monkeypatch, model):
    monkeypatch.setattr(luna, "_post_response", lambda *args: _response(model))
    with pytest.raises(InvalidModelOutput, match="exact requested") as caught:
        luna.LunaModel().generate({}, 100)
    assert caught.value.usage["output_tokens"] == 22
    assert caught.value.metadata["model_identity_verified"] is False


def test_luna_rejects_tool_items_even_with_a_model_receipt(monkeypatch):
    response = _response()
    response["output"].append({"type": "web_search_call"})
    monkeypatch.setattr(luna, "_post_response", lambda *args: response)
    with pytest.raises(ContaminatedModelRun):
        luna.LunaModel().generate({}, 100)


def test_luna_without_key_does_not_dispatch(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(ModelError, match="OPENAI_API_KEY") as caught:
        luna.LunaModel().generate({}, 100)
    assert caught.value.metadata["provider_outcome"] == "not_requested"


@pytest.mark.parametrize("text", [
    ' \n{"kind":"final","answer":"窗外下雨了🌧️","arguments_json":"{}",\n',
    ' \n' + json.dumps({"kind": "tool", "tool": "commit", "arguments_json": "{未完成", "answer": "",
                        "evidence_ids": ["记录-7"]}, ensure_ascii=False) + '\t',
    json.dumps({"kind": "tool", "tool": "", "arguments_json": "{}", "answer": "听到了🌿",
                "evidence_ids": []}, ensure_ascii=False),
    json.dumps({"kind": "tool", "tool": "commit", "arguments_json": "[]", "answer": "",
                "evidence_ids": ["记录-7"]}, ensure_ascii=False),
], ids=["malformed_outer_json", "malformed_arguments_json", "invalid_decision", "nonobject_arguments"])
def test_decoding_failure_keeps_exact_visible_text_usage_and_provenance_without_mutating_inputs(text):
    usage = {"source": "reported", "input_tokens": 83, "output_tokens": 22, "reasoning_output_tokens": 4}
    metadata = {"model_identity_verified": True, "provider_receipt_verified": True,
                "provider_receipt_id": "resp_fixture", "reasoning_effort": "low",
                "model_identity_basis": "OpenAI Responses model field", "audit": {"request": "fixed"}}
    original_usage, original_metadata = deepcopy(usage), deepcopy(metadata)
    with pytest.raises(InvalidModelOutput, match="Luna did not return a valid decision") as caught:
        luna._decode_decision(text, usage, metadata)
    error = caught.value
    assert error.usage == original_usage
    assert error.metadata == {
        **original_metadata, "raw_output_text": text,
        "raw_output_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
    }
    assert error.metadata is not metadata
    assert metadata == original_metadata and usage == original_usage
    assert error.metadata["raw_output_text"].encode("utf-8") == text.encode("utf-8")


def test_visible_text_failure_audit_excludes_reasoning_items_and_keeps_provider_accounting(monkeypatch):
    response = _response()
    text = ' \r\n{"kind":"final","answer":"还想说几句🌙",\n'
    response["output"][1]["content"][0]["text"] = text
    response["output"][0]["summary"] = [{"type": "summary_text", "text": "reasoning-only sentinel"}]
    response["output"][0]["encrypted_content"] = "opaque-reasoning-sentinel"
    original = deepcopy(response)
    requests = []

    def send(payload, timeout):
        requests.append(payload)
        return response

    monkeypatch.setattr(luna, "_post_response", send)
    with pytest.raises(InvalidModelOutput) as caught:
        luna.LunaModel().generate({"task": "继续对话"}, 200)
    assert len(requests) == 1
    assert response == original
    error = caught.value
    assert error.usage == {"source": "reported", "input_tokens": 83, "output_tokens": 22,
                           "reasoning_output_tokens": 4}
    assert error.metadata["raw_output_text"] == text
    assert error.metadata["raw_output_sha256"] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert error.metadata["model_identity_verified"] is True
    assert error.metadata["provider_receipt_verified"] is True
    assert error.metadata["provider_receipt_id"] == "resp_fixture"
    assert error.metadata["reasoning_effort"] == "low"
    encoded = json.dumps(error.metadata, ensure_ascii=False)
    assert "reasoning-only sentinel" not in encoded and "opaque-reasoning-sentinel" not in encoded


def test_valid_decision_is_unchanged_and_does_not_add_failure_audit_fields():
    answer = "  我听到了。\n窗外的雨还在下🌧️  "
    text = json.dumps({"kind": "final", "tool": "", "arguments_json": "{}", "answer": answer,
                       "evidence_ids": ["记录-7"]}, ensure_ascii=False)
    usage = {"source": "reported", "input_tokens": 83, "output_tokens": 22}
    metadata = {"provider_receipt_verified": True, "provider_receipt_id": "resp_valid"}
    original_usage, original_metadata = deepcopy(usage), deepcopy(metadata)
    assert luna._decode_decision(text, usage, metadata) == {
        "kind": "final", "tool": "", "arguments": {}, "answer": answer, "evidence_ids": ["记录-7"],
    }
    assert metadata == original_metadata and usage == original_usage
    assert not {"raw_output_text", "raw_output_sha256"}.intersection(metadata)
