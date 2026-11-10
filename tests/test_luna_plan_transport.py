"""Offline transport diagnostics: fixed labels, numeric codes, and no retry."""

import io
import json
import socket
import ssl
from urllib.error import HTTPError, URLError

import pytest

from experience_loops import luna_plan
from experience_loops.lifespan import _attempt
from experience_loops.models import ModelError, ModelTimeout


_TOKEN = "offline-fake-bearer"
_SECRET = "private-account https://private.invalid C:/private/local-path " + _TOKEN


def _transport(monkeypatch, failure, *, during="open"):
    requests = []

    class Body(io.BytesIO):
        status = 200

        def __iter__(self):
            yield b'event: response.created\n'
            yield b'data: {"type":"response.created"}\n'
            yield b'\n'
            raise failure

        def read(self, *args):
            raise failure

    body = Body()

    class Opener:
        def open(self, req, timeout):
            requests.append((req, timeout))
            if during == "open":
                raise failure
            return body

    monkeypatch.setattr(luna_plan.request, "build_opener", lambda *args: Opener())
    return requests, body


@pytest.mark.parametrize("factory,label,code", [
    (lambda: socket.gaierror(-2, _SECRET), "socket.gaierror", -2),
    (lambda: socket.herror(1, _SECRET), "socket.herror", 1),
    (lambda: ssl.SSLError(1, _SECRET), "ssl.SSLError", 1),
    (lambda: ssl.SSLEOFError(8, _SECRET), "ssl.SSLEOFError", 8),
    (lambda: ConnectionResetError(10054, _SECRET), "ConnectionResetError", 10054),
    (lambda: OSError(12345, _SECRET, _SECRET), "OSError", 12345),
])
@pytest.mark.parametrize("wrapped", [False, True])
def test_raw_and_wrapped_failure_types_and_codes_are_retained(monkeypatch, factory, label, code, wrapped):
    failure = factory()
    requests, _ = _transport(monkeypatch, URLError(failure) if wrapped else failure)
    with pytest.raises(ModelError) as caught:
        luna_plan.PlanLunaModel(_TOKEN).generate({}, 100)
    assert type(caught.value) is ModelError
    assert str(caught.value) == "ChatGPT plan transport failed; provider outcome is unknown"
    expected = {"type": label, "errno": code}
    if wrapped:
        expected = {"type": "URLError", "reason": expected}
    assert caught.value.metadata["transport_error"] == expected
    assert caught.value.metadata["provider_outcome"] == "unknown"
    assert len(requests) == 1
    assert _SECRET not in json.dumps(caught.value.metadata)


@pytest.mark.parametrize("factory", [TimeoutError, socket.timeout])
@pytest.mark.parametrize("wrapped", [False, True])
def test_timeout_classification_message_and_single_request_are_unchanged(monkeypatch, factory, wrapped):
    failure = factory(10060, _SECRET)
    requests, _ = _transport(monkeypatch, URLError(failure) if wrapped else failure)
    with pytest.raises(ModelTimeout) as caught:
        luna_plan.PlanLunaModel(_TOKEN).generate({}, 100)
    assert str(caught.value) == "ChatGPT plan request timed out; provider outcome is unknown"
    expected = {"type": "TimeoutError", "errno": 10060}
    assert caught.value.metadata["transport_error"] == (
        {"type": "URLError", "reason": expected} if wrapped else expected)
    assert len(requests) == 1


@pytest.mark.parametrize("reason,expected", [("timed out " + _SECRET, "string"), (None, "other")])
def test_nonexception_reason_is_only_a_fixed_marker_not_a_timeout(monkeypatch, reason, expected):
    _transport(monkeypatch, URLError(reason))
    with pytest.raises(ModelError) as caught:
        luna_plan.PlanLunaModel(_TOKEN).generate({}, 100)
    assert type(caught.value) is ModelError
    assert caught.value.metadata["transport_error"] == {"type": "URLError", "reason": {"type": expected}}
    assert _SECRET not in json.dumps(caught.value.metadata)


def test_custom_class_names_and_exception_strings_never_enter_metadata(monkeypatch):
    def forbidden_string(self):
        raise AssertionError("Exception text must never be requested")

    private_type = type(_SECRET, (OSError,), {"__str__": forbidden_string})
    private_wrapper = type(_SECRET, (URLError,), {"__str__": forbidden_string})
    failure = private_type(12345, _SECRET, _SECRET)
    failure.winerror = 10061
    _transport(monkeypatch, private_wrapper(failure))
    with pytest.raises(ModelError) as caught:
        luna_plan.PlanLunaModel(_TOKEN).generate({}, 100)
    assert caught.value.metadata["transport_error"] == {
        "type": "other", "reason": {"type": "other", "errno": 12345, "winerror": 10061}}
    assert _SECRET not in json.dumps(caught.value.metadata)


def test_ssl_verification_code_is_numeric_and_text_and_boolean_codes_are_omitted(monkeypatch):
    failure = ssl.SSLCertVerificationError(1, _SECRET)
    failure.verify_code = 20
    failure.verify_message = _SECRET
    failure.errno = True
    failure.winerror = _SECRET
    _transport(monkeypatch, URLError(failure))
    with pytest.raises(ModelError) as caught:
        luna_plan.PlanLunaModel(_TOKEN).generate({}, 100)
    assert caught.value.metadata["transport_error"] == {
        "type": "URLError", "reason": {"type": "ssl.SSLCertVerificationError", "verify_code": 20}}


@pytest.mark.parametrize("failure,expected_type", [
    (URLError(socket.gaierror(-2, _SECRET)), "ModelError"),
    (TimeoutError(10060, _SECRET), "ModelTimeout"),
    (ssl.SSLError(1, _SECRET), "ModelError"),
])
def test_stream_read_failure_metadata_survives_into_raw_call_log(monkeypatch, tmp_path, failure, expected_type):
    requests, body = _transport(monkeypatch, failure, during="stream")
    decision, calls, message = _attempt(
        lambda: luna_plan.PlanLunaModel(_TOKEN, submission_contract="final_decision_v1"),
        {"task": "offline fixture"}, tmp_path, 100, mechanism_only=False)
    assert decision is None and message and len(calls) == len(requests) == 1 and body.closed
    stored = json.loads((tmp_path / "calls/call-0001.json").read_text(encoding="utf-8"))
    assert stored == calls[0] and stored["status"] == "failed"
    error = stored["error"]
    assert error["type"] == expected_type and error["message"] == message
    assert error["metadata"]["provider_outcome"] == "unknown"
    assert error["metadata"]["transport_error"]
    assert error["metadata"]["submission_contract"] == "final_decision_v1"
    assert error["usage"]["source"] == "unknown"
    encoded = json.dumps(stored)
    for secret in (_TOKEN, "private-account", "private.invalid", "local-path"):
        assert secret not in encoded


def test_catalog_read_failure_uses_same_diagnostics_without_retry(monkeypatch):
    requests, body = _transport(monkeypatch, OSError(12345, _SECRET), during="read")
    with pytest.raises(ModelError) as caught:
        luna_plan.catalog_has_luna(_TOKEN)
    assert caught.value.metadata == {
        "provider_outcome": "unknown", "transport_error": {"type": "OSError", "errno": 12345}}
    assert len(requests) == 1 and body.closed


@pytest.mark.parametrize("status", [302, 401, 403, 429, 500])
def test_http_errors_keep_existing_status_behavior_and_never_get_transport_metadata(monkeypatch, status):
    payload = io.BytesIO(_SECRET.encode())
    failure = HTTPError("https://private.invalid", status, _SECRET, {"private": _SECRET}, payload)
    requests, _ = _transport(monkeypatch, failure)
    with pytest.raises(ModelError) as caught:
        luna_plan.PlanLunaModel(_TOKEN).generate({}, 100)
    assert str(caught.value) == f"ChatGPT plan request rejected (HTTP {status})"
    assert caught.value.metadata["http_status"] == status
    assert caught.value.metadata["provider_outcome"] == "unknown"
    assert "transport_error" not in caught.value.metadata
    assert len(requests) == 1 and payload.closed
    assert _SECRET not in json.dumps(caught.value.metadata)
