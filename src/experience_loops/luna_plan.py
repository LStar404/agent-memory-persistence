"""Fixed Luna inference using an app-authorized ChatGPT plan bearer."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
import json
import socket
import ssl
import time
from urllib import error, request

from .luna import (
    LUNA_MODEL_ID, LUNA_REASONING_EFFORT, _INSTRUCTIONS, _NoRedirect,
    _RESPONSES_URL, _decode_decision, _response_usage,
)
from .models import ContaminatedModelRun, InvalidModelOutput, ModelError, ModelTimeout, _request, _timeout


_MODELS_URL = "https://api.openai.com/v1/models"
_OUTPUT_TYPES = ("reasoning", "message")
_SUBMISSION_CONTRACTS = ("legacy", "final_decision_v1")
_FINAL_DECISION_INSTRUCTIONS = _INSTRUCTIONS.replace(
    "To finish, use kind=final, an empty tool name, arguments_json='{}', and an answer. ",
    "For a direct answer, use kind=final, an empty tool name, arguments_json='{}', and an answer. "
    "Submit one complete JSON decision in the final assistant message. "
    "The message phase and JSON kind are separate: kind=tool is also a complete final submission; "
    "do not append a kind=final acknowledgement. "
    "Commentary is diagnostic text only and never submits an action. ",
)
_KNOWN_FAILURES = {
    "subscription_sharing_user_not_eligible", "subscription_sharing_usage_limit_exceeded",
    "subscription_sharing_usage_unavailable", "subscription_sharing_unsupported_capability",
    "subscription_sharing_route_not_supported", "subscription_sharing_invalid_user",
    "subscription_sharing_user_unavailable", "chatpass_v2_scope_not_authorized",
    "chatpass_v2_invalid_authorization_context",
}
_TRANSPORT_ERROR_TYPES = {
    error.URLError: "URLError", OSError: "OSError", TimeoutError: "TimeoutError",
    ConnectionError: "ConnectionError", ConnectionAbortedError: "ConnectionAbortedError",
    ConnectionRefusedError: "ConnectionRefusedError", ConnectionResetError: "ConnectionResetError",
    BrokenPipeError: "BrokenPipeError", BlockingIOError: "BlockingIOError",
    InterruptedError: "InterruptedError", PermissionError: "PermissionError",
    FileNotFoundError: "FileNotFoundError",
    socket.gaierror: "socket.gaierror", socket.herror: "socket.herror",
    ssl.SSLError: "ssl.SSLError", ssl.SSLCertVerificationError: "ssl.SSLCertVerificationError",
    ssl.SSLEOFError: "ssl.SSLEOFError", ssl.SSLSyscallError: "ssl.SSLSyscallError",
    ssl.SSLZeroReturnError: "ssl.SSLZeroReturnError",
    ssl.SSLWantReadError: "ssl.SSLWantReadError", ssl.SSLWantWriteError: "ssl.SSLWantWriteError",
}


def _transport_metadata(exc):
    """Record fixed type labels and numeric codes, never exception/provider text."""
    def details(value):
        result = {"type": _TRANSPORT_ERROR_TYPES.get(type(value), "other")}
        for field in ("errno", "winerror", "verify_code"):
            code = getattr(value, field, None)
            if type(code) is int:
                result[field] = code
        return result

    diagnostic = details(exc)
    if isinstance(exc, error.URLError):
        reason = exc.reason
        diagnostic["reason"] = (details(reason) if isinstance(reason, BaseException) else
                                {"type": "string" if type(reason) is str else "other"})
    return {"provider_outcome": "unknown", "transport_error": diagnostic}


def _contains_authorization_text(text, token):
    """Check visible JSON strings, including their encoded argument strings."""
    pending = [text]
    while pending:
        value = pending.pop()
        if isinstance(value, str):
            if token in value:
                return True
            try:
                decoded = json.loads(value)
            except (ValueError, RecursionError):
                continue
            pending.append(decoded)
        elif isinstance(value, dict):
            pending.extend(value)
            pending.extend(value.values())
        elif isinstance(value, list):
            pending.extend(value)
    return False


def _bearer(access_token: str) -> str:
    if (not isinstance(access_token, str) or not access_token
            or any(not 33 <= ord(character) <= 126 for character in access_token)):
        raise ValueError("An authorized ChatGPT plan access token is required")
    return access_token


@contextmanager
def _open_plan(url: str, access_token: str, timeout: float, *, payload: dict | None = None):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = request.Request(url, data=data, method="GET" if payload is None else "POST")
    req.add_header("Accept", "application/json" if payload is None else "text/event-stream")
    if payload is not None:
        req.add_header("Content-Type", "application/json")
    req.add_unredirected_header("Authorization", f"Bearer {_bearer(access_token)}")
    try:
        with request.build_opener(_NoRedirect()).open(req, timeout=timeout) as response:
            if response.status != 200:
                raise ModelError("Unexpected ChatGPT plan HTTP status", metadata={"http_status": response.status})
            yield response
    except error.HTTPError as exc:
        status = exc.code
        exc.close()
        raise ModelError(f"ChatGPT plan request rejected (HTTP {status})",
                         metadata={"http_status": status, "provider_outcome": "unknown"}) from None
    except (error.URLError, OSError) as exc:
        metadata = _transport_metadata(exc)
        if isinstance(exc, TimeoutError) or isinstance(getattr(exc, "reason", None), TimeoutError):
            raise ModelTimeout("ChatGPT plan request timed out; provider outcome is unknown",
                               metadata=metadata) from None
        raise ModelError("ChatGPT plan transport failed; provider outcome is unknown",
                         metadata=metadata) from None
    except (UnicodeError, ValueError):
        raise InvalidModelOutput("Invalid ChatGPT plan response encoding") from None


def catalog_has_luna(access_token: str, *, timeout: float = 30) -> bool:
    """Check the selected account's displayed model candidates, not entitlement."""
    with _open_plan(_MODELS_URL, access_token, _timeout(timeout)) as response:
        body = json.load(response)
    models = body.get("models") if isinstance(body, dict) else None
    if not isinstance(models, list) or any(not isinstance(model, dict) for model in models):
        raise InvalidModelOutput("Invalid ChatGPT plan model catalog")
    return any(model.get("slug") == LUNA_MODEL_ID and model.get("visibility") == "list" for model in models)


def _events(stream):
    """Read complete SSE frames. An unfinished frame at EOF cannot prove completion."""
    lines: list[str] = []
    name = None
    for raw in stream:
        line = raw.decode("utf-8").rstrip("\r\n")
        if not line:
            if lines:
                data = "\n".join(lines)
                if data == "[DONE]":
                    return
                event = json.loads(data)
                if (not isinstance(event, dict) or not isinstance(event.get("type"), str)
                        or (name not in (None, "message") and event["type"] != name)):
                    raise InvalidModelOutput("Malformed ChatGPT plan stream event")
                yield event
            lines = []
            name = None
            continue
        field, separator, value = line.partition(":")
        if not separator:
            continue
        if value.startswith(" "):
            value = value[1:]
        if field == "event":
            name = value
        elif field == "data":
            lines.append(value)


def _completed_response(stream) -> dict:
    response_id = None
    for event in _events(stream):
        kind = event["type"]
        response = event.get("response")
        if kind in ("response.created", "response.in_progress", "response.completed") and isinstance(response, dict):
            identity = response.get("id")
            if isinstance(identity, str) and identity:
                if response_id is not None and response_id != identity:
                    raise InvalidModelOutput("ChatGPT plan stream switched response identity")
                response_id = identity
        if kind in ("response.output_item.added", "response.output_item.done"):
            item = event.get("item")
            if not isinstance(item, dict) or item.get("type") not in _OUTPUT_TYPES:
                raise ContaminatedModelRun("ChatGPT plan emitted a tool or unrecognized stream item")
        if kind == "response.completed":
            if not isinstance(response, dict):
                raise InvalidModelOutput("ChatGPT plan completion lacked a response")
            return response
        if kind in ("response.failed", "response.incomplete", "response.cancelled", "error"):
            details = response.get("error") if isinstance(response, dict) else event
            code = details.get("code") if isinstance(details, dict) else None
            known = code if isinstance(code, str) and code in _KNOWN_FAILURES else None
            metadata = {"provider_outcome": "unknown"}
            if known is not None:
                metadata["provider_error_code"] = known
            usage = _response_usage(response) if isinstance(response, dict) else None
            raise ModelError("ChatGPT plan inference did not complete", usage=usage, metadata=metadata)
    raise InvalidModelOutput("ChatGPT plan stream ended without response.completed")


class PlanLunaModel:
    """Use only the selected app's grant, with no key or model fallback."""

    def __init__(self, access_token: str, *, timeout: float = 120,
                 submission_contract: str = "legacy"):
        if submission_contract not in _SUBMISSION_CONTRACTS:
            raise ValueError("Use a supported plan submission contract")
        self._access_token = _bearer(access_token)
        self.timeout = _timeout(timeout)
        self.submission_contract = submission_contract

    def with_submission_contract(self, contract: str) -> PlanLunaModel:
        """Select a prompt contract without changing authorization or transport."""
        return PlanLunaModel(self._access_token, timeout=self.timeout, submission_contract=contract)

    def generate(self, context: dict, max_output_tokens: int) -> dict:
        serialized = json.dumps(_request(context, max_output_tokens)["context"], ensure_ascii=False,
                                sort_keys=True, allow_nan=False, separators=(",", ":"))
        started = time.monotonic()
        base_instructions = _INSTRUCTIONS if self.submission_contract == "legacy" else _FINAL_DECISION_INSTRUCTIONS
        instructions = (
            f"{base_instructions} Return only one JSON object with keys kind, tool, arguments_json, answer, "
            f"and evidence_ids (an array of record ID strings). Keep it under {max_output_tokens} output tokens."
        )
        contract_metadata = {
            "submission_contract": self.submission_contract,
            "request_instructions": instructions,
            "instructions_sha256": hashlib.sha256(instructions.encode("utf-8")).hexdigest(),
        }
        try:
            with _open_plan(_RESPONSES_URL, self._access_token, self.timeout, payload={
                "model": LUNA_MODEL_ID, "store": False, "stream": True,
                "instructions": instructions, "input": [{"role": "user", "content": serialized}],
                "reasoning": {"effort": LUNA_REASONING_EFFORT},
            }) as stream:
                response = _completed_response(stream)
            usage = _response_usage(response)
        except ModelError as exc:
            # These are local prompt constants, never authorization or provider
            # bodies. Preserve them even when no terminal response was received.
            exc.metadata = {**exc.metadata, **contract_metadata}
            raise
        receipt_id = response.get("id")
        metadata = {
            **contract_metadata,
            "elapsed_seconds": time.monotonic() - started,
            "output_limit_enforced": False,
            "requested_output_tokens": max_output_tokens,
            "context_sha256": hashlib.sha256(serialized.encode("utf-8")).hexdigest(),
            "context_isolation": "stateless OpenAI Responses SSE request; store=false",
            "billing_transport": "chatgpt_plan_oauth",
            "model_identity_verified": False,
            "provider_receipt_verified": False,
            "provider_receipt_id": None,
            "reasoning_effort": LUNA_REASONING_EFFORT,
        }
        if response.get("model") != LUNA_MODEL_ID:
            raise InvalidModelOutput("ChatGPT plan did not report the exact requested GPT-5.6 Luna model",
                                     usage=usage, metadata=metadata)
        if (response.get("status") != "completed" or not isinstance(receipt_id, str) or not receipt_id
                or self._access_token in receipt_id):
            raise InvalidModelOutput("ChatGPT plan completion did not carry a valid provider receipt",
                                     usage=usage, metadata=metadata)
        metadata.update(model_identity_verified=True, provider_receipt_verified=True,
                        provider_receipt_id=receipt_id, model_identity_basis="OpenAI Responses SSE model field")
        output = response.get("output")
        if not isinstance(output, list) or any(not isinstance(item, dict) for item in output):
            raise InvalidModelOutput("ChatGPT plan output must be a list of items", usage=usage, metadata=metadata)
        if any(item.get("type") not in _OUTPUT_TYPES for item in output):
            raise ContaminatedModelRun("ChatGPT plan emitted a tool or unrecognized output item",
                                      usage=usage, metadata=metadata)
        messages = [item for item in output if item.get("type") == "message"]
        if any(message.get("role") != "assistant"
               or message.get("phase") not in (None, "commentary", "final_answer") for message in messages):
            raise InvalidModelOutput("ChatGPT plan must contain one assistant decision", usage=usage, metadata=metadata)
        visible = []
        for message in messages:
            content = message.get("content")
            if (not isinstance(content, list) or len(content) != 1 or not isinstance(content[0], dict)
                    or content[0].get("type") != "output_text" or not isinstance(content[0].get("text"), str)):
                raise InvalidModelOutput("ChatGPT plan did not contain a structured decision", usage=usage, metadata=metadata)
            text = content[0]["text"]
            if _contains_authorization_text(text, self._access_token):
                raise InvalidModelOutput("ChatGPT plan visible output contained authorization material",
                                         usage=usage, metadata=metadata)
            visible.append({"phase": message.get("phase"), "text": text})
        # Preserve visible stages as diagnostic data, never as fallback actions.
        # Reasoning items, stream envelopes and authorization are not retained.
        metadata["visible_messages"] = visible
        decisions = [message for message in messages if message.get("phase") != "commentary"]
        if len(decisions) != 1:
            raise InvalidModelOutput("ChatGPT plan must contain one assistant decision", usage=usage, metadata=metadata)
        content = decisions[0].get("content")
        if (not isinstance(content, list) or len(content) != 1 or not isinstance(content[0], dict)
                or content[0].get("type") != "output_text" or not isinstance(content[0].get("text"), str)):
            raise InvalidModelOutput("ChatGPT plan did not contain a structured decision", usage=usage, metadata=metadata)
        decision = _decode_decision(content[0]["text"], usage, metadata)
        return {"decision": decision, "usage": usage, "model": LUNA_MODEL_ID, "metadata": metadata}
