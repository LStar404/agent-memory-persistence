"""ChatGPT plan authorization through the official OAuth flow.

Browser consent, PKCE and ID-token verification are separate from any
existing Codex login. Credential storage is the caller's responsibility.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import re
import secrets
import time
import uuid
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib import error, parse, request


_ISSUER = "https://auth.openai.com"
_AUTHORIZE = f"{_ISSUER}/api/accounts/authorize"
_TOKEN = f"{_ISSUER}/api/accounts/oauth/token"
_JWKS = f"{_ISSUER}/.well-known/jwks.json"
_DISCOVERY = f"{_ISSUER}/.well-known/openid-configuration"
_RESOURCE = "https://api.openai.com/v1"
_CALLBACK_PATH = "/auth/callback"
_PLAN_SCOPES = {"resource.invoke", "chatgpt.tokens.use.direct"}
_SCOPES = "openid profile email offline_access resource.invoke chatgpt.tokens.use.direct"
_APP_NAME = "Experience Loops"
_UNUSABLE_REFRESH_CODES = {
    "invalid_grant", "invalid_refresh_token", "token_expired", "refresh_token_expired",
    "refresh_token_invalidated", "refresh_token_reused",
}


class PlanAuthError(RuntimeError):
    """Authorization failed without exposing a credential or callback URL."""


class PlanReauthorizationRequired(PlanAuthError):
    """The saved renewable grant cannot be used again."""


@dataclass(frozen=True)
class PlanSession:
    access_token: str = field(repr=False)
    expires_at: float
    refresh_token: str | None = field(default=None, repr=False)
    client_id: str | None = field(default=None, repr=False)
    subject: str | None = field(default=None, repr=False)
    email: str | None = field(default=None, repr=False)
    id_token: str | None = field(default=None, repr=False)
    scopes: tuple[str, ...] = field(default=(), repr=False)
    host_id: str | None = field(default=None, repr=False)


def _host_id(path: Path) -> str:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            with path.open("x", encoding="ascii") as stream:
                stream.write(f"urn:uuid:{uuid.uuid4()}\n")
        except FileExistsError:
            pass
        with path.open(encoding="ascii") as stream:
            value = stream.read(128).strip()
        if not value.startswith("urn:uuid:") or value != uuid.UUID(value[9:]).urn:
            raise ValueError
        return value
    except (OSError, UnicodeError, ValueError):
        raise PlanAuthError("Could not load the local ChatGPT plan host identifier") from None


def _remaining(deadline: float, operation: str = "ChatGPT browser authorization") -> float:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise PlanAuthError(f"{operation} timed out")
    return remaining


def _authorization_url(host_id: str, redirect: str, state: str, nonce: str, verifier: str, *,
                       saved: PlanSession | None = None, include_hints: bool = True) -> str:
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode("ascii")).digest()).decode().rstrip("=")
    params = {
        "ext_agent_host_id": host_id, "response_type": "code", "redirect_uri": redirect,
        "scope": _SCOPES, "resource": _RESOURCE, "state": state, "nonce": nonce,
        "code_challenge_method": "S256", "code_challenge": challenge,
    }
    if saved is None:
        params.update(client_id="dynamic_agent_client", agent_name_hint=_APP_NAME)
    else:
        if not _valid_client(saved.client_id):
            raise PlanAuthError("The saved ChatGPT client identifier is invalid")
        params["client_id"] = saved.client_id
        if include_hints and _opaque(saved.id_token, 65_536):
            params["id_token_hint"] = saved.id_token
    return _AUTHORIZE + "?" + parse.urlencode(params)


def _opaque(value: object, limit: int) -> bool:
    return isinstance(value, str) and 0 < len(value) <= limit and all(33 <= ord(ch) <= 126 for ch in value)


def _valid_client(value: object) -> bool:
    return (isinstance(value, str) and value != "dynamic_agent_client"
            and re.fullmatch(r"[A-Za-z0-9._-]{1,256}", value) is not None)


def _callback_result(target: str, expected_state: str, expected_client: str | None = None) -> tuple[str, str] | None:
    """Ignore stray requests; terminate only for the pending OAuth attempt."""
    try:
        url = parse.urlsplit(target)
        if url.scheme or url.netloc or url.path != _CALLBACK_PATH or url.fragment:
            return None
        params = parse.parse_qs(url.query, keep_blank_values=True, max_num_fields=32)
    except ValueError:
        return None
    state = params.get("state", [])
    if len(state) != 1 or not state[0].isascii() or not hmac.compare_digest(state[0], expected_state):
        return None
    if "error" in params:
        raise PlanAuthError("ChatGPT plan authorization was declined or unavailable")
    code, client = params.get("code", []), params.get("client_id", [])
    if not client and expected_client is not None:
        client = [expected_client]
    if (len(code) != 1 or not _opaque(code[0], 8192) or len(client) != 1 or not _valid_client(client[0])
            or expected_client is not None and client[0] != expected_client):
        raise PlanAuthError("ChatGPT did not return an authorization code and issued client identifier")
    return code[0], client[0]


def _browser_callback(host_id: str, state: str, nonce: str, verifier: str, deadline: float, *,
                      present_url: Callable[[str], bool | None] | None = None,
                      saved: PlanSession | None = None) -> tuple[str, str, str]:
    outcome: tuple[str, str] | PlanAuthError | None = None

    class CallbackServer(HTTPServer):
        def get_request(self):
            connection, address = super().get_request()
            connection.settimeout(max(0.01, min(2.0, deadline - time.monotonic())))
            return connection, address

        def handle_error(self, connection, address):
            # Suppress tracebacks and request data on callback failures.
            pass

    class CallbackHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            # The query string may carry a one-time authorization code.
            pass

        def do_GET(self):
            nonlocal outcome
            if self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}":
                try:
                    outcome = _callback_result(self.path, state, saved.client_id if saved else None)
                except PlanAuthError as exc:
                    outcome = exc
            if isinstance(outcome, tuple):
                status, body = 200, b"Authorization received. Return to Experience Loops."
            elif isinstance(outcome, PlanAuthError):
                status, body = 400, b"Authorization did not complete. Return to Experience Loops."
            else:
                status, body = 400, b"No matching authorization attempt."
            self.send_response(status)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    try:
        with CallbackServer(("127.0.0.1", 0), CallbackHandler) as server:
            redirect = f"http://127.0.0.1:{server.server_port}{_CALLBACK_PATH}"
            url = _authorization_url(host_id, redirect, state, nonce, verifier,
                                     saved=saved, include_hints=present_url is None)
            presenter = webbrowser.open if present_url is None else present_url
            if presenter(url) is False:
                raise PlanAuthError("Could not open the browser for ChatGPT plan authorization")
            while outcome is None:
                server.timeout = _remaining(deadline)
                server.handle_request()
    except (OSError, webbrowser.Error):
        raise PlanAuthError("Could not start the local ChatGPT authorization callback") from None
    if isinstance(outcome, PlanAuthError):
        raise outcome
    code, client_id = outcome
    return code, client_id, redirect


class _NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


def _refresh_error_code(response: error.HTTPError) -> str | None:
    try:
        data = response.read(16_385)
        if len(data) > 16_384:
            return None
        body = json.loads(data)
        code = body.get("error") if isinstance(body, dict) else None
        if isinstance(code, dict):
            code = code.get("code")
        return code if isinstance(code, str) else None
    except (OSError, ValueError):
        return None


def _read_json(req: request.Request, deadline: float, operation: str, *, refresh: bool = False) -> dict:
    opener = request.build_opener(_NoRedirect())
    try:
        with opener.open(req, timeout=min(30.0, _remaining(deadline, operation))) as response:
            if response.status != 200:
                raise PlanAuthError(f"{operation} did not complete")
            data = response.read(1_048_577)
            if len(data) > 1_048_576:
                raise ValueError
            value = json.loads(data)
            if not isinstance(value, dict):
                raise ValueError
            return value
    except error.HTTPError as exc:
        with exc:
            if refresh and 400 <= exc.code < 500 and exc.code != 429:
                code = _refresh_error_code(exc)
                if code in _UNUSABLE_REFRESH_CODES:
                    raise PlanReauthorizationRequired("ChatGPT plan authorization must be renewed in the browser") from None
                if code == "invalid_client":
                    raise PlanAuthError("OpenAI rejected the saved ChatGPT client configuration") from None
        raise PlanAuthError(f"{operation} failed (HTTP {exc.code})") from None
    except (OSError, ValueError):
        raise PlanAuthError(f"{operation} did not return a usable response") from None


def _jwt_library():
    try:
        import jwt
        if not jwt.algorithms.has_crypto:
            raise ImportError
        return jwt
    except ImportError:
        raise PlanAuthError("Install the ChatGPT plan optional dependency PyJWT[crypto] before authorizing") from None


def _verify_id_token(jwt, token: str, client_id: str, nonce: str, deadline: float) -> dict:
    keys = _read_json(request.Request(_JWKS), deadline, "OpenAI signing key lookup")
    try:
        kid = jwt.get_unverified_header(token).get("kid")
        if not isinstance(kid, str) or not kid:
            raise ValueError
        candidates = [key for key in keys["keys"] if isinstance(key, dict) and key.get("kid") == kid
                      and key.get("use", "sig") == "sig"
                      and isinstance(key.get("key_ops", []), list) and "verify" in key.get("key_ops", ["verify"])]
        if len(candidates) != 1:
            raise ValueError
        key = jwt.PyJWK.from_dict(candidates[0])
        if key.algorithm_name not in {"RS256", "PS256", "ES256"}:
            raise ValueError
        claims = jwt.decode(token, key.key, algorithms=[key.algorithm_name], issuer=_ISSUER,
                            audience=client_id, options={"require": ["iss", "aud", "sub", "iat", "exp", "nonce"]})
        received_nonce = claims.get("nonce")
        audience = claims["aud"]
        if ("azp" in claims or isinstance(audience, list) and len(audience) > 1) and claims.get("azp") != client_id:
            raise ValueError
        if (not isinstance(received_nonce, str) or not received_nonce.isascii()
                or not hmac.compare_digest(received_nonce, nonce) or not isinstance(claims["sub"], str)
                or not claims["sub"].strip()
                or type(claims["exp"]) is not int):
            raise ValueError
        return claims
    except (jwt.PyJWTError, KeyError, TypeError, ValueError):
        raise PlanAuthError("OpenAI ID token verification failed") from None


def _deadline(timeout: float) -> float:
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    return time.monotonic() + timeout


def _post_form(endpoint: str, values: dict) -> request.Request:
    data = parse.urlencode(values).encode("ascii")
    return request.Request(endpoint, data=data, headers={"Content-Type": "application/x-www-form-urlencoded"},
                           method="POST")


def _granted_scopes(scope: object) -> tuple[str, ...]:
    scopes = tuple(sorted(set(scope.split()))) if isinstance(scope, str) else ()
    if not _PLAN_SCOPES.issubset(scopes):
        raise PlanAuthError("The account did not grant ChatGPT plan usage to Experience Loops")
    return scopes


def _access_token(tokens: dict) -> tuple[str, int]:
    token, ttl, token_type = tokens.get("access_token"), tokens.get("expires_in"), tokens.get("token_type")
    if (not _opaque(token, 65_536) or type(ttl) is not int or not 0 < ttl <= 86_400
            or not isinstance(token_type, str) or token_type.casefold() != "bearer"):
        raise PlanAuthError("OpenAI did not return a usable ChatGPT plan session")
    return token, ttl


def authorize_plan(host_id_path: Path, *, timeout: float = 180,
                   present_url: Callable[[str], bool | None] | None = None,
                   saved: PlanSession | None = None, require_refresh: bool = False) -> PlanSession:
    """Verify browser consent and return a session for the caller to use or protect."""
    deadline = _deadline(timeout)
    jwt = _jwt_library()
    host_id = _host_id(Path(host_id_path))
    callback_options = {}
    if present_url is not None:
        callback_options["present_url"] = present_url
    if saved is not None:
        if not _valid_client(saved.client_id) or not saved.subject or saved.host_id not in (None, host_id):
            raise PlanAuthError("The saved ChatGPT registration does not match this host")
        callback_options["saved"] = saved
    state, nonce, verifier = secrets.token_urlsafe(32), secrets.token_urlsafe(32), secrets.token_urlsafe(64)
    code, client_id, redirect = _browser_callback(host_id, state, nonce, verifier, deadline, **callback_options)
    req = _post_form(_TOKEN, {"grant_type": "authorization_code", "client_id": client_id, "code": code,
                             "code_verifier": verifier, "redirect_uri": redirect, "resource": _RESOURCE})
    tokens = _read_json(req, deadline, "OpenAI authorization code exchange")
    received = time.time()
    scopes = _granted_scopes(tokens.get("scope"))
    token, ttl = _access_token(tokens)
    identity = tokens.get("id_token")
    if not _opaque(identity, 65_536):
        raise PlanAuthError("OpenAI did not return a usable ChatGPT plan session")
    claims = _verify_id_token(jwt, identity, client_id, nonce, deadline)
    subject = claims.get("sub")
    if saved is not None and subject != saved.subject:
        raise PlanAuthError("The authorized ChatGPT account does not match the saved registration")
    expiry = min(received + ttl, claims["exp"])
    if expiry <= time.time():
        raise PlanAuthError("The ChatGPT plan session expired during authorization")
    refresh = tokens.get("refresh_token")
    if not _opaque(refresh, 65_536):
        refresh = None
    if require_refresh and (refresh is None or "offline_access" not in scopes or not subject):
        raise PlanAuthError("The account did not grant renewable ChatGPT plan access")
    email = claims.get("email")
    if not isinstance(email, str) or not email or len(email) > 320 or not email.isprintable():
        email = None
    return PlanSession(token, expiry, refresh, client_id, subject, email, identity, scopes, host_id)


def refresh_plan(session: PlanSession, *, timeout: float = 30) -> PlanSession:
    """Rotate a renewable grant once. The caller serializes and saves the replacement."""
    if (not _valid_client(session.client_id) or not _opaque(session.refresh_token, 65_536)
            or not session.subject or not isinstance(session.scopes, (tuple, list))
            or not all(isinstance(scope, str) for scope in session.scopes) or "offline_access" not in session.scopes
            or not _PLAN_SCOPES.issubset(session.scopes)):
        raise PlanReauthorizationRequired("The saved ChatGPT session has no usable renewable grant")
    deadline = _deadline(timeout)
    req = _post_form(_TOKEN, {"grant_type": "refresh_token", "client_id": session.client_id,
                             "refresh_token": session.refresh_token, "resource": _RESOURCE})
    tokens = _read_json(req, deadline, "OpenAI ChatGPT plan refresh", refresh=True)
    received = time.time()
    try:
        scopes = _granted_scopes(tokens["scope"]) if "scope" in tokens else tuple(session.scopes)
        token, ttl = _access_token(tokens)
    except PlanAuthError:
        # A successful exchange may have consumed the saved rotating credential.
        raise PlanReauthorizationRequired("OpenAI did not return a usable replacement ChatGPT session") from None
    refresh = tokens.get("refresh_token")
    if (not _opaque(refresh, 65_536) or refresh == session.refresh_token or "offline_access" not in scopes):
        raise PlanReauthorizationRequired("OpenAI did not return a replacement ChatGPT renewal credential")
    return replace(session, access_token=token, expires_at=received + ttl, refresh_token=refresh, scopes=scopes)


def revoke_plan(session: PlanSession, *, timeout: float = 30) -> None:
    """Revoke the refresh credential using OpenAI's advertised revocation endpoint."""
    if not _valid_client(session.client_id) or not _opaque(session.refresh_token, 65_536):
        raise PlanAuthError("The saved ChatGPT session has no credential to revoke")
    deadline = _deadline(timeout)
    configuration = _read_json(request.Request(_DISCOVERY), deadline, "OpenAI endpoint discovery")
    endpoint = configuration.get("revocation_endpoint")
    try:
        if configuration.get("issuer") != _ISSUER or not _opaque(endpoint, 2048):
            raise ValueError
        target = parse.urlsplit(endpoint)
        if (target.scheme != "https" or target.netloc != "auth.openai.com" or not target.path.startswith("/")
                or target.path.startswith("//") or target.query or target.fragment):
            raise ValueError
    except ValueError:
        raise PlanAuthError("OpenAI did not advertise a trusted ChatGPT revocation endpoint") from None
    req = _post_form(endpoint, {"token": session.refresh_token, "token_type_hint": "refresh_token",
                                "client_id": session.client_id})
    opener = request.build_opener(_NoRedirect())
    for attempt in range(2):
        try:
            with opener.open(req, timeout=min(30.0, _remaining(deadline, "ChatGPT plan revocation"))) as response:
                if response.status == 200:
                    return
                raise PlanAuthError("ChatGPT plan revocation was not confirmed")
        except error.HTTPError as exc:
            exc.close()
            retryable = 500 <= exc.code <= 599
        except OSError:
            retryable = True
        if attempt == 0 and retryable and deadline - time.monotonic() > 0.5:
            time.sleep(0.5)
        else:
            break
    raise PlanAuthError("ChatGPT plan revocation was not confirmed") from None
