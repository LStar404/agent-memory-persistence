import base64
import hashlib
import io
import json
import time
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from experience_loops import plan_auth


def test_authorization_url_binds_the_loopback_callback_and_pkce():
    redirect = "http://127.0.0.1:34567/auth/callback"
    verifier = "verifier-for-the-test"
    url = urlsplit(plan_auth._authorization_url("urn:uuid:host", redirect, "state", "nonce", verifier))
    params = {key: values[0] for key, values in parse_qs(url.query).items()}
    expected = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
    assert (url.scheme, url.netloc, url.path) == ("https", "auth.openai.com", "/api/accounts/authorize")
    assert params["redirect_uri"] == redirect
    assert params["client_id"] == "dynamic_agent_client"
    assert params["agent_name_hint"] == "Experience Loops"
    assert params["resource"] == "https://api.openai.com/v1"
    assert {"openid", "resource.invoke", "chatgpt.tokens.use.direct"} <= set(params["scope"].split())
    assert (params["state"], params["nonce"]) == ("state", "nonce")
    assert (params["code_challenge_method"], params["code_challenge"]) == ("S256", expected)
    assert verifier not in url.geturl()


def test_callback_ignores_wrong_requests_and_rejects_ambiguous_registration():
    callback = plan_auth._callback_result
    assert callback("/auth/callback?state=match&code=x&client_id=oaiapp_issued", "match") == ("x", "oaiapp_issued")
    assert callback("/elsewhere?state=match&code=x&client_id=oaiapp_issued", "match") is None
    assert callback("/auth/callback?state=wrong&error=access_denied", "match") is None
    assert callback("/auth/callback?state=match&state=duplicate&code=x&client_id=oaiapp_issued", "match") is None
    for target in ("/auth/callback?state=match&code=x",
                   "/auth/callback?state=match&code=x&client_id=dynamic_agent_client",
                   "/auth/callback?state=match&code=x&code=y&client_id=oaiapp_issued"):
        with pytest.raises(plan_auth.PlanAuthError, match="issued client identifier"):
            callback(target, "match")
    with pytest.raises(plan_auth.PlanAuthError, match="declined or unavailable"):
        callback("/auth/callback?state=match&error=access_denied", "match")


def _saved_session():
    return plan_auth.PlanSession(
        "private-access", time.time() - 60, "private-refresh", "oaiapp_issued", "private-subject",
        "account@example.invalid", "private-id-token", ("offline_access", "resource.invoke",
                                                         "chatgpt.tokens.use.direct"),
    )


def test_reauthorization_manual_link_omits_hints_and_callback_binds_client():
    session = _saved_session()
    url = plan_auth._authorization_url("urn:uuid:host", "http://127.0.0.1:34567/auth/callback", "state", "nonce",
                                      "verifier", saved=session, include_hints=False)
    params = parse_qs(urlsplit(url).query)
    assert params["client_id"] == ["oaiapp_issued"]
    assert "agent_name_hint" not in params and "id_token_hint" not in params and "login_hint" not in params
    assert "private-" not in url and "example.invalid" not in url
    callback = plan_auth._callback_result
    assert callback("/auth/callback?state=match&code=x", "match", session.client_id) == ("x", "oaiapp_issued")
    with pytest.raises(plan_auth.PlanAuthError, match="issued client identifier"):
        callback("/auth/callback?state=match&code=x&client_id=oaiapp_other", "match", session.client_id)


def test_remembered_authorization_requires_scope_refresh_and_matching_identity(tmp_path, monkeypatch):
    saved = _saved_session()
    presenter = lambda _: None
    state = {"sub": saved.subject, "email": saved.email}
    tokens = {"scope": " ".join(saved.scopes), "access_token": "new-access", "refresh_token": "new-refresh",
              "id_token": "new-id", "token_type": "Bearer", "expires_in": 3600}
    monkeypatch.setattr(plan_auth, "_jwt_library", object)
    monkeypatch.setattr(plan_auth, "_read_json", lambda *_: tokens)
    monkeypatch.setattr(plan_auth, "_verify_id_token", lambda *_: {**state, "exp": int(time.time()) + 3600})

    def callback(*_args, present_url, saved):
        assert present_url is presenter
        return "one-time-code", saved.client_id, "http://127.0.0.1:34567/auth/callback"

    monkeypatch.setattr(plan_auth, "_browser_callback", callback)
    options = {"saved": saved, "present_url": presenter, "require_refresh": True}
    path = tmp_path / "host.txt"
    session = plan_auth.authorize_plan(path, **options)
    assert (session.client_id, session.subject, session.email) == (saved.client_id, saved.subject, saved.email)
    assert session.refresh_token == "new-refresh" and session.id_token == "new-id"
    assert session.host_id == path.read_text(encoding="ascii").strip()
    assert all(value not in repr(session) for value in ("new-refresh", "new-id", saved.subject, saved.email))

    state["sub"] = "different-subject"
    with pytest.raises(plan_auth.PlanAuthError, match="does not match the saved registration"):
        plan_auth.authorize_plan(path, **options)
    state["sub"] = saved.subject
    tokens["scope"] = "resource.invoke chatgpt.tokens.use.direct"
    with pytest.raises(plan_auth.PlanAuthError, match="did not grant renewable"):
        plan_auth.authorize_plan(path, **options)
    tokens["scope"] = " ".join(saved.scopes)
    del tokens["refresh_token"]
    with pytest.raises(plan_auth.PlanAuthError, match="did not grant renewable"):
        plan_auth.authorize_plan(path, **options)


def test_refresh_uses_saved_client_and_rotates_credentials_without_scope_parameter(monkeypatch):
    saved = _saved_session()
    tokens = {"access_token": "replacement-access", "refresh_token": "replacement-refresh",
              "expires_in": 3600, "token_type": "Bearer"}

    def exchange(req, deadline, operation, *, refresh):
        assert req.full_url == "https://auth.openai.com/api/accounts/oauth/token"
        assert req.get_method() == "POST" and refresh is True
        assert parse_qs(req.data.decode()) == {
            "grant_type": ["refresh_token"], "client_id": [saved.client_id],
            "refresh_token": [saved.refresh_token], "resource": ["https://api.openai.com/v1"],
        }
        return tokens

    monkeypatch.setattr(plan_auth, "_read_json", exchange)
    renewed = plan_auth.refresh_plan(saved)
    assert renewed.access_token == "replacement-access" and renewed.refresh_token == "replacement-refresh"
    assert renewed.expires_at > time.time() + 3500
    assert (renewed.subject, renewed.client_id, renewed.scopes, renewed.id_token) == (
        saved.subject, saved.client_id, saved.scopes, saved.id_token,
    )
    assert saved.refresh_token == "private-refresh"
    tokens["refresh_token"] = saved.refresh_token
    with pytest.raises(plan_auth.PlanAuthError, match="replacement ChatGPT renewal credential"):
        plan_auth.refresh_plan(saved)


@pytest.mark.parametrize(("status", "code", "exception"), [
    (400, "invalid_grant", plan_auth.PlanReauthorizationRequired),
    (401, "refresh_token_reused", plan_auth.PlanReauthorizationRequired),
    (400, "invalid_client", plan_auth.PlanAuthError),
    (429, "invalid_grant", plan_auth.PlanAuthError),
    (503, "invalid_grant", plan_auth.PlanAuthError),
])
def test_refresh_classifies_only_confirmed_terminal_errors_and_redacts_bodies(monkeypatch, status, code, exception):
    class Opener:
        def open(self, req, timeout):
            body = json.dumps({"error": code, "error_description": "private-refresh"}).encode()
            raise HTTPError(req.full_url, status, "private-refresh", {}, io.BytesIO(body))

    monkeypatch.setattr(plan_auth.request, "build_opener", lambda *_: Opener())
    with pytest.raises(exception) as caught:
        plan_auth.refresh_plan(_saved_session())
    assert type(caught.value) is exception
    assert "private-refresh" not in str(caught.value)


def test_revocation_uses_verified_discovery_and_does_not_follow_redirects(monkeypatch):
    saved = _saved_session()
    endpoint = "https://auth.openai.com/api/accounts/oauth/revoke"
    configuration = {"issuer": "https://auth.openai.com", "revocation_endpoint": endpoint}
    posted = []

    def discovery(req, *_args):
        assert req.full_url == "https://auth.openai.com/.well-known/openid-configuration"
        return configuration

    class EmptyResponse(io.BytesIO):
        status = 200

    class Opener:
        def open(self, req, timeout):
            posted.append(req)
            assert req.full_url == endpoint and req.get_method() == "POST"
            assert parse_qs(req.data.decode()) == {
                "token": [saved.refresh_token], "token_type_hint": ["refresh_token"], "client_id": [saved.client_id],
            }
            if len(posted) == 1:
                raise URLError("private-refresh")
            return EmptyResponse()

    def make_opener(handler):
        assert handler.redirect_request(None, None, 302, "", {}, "https://elsewhere.invalid") is None
        return Opener()

    monkeypatch.setattr(plan_auth, "_read_json", discovery)
    monkeypatch.setattr(plan_auth.request, "build_opener", make_opener)
    monkeypatch.setattr(plan_auth.time, "sleep", lambda *_: None)
    plan_auth.revoke_plan(saved)
    assert len(posted) == 2
    configuration["revocation_endpoint"] = "https://elsewhere.invalid/revoke"
    with pytest.raises(plan_auth.PlanAuthError, match="trusted ChatGPT revocation endpoint"):
        plan_auth.revoke_plan(saved)
    assert len(posted) == 2


def test_token_exchange_uses_issued_client_and_keeps_bearer_in_memory(tmp_path, monkeypatch):
    host_file = tmp_path / "host.txt"
    redirect = "http://127.0.0.1:39511/auth/callback"
    shared = {}
    jwt = object()
    monkeypatch.setattr(plan_auth, "_jwt_library", lambda: jwt)

    def callback(host, state, nonce, verifier, deadline):
        assert host == host_file.read_text(encoding="ascii").strip()
        assert len({state, nonce, verifier}) == 3
        shared.update(nonce=nonce, verifier=verifier, deadline=deadline)
        return "one-time-code", "oaiapp_issued", redirect

    def exchange(req, deadline, operation):
        assert req.full_url == "https://auth.openai.com/api/accounts/oauth/token"
        assert req.get_method() == "POST"
        assert parse_qs(req.data.decode()) == {"grant_type": ["authorization_code"], "client_id": ["oaiapp_issued"],
                                              "code": ["one-time-code"], "code_verifier": [shared["verifier"]],
                                              "redirect_uri": [redirect], "resource": ["https://api.openai.com/v1"]}
        assert deadline == shared["deadline"]
        return {"scope": "resource.invoke chatgpt.tokens.use.direct", "access_token": "private-access-token",
                "token_type": "Bearer", "id_token": "private-id-token", "refresh_token": "private-refresh-token",
                "expires_in": 3600}

    expiry = int(time.time()) + 120

    def verify(library, identity, client_id, nonce, deadline):
        assert library is jwt
        assert (identity, client_id, nonce, deadline) == ("private-id-token", "oaiapp_issued", shared["nonce"], shared["deadline"])
        return {"exp": expiry}

    monkeypatch.setattr(plan_auth, "_browser_callback", callback)
    monkeypatch.setattr(plan_auth, "_read_json", exchange)
    monkeypatch.setattr(plan_auth, "_verify_id_token", verify)
    session = plan_auth.authorize_plan(host_file)
    assert session.access_token == "private-access-token"
    assert session.expires_at == expiry
    assert "private-" not in repr(session)
    assert list(tmp_path.iterdir()) == [host_file]
    saved = host_file.read_text(encoding="ascii").strip()
    assert saved.startswith("urn:uuid:") and plan_auth._host_id(host_file) == saved
    assert "private-" not in saved


def test_consent_without_plan_scope_cannot_produce_a_session(tmp_path, monkeypatch):
    monkeypatch.setattr(plan_auth, "_jwt_library", object)
    monkeypatch.setattr(plan_auth, "_browser_callback", lambda *_: ("code", "oaiapp_issued", "http://127.0.0.1:1234/auth/callback"))
    monkeypatch.setattr(plan_auth, "_read_json", lambda *_: {"scope": "openid resource.invoke", "access_token": "secret"})
    monkeypatch.setattr(plan_auth, "_verify_id_token", lambda *_: pytest.fail("Plan usage was not granted"))
    with pytest.raises(plan_auth.PlanAuthError, match="did not grant ChatGPT plan usage") as caught:
        plan_auth.authorize_plan(tmp_path / "host.txt")
    assert "secret" not in str(caught.value)


def test_id_token_is_signed_for_this_registration_and_nonce(monkeypatch):
    jwt = pytest.importorskip("jwt")
    rsa = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.rsa")
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk.update(kid="official-key", use="sig", alg="RS256")

    def read_keys(req, *_args):
        assert req.full_url == "https://auth.openai.com/.well-known/jwks.json"
        return {"keys": [jwk]}

    monkeypatch.setattr(plan_auth, "_read_json", read_keys)
    now = int(time.time())
    claims = {"iss": "https://auth.openai.com", "aud": "oaiapp_issued", "sub": "opaque",
              "iat": now - 1, "exp": now + 60, "nonce": "expected"}
    token = jwt.encode(claims, key, algorithm="RS256", headers={"kid": "official-key"})
    deadline = time.monotonic() + 10
    assert plan_auth._verify_id_token(jwt, token, "oaiapp_issued", "expected", deadline) == claims
    for client_id, nonce in (("oaiapp_other", "expected"), ("oaiapp_issued", "wrong")):
        with pytest.raises(plan_auth.PlanAuthError, match="ID token verification failed"):
            plan_auth._verify_id_token(jwt, token, client_id, nonce, deadline)
    different_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    forged = jwt.encode(claims, different_key, algorithm="RS256", headers={"kid": "official-key"})
    with pytest.raises(plan_auth.PlanAuthError, match="ID token verification failed"):
        plan_auth._verify_id_token(jwt, forged, "oaiapp_issued", "expected", deadline)
