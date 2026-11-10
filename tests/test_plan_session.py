from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace

import pytest

from experience_loops import plan_session
from experience_loops.plan_auth import PlanAuthError, PlanReauthorizationRequired, PlanSession


class MemoryVault:
    def __init__(self, path):
        self.path = path
        self.record = None
        self.in_lock = False

    @contextmanager
    def locked(self):
        assert not self.in_lock
        self.in_lock = True
        try:
            yield
        finally:
            self.in_lock = False

    def load(self):
        assert self.in_lock
        return self.record

    def save(self, record):
        assert self.in_lock
        self.record = record


@pytest.fixture
def session(tmp_path, monkeypatch):
    clock = SimpleNamespace(time=lambda: 1_000)
    monkeypatch.setattr(plan_session, "time", clock)
    vault = MemoryVault(tmp_path / "plan.dpapi")
    current = PlanSession("access-a", 1_500, refresh_token="refresh-a", client_id="app-id",
                          subject="account-a", id_token="signed-identity",
                          scopes=("resource.invoke", "chatgpt.tokens.use.direct"))
    return plan_session.RememberedPlan(vault), vault, current, clock


def test_bootstrap_and_cross_process_style_reuse_then_rotate_under_lock(session, monkeypatch):
    remembered, vault, first, clock = session
    rotated = replace(first, access_token="access-b", refresh_token="refresh-b", expires_at=2_000)
    calls = []

    def authorize(path, **kwargs):
        assert vault.in_lock and path == vault.path.with_name("chatgpt-plan-host-id")
        assert kwargs["require_refresh"] and kwargs["saved"] is None
        calls.append("authorize")
        return first

    def refresh(previous):
        assert vault.in_lock and previous == first
        calls.append("refresh")
        return rotated

    monkeypatch.setattr(plan_session, "authorize_plan", authorize)
    monkeypatch.setattr(plan_session, "refresh_plan", refresh)
    assert remembered.get(sign_in=True) == first
    later = plan_session.RememberedPlan(vault)
    assert later.get(sign_in=True) == first
    clock.time = lambda: 1_450
    assert later.get(expected=("app-id", "account-a")) == rotated
    assert remembered.get() == rotated
    assert calls == ["authorize", "refresh"]


def test_transient_refresh_failure_does_not_clear_or_open_browser(session, monkeypatch):
    remembered, vault, first, clock = session
    monkeypatch.setattr(plan_session, "authorize_plan", lambda *args, **kwargs: first)
    remembered.get(sign_in=True)
    saved = vault.record
    clock.time = lambda: 1_600

    def fail(_session):
        raise PlanAuthError("Temporary OAuth failure")

    monkeypatch.setattr(plan_session, "refresh_plan", fail)
    with pytest.raises(PlanAuthError, match="Temporary OAuth failure"):
        remembered.get(sign_in=True)
    assert vault.record is saved


def test_reconnect_preserves_current_grant_until_confirmation(session, monkeypatch):
    remembered, vault, first, _ = session
    monkeypatch.setattr(plan_session, "authorize_plan", lambda *args, **kwargs: first)
    remembered.get(sign_in=True)
    saved_record = vault.record
    replacement = replace(first, access_token="access-b", refresh_token="refresh-b")
    presented = []

    def declined(_path, *, saved, present_url, require_refresh, **_kwargs):
        assert vault.in_lock and saved == first and require_refresh
        present_url("https://auth.openai.com/example")
        raise PlanAuthError("Authorization declined")

    monkeypatch.setattr(plan_session, "authorize_plan", declined)
    with pytest.raises(PlanAuthError, match="declined"):
        remembered.reconnect(present_url=presented.append)
    assert vault.record is saved_record and len(presented) == 1

    monkeypatch.setattr(plan_session, "authorize_plan", lambda *args, **kwargs: replacement)
    assert remembered.reconnect(present_url=presented.append) == replacement
    assert remembered.get() == replacement


def test_terminal_refresh_requires_explicit_sign_in_and_keeps_account_binding(session, monkeypatch):
    remembered, vault, first, clock = session
    monkeypatch.setattr(plan_session, "authorize_plan", lambda *args, **kwargs: first)
    remembered.get(sign_in=True)
    clock.time = lambda: 1_600

    def expired(_session):
        raise PlanReauthorizationRequired("Expired")

    monkeypatch.setattr(plan_session, "refresh_plan", expired)
    with pytest.raises(PlanAuthError, match="account changed"):
        remembered.get(expected=("app-id", "other-account"))
    with pytest.raises(PlanReauthorizationRequired):
        remembered.get(expected=("app-id", "account-a"))
    assert not vault.record["session"]["access_token"]
    assert vault.record["session"]["refresh_token"] is None
    assert vault.record["session"]["client_id"] == first.client_id

    def authorize(_path, *, saved, **kwargs):
        assert saved.client_id == first.client_id and saved.subject == first.subject
        assert saved.refresh_token is None
        return replace(first, expires_at=2_000)

    monkeypatch.setattr(plan_session, "authorize_plan", authorize)
    assert remembered.get(sign_in=True).expires_at == 2_000


@pytest.mark.parametrize("revoked", [True, False])
def test_signout_removes_tokens_even_if_server_cannot_confirm(session, monkeypatch, revoked):
    remembered, vault, first, _ = session
    monkeypatch.setattr(plan_session, "authorize_plan", lambda *args, **kwargs: first)
    remembered.get(sign_in=True)

    def revoke(previous):
        assert previous == first and vault.in_lock
        if not revoked:
            raise PlanAuthError("A network failure")

    monkeypatch.setattr(plan_session, "revoke_plan", revoke)
    if revoked:
        assert remembered.sign_out()
    else:
        with pytest.raises(PlanAuthError, match="Signed out locally"):
            remembered.sign_out()
    assert not remembered.sign_out()
    assert not vault.record["session"]["access_token"]
    assert vault.record["session"]["refresh_token"] is None
    assert vault.record["session"]["id_token"] is None
