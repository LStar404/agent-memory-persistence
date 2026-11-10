"""A renewable, account-bound ChatGPT plan session on this Windows user."""

from __future__ import annotations

from dataclasses import asdict, replace
import math
import time

from .plan_auth import PlanAuthError, PlanReauthorizationRequired, PlanSession, authorize_plan, refresh_plan, revoke_plan
from .plan_vault import PlanVault


class RememberedPlan:
    def __init__(self, vault: PlanVault):
        self.vault = vault
        self.host_id_path = vault.path.with_name("chatgpt-plan-host-id")

    def _load(self) -> PlanSession | None:
        record = self.vault.load()
        if record is None:
            return None
        try:
            if record["version"] != 1:
                raise ValueError
            session = PlanSession(**record["session"])
            if (not session.client_id or not session.subject
                    or not isinstance(session.expires_at, (int, float)) or not math.isfinite(session.expires_at)
                    or not isinstance(session.scopes, (tuple, list))
                    or not {"resource.invoke", "chatgpt.tokens.use.direct"} <= set(session.scopes)):
                raise ValueError
            return session
        except (KeyError, TypeError, ValueError, OverflowError):
            raise PlanAuthError("The saved ChatGPT plan session is invalid") from None

    def _save(self, session: PlanSession):
        self.vault.save({"version": 1, "session": asdict(session)})

    def _authorize(self, saved, present_url) -> PlanSession:
        session = authorize_plan(self.host_id_path, timeout=600 if present_url is not None else 180,
                                 present_url=present_url, saved=saved, require_refresh=True)
        self._save(session)
        return session

    def get(self, *, sign_in=False, present_url=None, expected=None) -> PlanSession:
        """Serialize renewal and bind all calls in a run to the same registration."""
        with self.vault.locked():
            session = self._load()
            if expected is not None and (session is None or (session.client_id, session.subject) != expected):
                raise PlanAuthError("The saved ChatGPT account changed during this experiment")
            if session is not None and session.access_token and session.expires_at > time.time() + 60:
                return session
            if session is not None and session.refresh_token:
                try:
                    session = refresh_plan(session)
                except PlanReauthorizationRequired:
                    session = replace(session, access_token="", refresh_token=None, expires_at=0)
                    self._save(session)
                else:
                    self._save(session)
                    return session
            if not sign_in:
                raise PlanReauthorizationRequired("ChatGPT plan access needs a fresh browser sign-in")
            return self._authorize(session, present_url)

    def reconnect(self, *, present_url) -> PlanSession:
        """Replace the current grant only after a successful fresh browser sign-in."""
        with self.vault.locked():
            return self._authorize(self._load(), present_url)

    def sign_out(self) -> bool:
        with self.vault.locked():
            session = self._load()
            if session is None or not (session.access_token or session.refresh_token or session.id_token):
                return False
            signed_out = replace(session, access_token="", refresh_token=None, id_token=None, expires_at=0)
            try:
                if session.refresh_token:
                    revoke_plan(session)
            except PlanAuthError:
                self._save(signed_out)
                raise PlanAuthError("Signed out locally. OpenAI did not confirm revocation. "
                                    "Disconnect Experience Loops in ChatGPT Settings.") from None
            self._save(signed_out)
            return True
