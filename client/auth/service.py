from __future__ import annotations

import platform
from dataclasses import replace
from typing import Optional

from client.auth.backend_client import BackendAuthClient, BackendAuthError
from client.auth.hwid import get_hwid
from client.auth.session_store import SessionData, SessionStore


class AuthService:
    def __init__(self, base_url: str, *, transport=None, store=None, hwid=None):
        self.client = BackendAuthClient(base_url=base_url, transport=transport)
        self.store = store if store is not None else SessionStore()
        self.hwid = hwid if hwid is not None else get_hwid()

    @property
    def device_label(self) -> str:
        return platform.node().strip() or platform.system()

    def restore_session(self) -> Optional[SessionData]:
        session = self.store.load()
        if session is None:
            return None
        return self.validate_session(session)

    def validate_session(self, session: SessionData) -> Optional[SessionData]:
        try:
            result = self.client.validate(session, self.hwid)
        except BackendAuthError:
            self.store.clear()
            return None
        fresh = replace(
            session,
            email=result.email,
            expires_at=result.expires_at,
            license_type=result.license_type,
            license_expires_at=result.license_expires_at,
            heartbeat_interval_seconds=result.heartbeat_interval_seconds,
        )
        self.store.save(fresh)
        return fresh

    def login(self, email: str, password: str) -> SessionData:
        session = self.client.login(email=email, password=password, hwid=self.hwid)
        self.store.save(session)
        return session

    def register_and_login(self, email: str, password: str, activation_key: str) -> SessionData:
        self.client.register(
            email=email,
            password=password,
            hwid=self.hwid,
            activation_key=activation_key,
            device_label=self.device_label,
        )
        return self.login(email=email, password=password)

    def start_trial(self, email: str, password: str) -> SessionData:
        session = self.client.register_trial(
            email=email,
            password=password,
            hwid=self.hwid,
            device_label=self.device_label,
        )
        self.store.save(session)
        return session

    def logout(self) -> None:
        session = self.store.load()
        if session is not None:
            try:
                self.client.logout(session.access_token)
            except BackendAuthError:
                pass
        self.store.clear()
