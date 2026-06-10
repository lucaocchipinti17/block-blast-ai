from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

try:
    import keyring
except Exception:  # noqa: BLE001
    keyring = None


SERVICE_NAME = "blockblast_solver"
SESSION_USERNAME = "session"


@dataclass(frozen=True)
class SessionData:
    email: str
    access_token: str
    expires_at: str
    license_type: str = ""
    license_expires_at: str = ""
    heartbeat_interval_seconds: int = 900


class SessionStore:
    def __init__(self, app_name: str = "BlockBlastSolver"):
        self.app_name = app_name

    def load(self) -> Optional[SessionData]:
        raw = self._read()
        if not raw:
            return None
        try:
            payload = json.loads(raw)
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None
        token = str(payload.get("access_token", "")).strip()
        email = str(payload.get("email", "")).strip().lower()
        expires_at = str(payload.get("expires_at", "")).strip()
        if not token or not email or not expires_at:
            return None
        return SessionData(
            email=email,
            access_token=token,
            expires_at=expires_at,
            license_type=str(payload.get("license_type", "")).strip(),
            license_expires_at=str(payload.get("license_expires_at", "")).strip(),
            heartbeat_interval_seconds=int(payload.get("heartbeat_interval_seconds", 900) or 900),
        )

    def save(self, session: SessionData) -> None:
        payload = json.dumps(asdict(session))
        self._write(payload)

    def clear(self) -> None:
        if keyring is not None:
            try:
                keyring.delete_password(SERVICE_NAME, SESSION_USERNAME)
            except Exception:  # noqa: BLE001
                pass
        path = self._fallback_path()
        try:
            path.unlink()
        except FileNotFoundError:
            pass

    def _read(self) -> str:
        if keyring is not None:
            try:
                value = keyring.get_password(SERVICE_NAME, SESSION_USERNAME)
            except Exception:  # noqa: BLE001
                value = None
            if value:
                return value

        path = self._fallback_path()
        try:
            return path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return ""

    def _write(self, payload: str) -> None:
        if keyring is not None:
            try:
                keyring.set_password(SERVICE_NAME, SESSION_USERNAME, payload)
                return
            except Exception:  # noqa: BLE001
                pass

        path = self._fallback_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(payload, encoding="utf-8")
        os.chmod(path, 0o600)

    def _fallback_path(self) -> Path:
        if os.name == "posix" and "HOME" in os.environ:
            if os.uname().sysname == "Darwin":
                return Path.home() / "Library" / "Application Support" / self.app_name / "session.json"
            return Path.home() / ".config" / self.app_name / "session.json"
        return Path.cwd() / ".blockblast_session.json"
