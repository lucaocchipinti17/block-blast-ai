from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Optional
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from client.auth.session_store import SessionData


class BackendAuthError(RuntimeError):
    def __init__(self, message: str, status_code: int = 0):
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class ValidationResult:
    email: str
    expires_at: str
    user_id: str
    license_type: str = ""
    license_expires_at: str = ""
    heartbeat_interval_seconds: int = 900


class BackendAuthClient:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def register(
        self,
        *,
        email: str,
        password: str,
        hwid: str,
        activation_key: str,
        device_label: Optional[str] = None,
    ) -> dict[str, Any]:
        payload = {
            "email": email,
            "password": password,
            "hwid": hwid,
            "activation_key": activation_key,
            "device_label": device_label or None,
        }
        return self._request("POST", "/auth/register", payload=payload)

    def login(self, *, email: str, password: str, hwid: str) -> SessionData:
        payload = {
            "email": email,
            "password": password,
            "hwid": hwid,
        }
        response = self._request("POST", "/auth/login", payload=payload)
        return self._session_from_response(email=email, response=response)

    def register_trial(
        self,
        *,
        email: str,
        password: str,
        hwid: str,
        device_label: Optional[str] = None,
    ) -> SessionData:
        payload = {
            "email": email,
            "password": password,
            "hwid": hwid,
            "device_label": device_label or None,
        }
        response = self._request("POST", "/auth/register_trial", payload=payload)
        return self._session_from_response(email=email, response=response)

    def validate(self, session: SessionData, hwid: str) -> ValidationResult:
        response = self._request(
            "POST",
            "/auth/heartbeat",
            payload={"hwid": hwid},
            token=session.access_token,
        )
        license_payload = response.get("license") if isinstance(response.get("license"), dict) else {}
        return ValidationResult(
            email=str(response["email"]),
            expires_at=str(response["expires_at"]),
            user_id=str(response["user_id"]),
            license_type=str(license_payload.get("type", "")),
            license_expires_at=str(license_payload.get("expires_at", "") or ""),
            heartbeat_interval_seconds=int(response.get("heartbeat_interval_seconds", 900) or 900),
        )

    def logout(self, access_token: str) -> dict[str, Any]:
        return self._request("POST", "/auth/logout", token=access_token)

    def _request(
        self,
        method: str,
        path: str,
        payload: Optional[dict[str, Any]] = None,
        token: Optional[str] = None,
    ) -> dict[str, Any]:
        body = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            body = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if token:
            headers["Authorization"] = f"Bearer {token}"

        req = Request(
            url=f"{self.base_url}{path}",
            data=body,
            method=method.upper(),
            headers=headers,
        )

        try:
            with urlopen(req, timeout=10) as response:
                raw = response.read().decode("utf-8")
                data = json.loads(raw) if raw else {}
        except HTTPError as exc:
            raise self._to_error(exc) from exc
        except URLError as exc:
            raise BackendAuthError(f"Could not reach auth server: {exc.reason}") from exc
        except json.JSONDecodeError as exc:
            raise BackendAuthError("Auth server returned invalid JSON.") from exc

        if not isinstance(data, dict):
            raise BackendAuthError("Auth server returned an invalid response.")
        if data.get("ok") is False:
            raise BackendAuthError(str(data.get("error", "Auth request failed.")))
        return data

    def _session_from_response(self, *, email: str, response: dict[str, Any]) -> SessionData:
        license_payload = response.get("license") if isinstance(response.get("license"), dict) else {}
        return SessionData(
            email=str(email).strip().lower(),
            access_token=str(response["access_token"]),
            expires_at=str(response["expires_at"]),
            license_type=str(license_payload.get("type", "")),
            license_expires_at=str(license_payload.get("expires_at", "") or ""),
            heartbeat_interval_seconds=int(response.get("heartbeat_interval_seconds", 900) or 900),
        )

    def _to_error(self, exc: HTTPError) -> BackendAuthError:
        status = getattr(exc, "code", 0) or 0
        try:
            payload = json.loads(exc.read().decode("utf-8"))
        except Exception:  # noqa: BLE001
            payload = None
        if isinstance(payload, dict):
            message = str(payload.get("error") or payload.get("message") or f"HTTP {status}")
        else:
            message = f"HTTP {status}"
        return BackendAuthError(message, status_code=status)
