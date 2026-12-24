"""Development only. Never read or persist real credentials."""
import json
from datetime import datetime, timedelta, timezone
from urllib.request import Request

from client.auth.service import AuthService


class MemoryStore:
    session = None

    def load(self):
        return self.session

    def save(self, session):
        self.session = session

    def clear(self):
        self.session = None


class StubTransport:
    def __init__(self):
        self.session = None
        self.expires = None

    def send(self, request: Request) -> tuple[int, bytes]:
        status, response = self._respond(request)
        return status, json.dumps(response).encode()

    def _respond(self, request):
        path = request.selector
        payload = json.loads(request.data or b"{}")
        now = datetime.now(timezone.utc)
        if path == "/health":
            return 200, {"ok": True}
        if path in ("/auth/register", "/auth/login", "/auth/register_trial"):
            email = payload.get("email", "").strip()
            if "@" not in email or not payload.get("password") or payload["password"] == "reject":
                return 401, {"error": "Invalid demo credentials"}
            if path == "/auth/register":
                if not payload.get("activation_key"):
                    return 400, {"error": "Missing activation key"}
                return 201, {"ok": True}
            trial = path == "/auth/register_trial"
            self.expires = now + timedelta(minutes=30 if trial else 1440)
            self.session = {
                "ok": True, "email": email, "user_id": "demo", "access_token": "offline",
                "expires_at": self.expires.isoformat(),
                "license": {"type": "trial" if trial else "offline",
                            "expires_at": self.expires.isoformat() if trial else None},
            }
            return 200, self.session
        if not self.session or request.get_header("Authorization") != "Bearer offline" or now >= self.expires:
            return 401, {"error": "Session expired"}
        if path == "/auth/heartbeat":
            return 200, self.session
        if path == "/auth/logout":
            self.session = None
            return 200, {"ok": True}
        return 404, {"error": "Unknown endpoint"}


def offline_service():
    return AuthService("https://offline.invalid", transport=StubTransport(),
                       store=MemoryStore(), hwid="offline")
