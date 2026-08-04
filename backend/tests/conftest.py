from __future__ import annotations

import os
from pathlib import Path

import pytest
from werkzeug.security import generate_password_hash


@pytest.fixture()
def app(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DATABASE_URL", "sqlite:///:memory:")
    monkeypatch.setenv("ADMIN_API_SECRET", "test-admin-secret")
    monkeypatch.setenv("HWID_PEPPER", "test-hwid-pepper")
    monkeypatch.setenv("ACTIVATION_KEY_PEPPER", "test-activation-pepper")
    monkeypatch.setenv("SESSION_TOKEN_PEPPER", "test-session-pepper")
    monkeypatch.setenv("API_LOG_FILE", str(tmp_path / "api_requests.jsonl"))
    monkeypatch.setenv("API_LOG_TO_DB", "false")
    monkeypatch.setenv("SESSION_LEASE_MINUTES", "20")
    monkeypatch.setenv("TRIAL_DURATION_MINUTES", "30")
    monkeypatch.setenv("STRIPE_SECRET_KEY", "sk_test_unit")
    monkeypatch.setenv("STRIPE_WEBHOOK_SECRET", "whsec_unit")
    monkeypatch.setenv("PUBLIC_FRONTEND_URL", "http://frontend.test")

    from app import create_app
    from app.extensions import db
    from app.models import User

    test_app = create_app()
    test_app.config.update(TESTING=True)

    with test_app.app_context():
        db.create_all()
        db.session.add(
            User(
                email="admin",
                password_hash=generate_password_hash("admin"),
                role="admin",
                is_active=True,
                email_confirmed=True,
            )
        )
        db.session.commit()

    yield test_app

    with test_app.app_context():
        db.session.remove()
        db.drop_all()


@pytest.fixture()
def client(app):
    return app.test_client()


@pytest.fixture()
def admin_headers():
    return {"X-Admin-Secret": os.environ.get("ADMIN_API_SECRET", "test-admin-secret")}


def json_of(response):
    return response.get_json()


def create_activation_key(client, admin_headers) -> str:
    response = client.post("/admin/add_key", json={"count": 1}, headers=admin_headers)
    assert response.status_code == 201
    return json_of(response)["activation_key"]


def web_login(client, email: str, password: str, confirm_email: str | None = None) -> tuple[str, dict]:
    response = client.post(
        "/web/auth/login",
        json={
            "email": email,
            "confirm_email": confirm_email if confirm_email is not None else email,
            "password": password,
        },
    )
    assert response.status_code == 200
    payload = json_of(response)
    return payload["access_token"], payload["user"]
