from __future__ import annotations

from datetime import timedelta

from .conftest import create_activation_key, json_of


def test_trial_is_single_use_per_hwid(client):
    first = client.post(
        "/auth/register_trial",
        json={"email": "trial1@example.com", "password": "StrongPass123!", "hwid": "MAC-1"},
    )
    assert first.status_code == 201

    second = client.post(
        "/auth/register_trial",
        json={"email": "trial2@example.com", "password": "StrongPass123!", "hwid": "MAC-1"},
    )
    assert second.status_code == 403
    assert "already been used" in json_of(second)["error"]


def test_paid_registration_login_heartbeat_and_logout(client, admin_headers):
    activation_key = create_activation_key(client, admin_headers)

    registered = client.post(
        "/auth/register",
        json={
            "email": "paid@example.com",
            "password": "StrongPass123!",
            "hwid": "MAC-PAID-1",
            "activation_key": activation_key,
            "device_label": "MacBook",
        },
    )
    assert registered.status_code == 201

    login = client.post(
        "/auth/login",
        json={"email": "paid@example.com", "password": "StrongPass123!", "hwid": "MAC-PAID-1"},
    )
    assert login.status_code == 200
    login_payload = json_of(login)
    token = login_payload["access_token"]
    original_expiry = login_payload["expires_at"]

    heartbeat = client.post(
        "/auth/heartbeat",
        json={"hwid": "MAC-PAID-1"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert heartbeat.status_code == 200
    assert json_of(heartbeat)["expires_at"] >= original_expiry

    logout = client.post("/auth/logout", headers={"Authorization": f"Bearer {token}"})
    assert logout.status_code == 200

    after_logout = client.post(
        "/auth/heartbeat",
        json={"hwid": "MAC-PAID-1"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert after_logout.status_code == 401


def test_single_device_license_blocks_concurrent_second_machine(client, admin_headers, app):
    from app.extensions import db
    from app.models import Device, User
    from app.routes import _hash_hwid

    activation_key = create_activation_key(client, admin_headers)
    response = client.post(
        "/auth/register",
        json={
            "email": "single@example.com",
            "password": "StrongPass123!",
            "hwid": "MAC-A",
            "activation_key": activation_key,
        },
    )
    assert response.status_code == 201

    first_login = client.post(
        "/auth/login",
        json={"email": "single@example.com", "password": "StrongPass123!", "hwid": "MAC-A"},
    )
    assert first_login.status_code == 200

    with app.app_context():
        user = User.query.filter_by(email="single@example.com").one()
        db.session.add(
            Device(
                user_id=user.id,
                hwid_hash=_hash_hwid("MAC-B"),
                device_label="Second Mac",
            )
        )
        db.session.commit()

    second_login = client.post(
        "/auth/login",
        json={"email": "single@example.com", "password": "StrongPass123!", "hwid": "MAC-B"},
    )
    assert second_login.status_code == 409
    assert "another machine" in json_of(second_login)["error"]


def test_expired_trial_blocks_heartbeat(client, app):
    from app.extensions import db
    from app.models import AuthSession, License, TrialActivation, utcnow

    started = client.post(
        "/auth/register_trial",
        json={"email": "expire@example.com", "password": "StrongPass123!", "hwid": "MAC-EXP"},
    )
    assert started.status_code == 201
    token = json_of(started)["access_token"]

    with app.app_context():
        past = utcnow() - timedelta(minutes=1)
        License.query.filter_by(license_type="trial").one().expires_at = past
        TrialActivation.query.one().expires_at = past
        AuthSession.query.one().lease_expires_at = utcnow() + timedelta(minutes=10)
        db.session.commit()

    heartbeat = client.post(
        "/auth/heartbeat",
        json={"hwid": "MAC-EXP"},
        headers={"Authorization": f"Bearer {token}"},
    )
    assert heartbeat.status_code == 403
