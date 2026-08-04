from __future__ import annotations

from .conftest import json_of, web_login


def _fake_stripe_checkout(session_id: str = "cs_test_unit_123"):
    def _create(**_kwargs):
        return {
            "id": session_id,
            "url": f"https://checkout.stripe.test/pay/{session_id}",
        }

    return _create


def test_web_login_auto_creates_user_and_me_returns_session(client):
    token, user = web_login(client, "buyer@example.com", "StrongPass123!", "buyer@example.com")

    assert user["email"] == "buyer@example.com"
    assert user["role"] == "user"
    assert user["email_confirmed"] is True

    response = client.get("/web/auth/me", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert json_of(response)["user"]["email"] == "buyer@example.com"


def test_web_login_requires_matching_email_confirmation_for_new_user(client):
    response = client.post(
        "/web/auth/login",
        json={
            "email": "buyer@example.com",
            "confirm_email": "wrong@example.com",
            "password": "StrongPass123!",
        },
    )

    assert response.status_code == 400
    assert "confirmation" in json_of(response)["error"].lower()


def test_admin_bearer_token_can_access_admin_metrics(client):
    token, user = web_login(client, "admin", "admin", "")

    assert user["role"] == "admin"

    response = client.get("/admin/metrics", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 200
    assert "users_total" in json_of(response)["metrics"]


def test_normal_user_cannot_access_admin_metrics(client):
    token, _ = web_login(client, "buyer@example.com", "StrongPass123!", "buyer@example.com")

    response = client.get("/admin/metrics", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 401


def test_checkout_requires_browser_auth(client):
    response = client.post(
        "/checkout/create",
        json={"payment_provider": "stripe", "license_type": "paid"},
    )

    assert response.status_code == 401


def test_authenticated_stripe_checkout_creates_pending_session(client, app, monkeypatch):
    from app import routes
    from app.models import ActivationKey, License

    monkeypatch.setattr(routes, "_create_stripe_checkout_session", _fake_stripe_checkout())
    token, user = web_login(client, "buyer@example.com", "StrongPass123!", "buyer@example.com")

    response = client.post(
        "/checkout/create",
        json={"payment_provider": "stripe", "license_type": "paid"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 201
    payload = json_of(response)
    assert "activation_key" not in payload
    assert payload["checkout_url"].startswith("https://checkout.stripe.test/")
    assert payload["checkout_session"]["email"] == user["email"]
    assert payload["checkout_session"]["user_id"] == user["id"]
    assert payload["checkout_session"]["status"] == "pending"

    with app.app_context():
        assert ActivationKey.query.count() == 0
        assert License.query.count() == 0


def test_paid_non_stripe_checkout_is_rejected(client):
    token, _ = web_login(client, "buyer@example.com", "StrongPass123!", "buyer@example.com")

    response = client.post(
        "/checkout/create",
        json={"payment_provider": "paypal", "license_type": "paid"},
        headers={"Authorization": f"Bearer {token}"},
    )

    assert response.status_code == 501


def test_stripe_webhook_completes_checkout_and_grants_license(client, app, monkeypatch):
    from app import routes
    from app.models import CheckoutSession, License

    stripe_session_id = "cs_test_complete_123"
    monkeypatch.setattr(routes, "_create_stripe_checkout_session", _fake_stripe_checkout(stripe_session_id))
    token, user = web_login(client, "buyer@example.com", "StrongPass123!", "buyer@example.com")

    checkout_response = client.post(
        "/checkout/create",
        json={"payment_provider": "stripe", "license_type": "paid"},
        headers={"Authorization": f"Bearer {token}"},
    )
    checkout_payload = json_of(checkout_response)
    checkout_id = checkout_payload["checkout_session"]["id"]

    monkeypatch.setattr(
        routes,
        "_construct_stripe_event",
        lambda _payload, _sig: {
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "id": stripe_session_id,
                    "payment_status": "paid",
                    "amount_total": 2000,
                    "currency": "usd",
                    "metadata": {
                        "checkout_session_id": checkout_id,
                        "product_code": "BLOCK_BLAST_SOLVER",
                    },
                }
            },
        },
    )

    webhook_response = client.post("/webhooks/stripe", data=b"{}", headers={"Stripe-Signature": "test"})

    assert webhook_response.status_code == 200
    webhook_payload = json_of(webhook_response)
    assert webhook_payload["status"] == "completed"

    with app.app_context():
        checkout = CheckoutSession.query.get(checkout_id)
        license_row = License.query.filter_by(user_id=user["id"]).one()
        assert checkout.status == "completed"
        assert checkout.license_id == license_row.id
        assert license_row.status == "active"
        assert license_row.license_type == "paid"
        assert license_row.payment_provider == "stripe"
        assert license_row.payment_reference == stripe_session_id


def test_stripe_webhook_is_idempotent(client, app, monkeypatch):
    from app import routes
    from app.models import License

    stripe_session_id = "cs_test_idempotent_123"
    monkeypatch.setattr(routes, "_create_stripe_checkout_session", _fake_stripe_checkout(stripe_session_id))
    token, _ = web_login(client, "buyer@example.com", "StrongPass123!", "buyer@example.com")

    checkout_response = client.post(
        "/checkout/create",
        json={"payment_provider": "stripe", "license_type": "paid"},
        headers={"Authorization": f"Bearer {token}"},
    )
    checkout_id = json_of(checkout_response)["checkout_session"]["id"]

    monkeypatch.setattr(
        routes,
        "_construct_stripe_event",
        lambda _payload, _sig: {
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "id": stripe_session_id,
                    "payment_status": "paid",
                    "amount_total": 2000,
                    "currency": "usd",
                    "metadata": {"checkout_session_id": checkout_id},
                }
            },
        },
    )

    first = client.post("/webhooks/stripe", data=b"{}", headers={"Stripe-Signature": "test"})
    second = client.post("/webhooks/stripe", data=b"{}", headers={"Stripe-Signature": "test"})

    assert first.status_code == 200
    assert second.status_code == 200
    with app.app_context():
        assert License.query.count() == 1


def test_stripe_granted_license_binds_first_macos_device(client, app, monkeypatch):
    from app import routes
    from app.models import Device

    stripe_session_id = "cs_test_device_123"
    monkeypatch.setattr(routes, "_create_stripe_checkout_session", _fake_stripe_checkout(stripe_session_id))
    token, _ = web_login(client, "buyer@example.com", "StrongPass123!", "buyer@example.com")

    checkout_response = client.post(
        "/checkout/create",
        json={"payment_provider": "stripe", "license_type": "paid"},
        headers={"Authorization": f"Bearer {token}"},
    )
    checkout_id = json_of(checkout_response)["checkout_session"]["id"]
    monkeypatch.setattr(
        routes,
        "_construct_stripe_event",
        lambda _payload, _sig: {
            "type": "checkout.session.completed",
            "data": {
                "object": {
                    "id": stripe_session_id,
                    "payment_status": "paid",
                    "amount_total": 2000,
                    "currency": "usd",
                    "metadata": {"checkout_session_id": checkout_id},
                }
            },
        },
    )
    client.post("/webhooks/stripe", data=b"{}", headers={"Stripe-Signature": "test"})

    login_response = client.post(
        "/auth/login",
        json={"email": "buyer@example.com", "password": "StrongPass123!", "hwid": "mac-hwid-1"},
    )

    assert login_response.status_code == 200
    assert json_of(login_response)["license"]["type"] == "paid"
    with app.app_context():
        assert Device.query.count() == 1
