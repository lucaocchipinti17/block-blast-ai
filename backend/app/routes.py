from __future__ import annotations

import hashlib
import hmac
import json
import secrets
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any

from flask import Blueprint, current_app, jsonify, request, Response
from sqlalchemy import func
from sqlalchemy.exc import IntegrityError
from werkzeug.security import check_password_hash, generate_password_hash

from .extensions import db
from .models import (
    ActivationKey,
    ApiRequestLog,
    AuthSession,
    CheckoutSession,
    Device,
    DownloadEvent,
    License,
    LoginAudit,
    TrialActivation,
    User,
    WebSession,
    WebsiteEvent,
    utcnow,
)

api_bp = Blueprint("api", __name__)
OPENAPI_SPEC_PATH = Path(__file__).resolve().parent.parent / "openapi.yaml"
PAYMENT_PROVIDERS = {"stripe", "paypal", "crypto"}
EVENT_TYPES = {"page_view", "interaction", "checkout", "download", "signup"}


def _json_error(message: str, status: int = 400) -> tuple:
    return jsonify({"ok": False, "error": message}), status


def _hash_with_pepper(value: str, pepper: str) -> str:
    payload = f"{pepper}:{value}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _hash_hwid(hwid_raw: str) -> str:
    return _hash_with_pepper(hwid_raw.strip(), current_app.config["HWID_PEPPER"])


def _hash_activation_key(key_raw: str) -> str:
    return _hash_with_pepper(key_raw.strip(), current_app.config["ACTIVATION_KEY_PEPPER"])


def _hash_session_token(token_raw: str) -> str:
    return _hash_with_pepper(token_raw.strip(), current_app.config["SESSION_TOKEN_PEPPER"])


def _new_activation_key() -> tuple[str, str]:
    raw_key = f"BB-{secrets.token_hex(12).upper()}"
    return raw_key, _hash_activation_key(raw_key)


def _as_aware_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _get_json() -> dict[str, Any]:
    data = request.get_json(silent=True)
    if not isinstance(data, dict):
        return {}
    return data


def _client_ip() -> str | None:
    return request.headers.get("X-Forwarded-For", request.remote_addr)


def _config_int(name: str, default: int, minimum: int = 1) -> int:
    try:
        value = int(current_app.config.get(name, default))
    except Exception:  # noqa: BLE001
        value = default
    return max(minimum, value)


def _safe_metadata(raw: Any) -> str | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raw = {"value": str(raw)}
    return json.dumps(raw, ensure_ascii=True, separators=(",", ":"), default=str)[:4000]


def _parse_iso_datetime(value: str, field_name: str) -> datetime:
    raw = value.strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(raw)
    except ValueError as exc:
        raise ValueError(f"{field_name} must be an ISO-8601 datetime.") from exc
    return _as_aware_utc(parsed)


def _required_fields(data: dict[str, Any], *names: str) -> tuple[bool, list[str]]:
    missing = [n for n in names if not str(data.get(n, "")).strip()]
    return len(missing) == 0, missing


def _admin_authorized() -> bool:
    provided = request.headers.get("X-Admin-Secret", "")
    expected = str(current_app.config["ADMIN_API_SECRET"])
    if provided and expected and hmac.compare_digest(provided, expected):
        return True

    user = _current_web_user()
    return bool(user is not None and user.is_active and user.role == "admin")


def _bearer_token() -> str:
    auth_header = request.headers.get("Authorization", "").strip()
    if not auth_header.lower().startswith("bearer "):
        return ""
    return auth_header[7:].strip()


def _license_is_active(lic: License | None) -> bool:
    if lic is None or lic.status != "active":
        return False
    if lic.expires_at is not None and _as_aware_utc(lic.expires_at) <= utcnow():
        return False
    return True


def _expire_stale_entitlements(now: datetime | None = None) -> None:
    now = now or utcnow()
    expired_licenses = License.query.filter(
        License.status == "active",
        License.expires_at.isnot(None),
        License.expires_at <= now,
    ).all()
    for lic in expired_licenses:
        lic.status = "expired"

    expired_trials = TrialActivation.query.filter(
        TrialActivation.status == "active",
        TrialActivation.expires_at <= now,
    ).all()
    for trial in expired_trials:
        trial.status = "expired"


def _expire_stale_sessions(now: datetime | None = None) -> None:
    now = now or utcnow()
    stale_sessions = AuthSession.query.filter(
        AuthSession.status == "active",
        AuthSession.lease_expires_at <= now,
    ).all()
    for sess in stale_sessions:
        sess.status = "expired"
        sess.revoke_reason = sess.revoke_reason or "lease_expired"


def _session_lease_delta() -> timedelta:
    return timedelta(minutes=_config_int("SESSION_LEASE_MINUTES", 20, minimum=5))


def _trial_duration_delta() -> timedelta:
    return timedelta(minutes=_config_int("TRIAL_DURATION_MINUTES", 30, minimum=1))


def _web_session_delta() -> timedelta:
    return timedelta(hours=_config_int("WEB_SESSION_TTL_HOURS", 72, minimum=1))


def _issue_web_session(user: User, now: datetime | None = None) -> tuple[WebSession, str]:
    now = now or utcnow()
    raw_token = f"bbw_{secrets.token_urlsafe(32)}"
    session = WebSession(
        user_id=user.id,
        token_jti=_hash_session_token(raw_token),
        status="active",
        ip_address=_client_ip(),
        user_agent=request.headers.get("User-Agent", "")[:255],
        issued_at=now,
        expires_at=now + _web_session_delta(),
    )
    db.session.add(session)
    user.last_login_at = now
    return session, raw_token


def _web_session_payload(session: WebSession, raw_token: str | None = None) -> dict[str, Any]:
    payload = {
        "ok": True,
        "session": {
            "id": session.id,
            "expires_at": _iso_or_none(session.expires_at),
        },
        "user": _user_payload(session.user),
    }
    if raw_token is not None:
        payload["access_token"] = raw_token
        payload["token_type"] = "bearer"
    return payload


def _current_web_session() -> WebSession | None:
    token = _bearer_token()
    if not token:
        return None

    now = utcnow()
    session = WebSession.query.filter_by(token_jti=_hash_session_token(token), status="active").first()
    if session is None:
        return None

    if _as_aware_utc(session.expires_at) <= now:
        session.status = "expired"
        session.revoke_reason = session.revoke_reason or "expired"
        db.session.commit()
        return None

    return session


def _current_web_user() -> User | None:
    session = _current_web_session()
    if session is None:
        return None
    return session.user


def _require_web_user() -> User | tuple:
    user = _current_web_user()
    if user is None or not user.is_active:
        return _json_error("Authentication required.", 401)
    return user


def _active_license_for_user(user_id: str) -> License | None:
    _expire_stale_entitlements()
    licenses = (
        License.query.filter_by(user_id=user_id)
        .order_by(License.created_at.desc())
        .all()
    )
    for lic in licenses:
        if _license_is_active(lic):
            return lic
    return None


def _stripe_value(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _stripe_metadata(obj: Any) -> dict[str, Any]:
    metadata = _stripe_value(obj, "metadata", {}) or {}
    if isinstance(metadata, dict):
        return dict(metadata)
    try:
        return dict(metadata)
    except Exception:  # noqa: BLE001
        return {}


def _stripe_success_url() -> str:
    url = str(current_app.config.get("STRIPE_SUCCESS_URL", "")).strip()
    if "{CHECKOUT_SESSION_ID}" in url:
        return url
    separator = "&" if "?" in url else "?"
    return f"{url}{separator}session_id={{CHECKOUT_SESSION_ID}}"


def _create_stripe_checkout_session(
    *,
    checkout: CheckoutSession,
    user: User,
    product_code: str,
) -> Any:
    stripe_secret_key = str(current_app.config.get("STRIPE_SECRET_KEY", "")).strip()
    if not stripe_secret_key:
        raise RuntimeError("Stripe is not configured. Set STRIPE_SECRET_KEY before creating paid checkouts.")

    import stripe

    stripe.api_key = stripe_secret_key
    currency = checkout.currency.lower()
    metadata = {
        "checkout_session_id": checkout.id,
        "user_id": user.id,
        "license_type": checkout.license_type,
        "product_code": product_code,
    }
    return stripe.checkout.Session.create(
        mode="payment",
        client_reference_id=checkout.id,
        customer_email=user.email,
        success_url=_stripe_success_url(),
        cancel_url=str(current_app.config.get("STRIPE_CANCEL_URL", "")).strip(),
        line_items=[
            {
                "price_data": {
                    "currency": currency,
                    "product_data": {
                        "name": str(current_app.config.get("STRIPE_PRODUCT_NAME", "Block Blast Solver License")),
                        "metadata": {"product_code": product_code},
                    },
                    "unit_amount": checkout.amount_cents,
                },
                "quantity": 1,
            }
        ],
        metadata=metadata,
        payment_intent_data={"metadata": metadata},
    )


def _construct_stripe_event(payload: bytes, sig_header: str) -> Any:
    endpoint_secret = str(current_app.config.get("STRIPE_WEBHOOK_SECRET", "")).strip()
    if not endpoint_secret:
        raise RuntimeError("Stripe webhook secret is not configured.")

    import stripe

    return stripe.Webhook.construct_event(payload, sig_header, endpoint_secret)


def _find_checkout_for_stripe_session(stripe_session: Any) -> CheckoutSession | None:
    metadata = _stripe_metadata(stripe_session)
    checkout_id = str(metadata.get("checkout_session_id", "")).strip()
    stripe_session_id = str(_stripe_value(stripe_session, "id", "")).strip()

    query = CheckoutSession.query
    if checkout_id:
        checkout = query.filter_by(id=checkout_id).with_for_update().first()
        if checkout is not None:
            return checkout

    if stripe_session_id:
        return query.filter_by(payment_reference=stripe_session_id).with_for_update().first()
    return None


def _complete_stripe_checkout(stripe_session: Any) -> CheckoutSession | None:
    checkout = _find_checkout_for_stripe_session(stripe_session)
    if checkout is None:
        return None

    stripe_session_id = str(_stripe_value(stripe_session, "id", checkout.payment_reference or "")).strip()
    amount_total = _stripe_value(stripe_session, "amount_total")
    currency = str(_stripe_value(stripe_session, "currency", checkout.currency) or checkout.currency).upper()
    now = utcnow()

    if stripe_session_id:
        checkout.payment_reference = stripe_session_id
    if isinstance(amount_total, int) and amount_total >= 0:
        checkout.amount_cents = amount_total
    checkout.currency = currency

    if checkout.status == "completed" and checkout.license_id:
        return checkout

    user = User.query.get(checkout.user_id) if checkout.user_id else None
    if user is None:
        checkout.status = "failed"
        db.session.add(
            WebsiteEvent(
                event_type="checkout",
                path="/webhooks/stripe",
                user_id=None,
                metadata_json=_safe_metadata(
                    {
                        "payment_provider": "stripe",
                        "checkout_session_id": checkout.id,
                        "stripe_session_id": stripe_session_id,
                        "status": "failed",
                        "reason": "user_not_found",
                    }
                ),
                ip_address=_client_ip(),
                user_agent=request.headers.get("User-Agent", "")[:255],
            )
        )
        return checkout

    existing_license = None
    if stripe_session_id:
        existing_license = License.query.filter_by(
            user_id=user.id,
            payment_provider="stripe",
            payment_reference=stripe_session_id,
        ).first()

    if existing_license is None:
        existing_license = License(
            user_id=user.id,
            product_code=str(_stripe_metadata(stripe_session).get("product_code", "BLOCK_BLAST_SOLVER")).strip()
            or "BLOCK_BLAST_SOLVER",
            license_type="paid",
            status="active",
            max_devices=1,
            payment_provider="stripe",
            payment_reference=stripe_session_id or checkout.payment_reference,
            amount_cents=checkout.amount_cents,
            currency=currency,
            starts_at=now,
            admin_notes=f"Granted by Stripe checkout {stripe_session_id or checkout.id}",
        )
        db.session.add(existing_license)
        db.session.flush()

    checkout.status = "completed"
    checkout.license_id = existing_license.id
    db.session.add(
        WebsiteEvent(
            event_type="checkout",
            path="/webhooks/stripe",
            user_id=user.id,
            metadata_json=_safe_metadata(
                {
                    "payment_provider": "stripe",
                    "checkout_session_id": checkout.id,
                    "stripe_session_id": stripe_session_id,
                    "status": "completed",
                    "license_id": existing_license.id,
                    "amount_cents": checkout.amount_cents,
                }
            ),
            ip_address=_client_ip(),
            user_agent=request.headers.get("User-Agent", "")[:255],
        )
    )
    return checkout


def _mark_stripe_checkout_status(stripe_session: Any, status: str, reason: str) -> CheckoutSession | None:
    checkout = _find_checkout_for_stripe_session(stripe_session)
    if checkout is None:
        return None

    stripe_session_id = str(_stripe_value(stripe_session, "id", checkout.payment_reference or "")).strip()
    if stripe_session_id:
        checkout.payment_reference = stripe_session_id
    if checkout.status != "completed":
        checkout.status = status

    db.session.add(
        WebsiteEvent(
            event_type="checkout",
            path="/webhooks/stripe",
            user_id=checkout.user_id,
            metadata_json=_safe_metadata(
                {
                    "payment_provider": "stripe",
                    "checkout_session_id": checkout.id,
                    "stripe_session_id": stripe_session_id,
                    "status": status,
                    "reason": reason,
                }
            ),
            ip_address=_client_ip(),
            user_agent=request.headers.get("User-Agent", "")[:255],
        )
    )
    return checkout


def _issue_session(user: User, device: Device, now: datetime | None = None) -> tuple[AuthSession, str]:
    now = now or utcnow()
    raw_token = f"bbs_{secrets.token_urlsafe(32)}"
    token_hash = _hash_session_token(raw_token)

    AuthSession.query.filter_by(device_id=device.id, status="active").delete()
    session = AuthSession(
        user_id=user.id,
        device_id=device.id,
        token_jti=token_hash,
        status="active",
        ip_address=_client_ip(),
        issued_at=now,
        lease_expires_at=now + _session_lease_delta(),
        last_heartbeat_at=now,
    )
    db.session.add(session)
    user.last_login_at = now
    device.last_seen_at = now
    return session, raw_token


def _session_login_payload(session: AuthSession, raw_token: str, license_row: License | None = None) -> dict[str, Any]:
    payload = {
        "ok": True,
        "access_token": raw_token,
        "token_type": "bearer",
        "expires_at": _as_aware_utc(session.lease_expires_at).isoformat(),
        "heartbeat_interval_seconds": 15 * 60,
    }
    if license_row is not None:
        payload["license"] = {
            "id": license_row.id,
            "type": license_row.license_type,
            "status": license_row.status,
            "expires_at": _iso_or_none(license_row.expires_at),
        }
    return payload


def _active_live_sessions_for_user(user_id: str, now: datetime | None = None) -> list[AuthSession]:
    now = now or utcnow()
    _expire_stale_sessions(now)
    return AuthSession.query.filter(
        AuthSession.user_id == user_id,
        AuthSession.status == "active",
        AuthSession.lease_expires_at > now,
    ).all()


def _audit(
    *,
    event: str,
    success: bool,
    email: str | None = None,
    user_id: str | None = None,
    device_id: str | None = None,
    reason: str | None = None,
) -> None:
    db.session.add(
        LoginAudit(
            event=event,
            success=success,
            email=email,
            user_id=user_id,
            device_id=device_id,
            reason=reason,
            ip_address=_client_ip(),
            user_agent=request.headers.get("User-Agent", ""),
        )
    )


def _iso_or_none(value: datetime | None) -> str | None:
    if value is None:
        return None
    return _as_aware_utc(value).isoformat()


def _user_payload(user: User) -> dict[str, Any]:
    return {
        "id": user.id,
        "email": user.email,
        "is_active": user.is_active,
        "email_confirmed": user.email_confirmed,
        "role": user.role,
        "admin_notes": user.admin_notes,
        "created_at": _iso_or_none(user.created_at),
        "updated_at": _iso_or_none(user.updated_at),
        "last_login_at": _iso_or_none(user.last_login_at),
    }


def _license_payload(license_row: License) -> dict[str, Any]:
    user = license_row.user
    return {
        "id": license_row.id,
        "user_id": license_row.user_id,
        "user_email": user.email if user is not None else None,
        "product_code": license_row.product_code,
        "license_type": license_row.license_type,
        "status": license_row.status,
        "max_devices": license_row.max_devices,
        "payment_provider": license_row.payment_provider,
        "payment_reference": license_row.payment_reference,
        "amount_cents": license_row.amount_cents,
        "currency": license_row.currency,
        "admin_notes": license_row.admin_notes,
        "starts_at": _iso_or_none(license_row.starts_at),
        "expires_at": _iso_or_none(license_row.expires_at),
        "created_at": _iso_or_none(license_row.created_at),
        "updated_at": _iso_or_none(license_row.updated_at),
    }


def _device_payload(device: Device) -> dict[str, Any]:
    user = device.user
    return {
        "id": device.id,
        "user_id": device.user_id,
        "user_email": user.email if user is not None else None,
        "device_label": device.device_label,
        "is_revoked": device.is_revoked,
        "revoked_reason": device.revoked_reason,
        "admin_notes": device.admin_notes,
        "first_seen_at": _iso_or_none(device.first_seen_at),
        "last_seen_at": _iso_or_none(device.last_seen_at),
        "created_at": _iso_or_none(device.created_at),
        "updated_at": _iso_or_none(device.updated_at),
    }


def _auth_session_payload(session: AuthSession) -> dict[str, Any]:
    user = session.user
    device = session.device
    return {
        "id": session.id,
        "user_id": session.user_id,
        "user_email": user.email if user is not None else None,
        "device_id": session.device_id,
        "device_label": device.device_label if device is not None else None,
        "status": session.status,
        "ip_address": session.ip_address,
        "issued_at": _iso_or_none(session.issued_at),
        "lease_expires_at": _iso_or_none(session.lease_expires_at),
        "last_heartbeat_at": _iso_or_none(session.last_heartbeat_at),
        "revoked_at": _iso_or_none(session.revoked_at),
        "revoke_reason": session.revoke_reason,
        "created_at": _iso_or_none(session.created_at),
        "updated_at": _iso_or_none(session.updated_at),
    }


def _activation_key_payload(key: ActivationKey) -> dict[str, Any]:
    user = key.consumed_by_user
    return {
        "id": key.id,
        "key_hash_prefix": key.key_hash[:12],
        "status": key.status,
        "product_code": key.product_code,
        "created_for_email": key.created_for_email,
        "admin_notes": key.admin_notes,
        "created_at": _iso_or_none(key.created_at),
        "expires_at": _iso_or_none(key.expires_at),
        "consumed_at": _iso_or_none(key.consumed_at),
        "consumed_by": {
            "id": user.id,
            "email": user.email,
            "role": user.role,
            "is_active": user.is_active,
        }
        if user is not None
        else None,
    }


def _trial_activation_payload(trial: TrialActivation) -> dict[str, Any]:
    user = User.query.get(trial.user_id) if trial.user_id else None
    device = Device.query.get(trial.device_id) if trial.device_id else None
    return {
        "id": trial.id,
        "user_id": trial.user_id,
        "user_email": user.email if user is not None else None,
        "device_id": trial.device_id,
        "device_label": device.device_label if device is not None else None,
        "hwid_hash_prefix": trial.hwid_hash[:12],
        "status": trial.status,
        "starts_at": _iso_or_none(trial.starts_at),
        "expires_at": _iso_or_none(trial.expires_at),
        "created_at": _iso_or_none(trial.created_at),
        "updated_at": _iso_or_none(trial.updated_at),
    }


def _checkout_session_payload(checkout: CheckoutSession) -> dict[str, Any]:
    return {
        "id": checkout.id,
        "user_id": checkout.user_id,
        "email": checkout.email,
        "license_type": checkout.license_type,
        "payment_provider": checkout.payment_provider,
        "payment_reference": checkout.payment_reference,
        "status": checkout.status,
        "amount_cents": checkout.amount_cents,
        "currency": checkout.currency,
        "license_id": checkout.license_id,
        "activation_key_id": checkout.activation_key_id,
        "created_at": _iso_or_none(checkout.created_at),
        "updated_at": _iso_or_none(checkout.updated_at),
    }


def _website_event_payload(event: WebsiteEvent) -> dict[str, Any]:
    metadata = None
    if event.metadata_json:
        try:
            metadata = json.loads(event.metadata_json)
        except json.JSONDecodeError:
            metadata = None
    return {
        "id": event.id,
        "event_type": event.event_type,
        "path": event.path,
        "user_id": event.user_id,
        "anonymous_id": event.anonymous_id,
        "metadata": metadata,
        "ip_address": event.ip_address,
        "user_agent": event.user_agent,
        "created_at": _iso_or_none(event.created_at),
    }


def _download_event_payload(event: DownloadEvent) -> dict[str, Any]:
    return {
        "id": event.id,
        "platform": event.platform,
        "version": event.version,
        "user_id": event.user_id,
        "anonymous_id": event.anonymous_id,
        "ip_address": event.ip_address,
        "user_agent": event.user_agent,
        "created_at": _iso_or_none(event.created_at),
    }


@api_bp.get("/health")
def health() -> tuple:
    db.session.execute(db.text("SELECT 1"))
    return jsonify({"ok": True, "status": "ok"}), 200


@api_bp.get("/openapi.yaml")
def openapi_yaml() -> tuple | Response:
    if not OPENAPI_SPEC_PATH.exists():
        return _json_error("OpenAPI spec not found.", 500)
    return Response(OPENAPI_SPEC_PATH.read_text(encoding="utf-8"), mimetype="application/yaml")


@api_bp.get("/docs")
def docs() -> Response:
    html = """
<!doctype html>
<html lang="en">
  <head>
    <meta charset="utf-8" />
    <meta name="viewport" content="width=device-width, initial-scale=1" />
    <title>Block Blast API Docs</title>
    <link rel="stylesheet" href="https://unpkg.com/swagger-ui-dist@5/swagger-ui.css" />
    <style>
      body { margin: 0; background: #fafafa; }
      #swagger-ui { max-width: 1200px; margin: 0 auto; }
    </style>
  </head>
  <body>
    <div id="swagger-ui"></div>
    <script src="https://unpkg.com/swagger-ui-dist@5/swagger-ui-bundle.js"></script>
    <script>
      window.ui = SwaggerUIBundle({
        url: '/openapi.yaml',
        dom_id: '#swagger-ui',
        deepLinking: true,
        presets: [SwaggerUIBundle.presets.apis],
      });
    </script>
  </body>
</html>
""".strip()
    return Response(html, mimetype="text/html")


@api_bp.post("/web/auth/login")
def web_login() -> tuple:
    """
    Browser login for the React frontend.

    If a non-admin email does not exist yet, this creates a normal user account
    after the frontend confirms the email address. Production email-link
    verification can be layered onto this contract later.
    """
    data = _get_json()
    ok, missing = _required_fields(data, "email", "password")
    if not ok:
        return _json_error(f"Missing required fields: {', '.join(missing)}", 400)

    email = str(data["email"]).strip().lower()
    password = str(data["password"])
    confirm_email = str(data.get("confirm_email", "")).strip().lower()

    if not email:
        return _json_error("email cannot be empty.", 400)

    user = User.query.filter_by(email=email).first()
    if user is None:
        if email == "admin":
            return _json_error("Admin account has not been bootstrapped.", 401)
        if confirm_email != email:
            return _json_error("Email confirmation must match.", 400)
        if len(password) < 8:
            return _json_error("Password must be at least 8 characters.", 400)
        user = User(
            email=email,
            password_hash=generate_password_hash(password),
            role="user",
            is_active=True,
            email_confirmed=True,
        )
        db.session.add(user)
        db.session.flush()
        _audit(event="web_register", success=True, email=email, user_id=user.id)
    else:
        if not user.is_active or not check_password_hash(user.password_hash, password):
            _audit(event="web_login", success=False, email=email, user_id=user.id, reason="invalid_credentials")
            db.session.commit()
            return _json_error("Invalid email or password.", 401)
        if not user.email_confirmed:
            if confirm_email != email:
                _audit(event="web_login", success=False, email=email, user_id=user.id, reason="email_unconfirmed")
                db.session.commit()
                return _json_error("Email confirmation must match.", 400)
            user.email_confirmed = True
        _audit(event="web_login", success=True, email=email, user_id=user.id)

    session, raw_token = _issue_web_session(user)
    db.session.commit()
    return jsonify(_web_session_payload(session, raw_token)), 200


@api_bp.get("/web/auth/me")
def web_me() -> tuple:
    session = _current_web_session()
    if session is None or session.user is None or not session.user.is_active:
        return _json_error("Authentication required.", 401)
    return jsonify(_web_session_payload(session)), 200


@api_bp.get("/web/licenses")
def web_licenses() -> tuple:
    auth_user = _require_web_user()
    if not isinstance(auth_user, User):
        return auth_user

    _expire_stale_entitlements()
    db.session.commit()
    licenses = License.query.filter_by(user_id=auth_user.id).order_by(License.created_at.desc()).all()
    checkouts = CheckoutSession.query.filter_by(user_id=auth_user.id).order_by(CheckoutSession.created_at.desc()).all()
    return (
        jsonify(
            {
                "ok": True,
                "licenses": [_license_payload(license_row) for license_row in licenses],
                "checkout_sessions": [_checkout_session_payload(checkout) for checkout in checkouts],
            }
        ),
        200,
    )


@api_bp.post("/web/auth/logout")
def web_logout() -> tuple:
    session = _current_web_session()
    if session is not None:
        session.status = "revoked"
        session.revoked_at = utcnow()
        session.revoke_reason = "web_logout"
        db.session.commit()
    return jsonify({"ok": True, "message": "Logged out."}), 200


@api_bp.post("/admin/add_key")
def add_key() -> tuple:
    """
    Private endpoint used by your website/backend after payment.
    Creates one or more activation keys and stores only key hashes.
    """
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    data = _get_json()
    try:
        count = int(data.get("count", 1))
    except Exception:  # noqa: BLE001
        return _json_error("count must be an integer in [1, 20].", 400)

    if count < 1 or count > 20:
        return _json_error("count must be in [1, 20].", 400)

    created_for_email = str(data.get("created_for_email", "")).strip().lower() or None
    admin_notes = str(data.get("admin_notes", "")).strip() or None
    product_code = str(data.get("product_code", "BLOCK_BLAST_SOLVER")).strip() or "BLOCK_BLAST_SOLVER"
    keys_out: list[str] = []
    for _ in range(count):
        raw_key, key_hash = _new_activation_key()
        db.session.add(
            ActivationKey(
                key_hash=key_hash,
                status="active",
                product_code=product_code,
                created_for_email=created_for_email,
                admin_notes=admin_notes,
            )
        )
        keys_out.append(raw_key)

    db.session.commit()
    if count == 1:
        return jsonify({"ok": True, "activation_key": keys_out[0]}), 201
    return jsonify({"ok": True, "activation_keys": keys_out}), 201


@api_bp.get("/admin/activation_keys")
def list_activation_keys() -> tuple:
    """
    List activation keys and the accounts that consumed them.

    Raw activation keys cannot be listed because only hashes are stored.
    """
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    status = str(request.args.get("status", "")).strip().lower()
    query = ActivationKey.query.order_by(ActivationKey.created_at.desc())
    if status:
        allowed_statuses = {"active", "consumed", "revoked", "expired"}
        if status not in allowed_statuses:
            return _json_error(f"status must be one of: {', '.join(sorted(allowed_statuses))}", 400)
        query = query.filter_by(status=status)

    keys = query.all()
    return (
        jsonify(
            {
                "ok": True,
                "activation_keys": [_activation_key_payload(key) for key in keys],
            }
        ),
        200,
    )


@api_bp.delete("/admin/activation_keys/<key_id>")
def delete_activation_key(key_id: str) -> tuple:
    """Delete an activation key by database id."""
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    key = ActivationKey.query.get(key_id)
    if key is None:
        return _json_error("Activation key not found.", 404)

    db.session.delete(key)
    db.session.commit()
    return jsonify({"ok": True, "message": "Activation key deleted.", "id": key_id}), 200


@api_bp.get("/admin/users")
def list_users() -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    users = User.query.order_by(User.created_at.desc()).all()
    return jsonify({"ok": True, "users": [_user_payload(user) for user in users]}), 200


@api_bp.get("/admin/users/<user_id>")
def get_user(user_id: str) -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    user = User.query.get(user_id)
    if user is None:
        return _json_error("User not found.", 404)
    return jsonify({"ok": True, "user": _user_payload(user)}), 200


@api_bp.patch("/admin/users/<user_id>")
def patch_user(user_id: str) -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    user = User.query.get(user_id)
    if user is None:
        return _json_error("User not found.", 404)

    data = _get_json()
    allowed_fields = {"email", "is_active", "role", "admin_notes"}
    unknown_fields = sorted(set(data) - allowed_fields)
    if unknown_fields:
        return _json_error(f"Unknown fields: {', '.join(unknown_fields)}", 400)

    if "email" in data:
        email = str(data["email"]).strip().lower()
        if not email:
            return _json_error("email cannot be empty.", 400)
        existing = User.query.filter_by(email=email).first()
        if existing is not None and existing.id != user.id:
            return _json_error("Email is already registered.", 409)
        user.email = email

    if "is_active" in data:
        if not isinstance(data["is_active"], bool):
            return _json_error("is_active must be a boolean.", 400)
        user.is_active = data["is_active"]

    if "role" in data:
        role = str(data["role"]).strip().lower()
        if role not in {"user", "admin"}:
            return _json_error("role must be one of: admin, user", 400)
        user.role = role

    if "admin_notes" in data:
        user.admin_notes = str(data["admin_notes"]).strip() or None if data["admin_notes"] is not None else None

    db.session.commit()
    return jsonify({"ok": True, "user": _user_payload(user)}), 200


@api_bp.get("/admin/devices")
def list_devices() -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    devices = Device.query.order_by(Device.created_at.desc()).all()
    return jsonify({"ok": True, "devices": [_device_payload(device) for device in devices]}), 200


@api_bp.get("/admin/devices/<device_id>")
def get_device(device_id: str) -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    device = Device.query.get(device_id)
    if device is None:
        return _json_error("Device not found.", 404)
    return jsonify({"ok": True, "device": _device_payload(device)}), 200


@api_bp.patch("/admin/devices/<device_id>")
def patch_device(device_id: str) -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    device = Device.query.get(device_id)
    if device is None:
        return _json_error("Device not found.", 404)

    data = _get_json()
    allowed_fields = {"device_label", "is_revoked", "revoked_reason", "admin_notes"}
    unknown_fields = sorted(set(data) - allowed_fields)
    if unknown_fields:
        return _json_error(f"Unknown fields: {', '.join(unknown_fields)}", 400)

    if "device_label" in data:
        device.device_label = str(data["device_label"]).strip() or None if data["device_label"] is not None else None

    if "is_revoked" in data:
        if not isinstance(data["is_revoked"], bool):
            return _json_error("is_revoked must be a boolean.", 400)
        device.is_revoked = data["is_revoked"]
        if not device.is_revoked:
            device.revoked_reason = None

    if "revoked_reason" in data:
        device.revoked_reason = str(data["revoked_reason"]).strip() or None if data["revoked_reason"] is not None else None

    if "admin_notes" in data:
        device.admin_notes = str(data["admin_notes"]).strip() or None if data["admin_notes"] is not None else None

    db.session.commit()
    return jsonify({"ok": True, "device": _device_payload(device)}), 200


@api_bp.delete("/admin/devices/<device_id>")
def delete_device(device_id: str) -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    device = Device.query.get(device_id)
    if device is None:
        return _json_error("Device not found.", 404)
    db.session.delete(device)
    db.session.commit()
    return jsonify({"ok": True, "message": "Device deleted.", "id": device_id}), 200


@api_bp.get("/admin/auth_sessions")
def list_auth_sessions() -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    sessions = AuthSession.query.order_by(AuthSession.created_at.desc()).all()
    return jsonify({"ok": True, "auth_sessions": [_auth_session_payload(session) for session in sessions]}), 200


@api_bp.get("/admin/auth_sessions/<session_id>")
def get_auth_session(session_id: str) -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    session = AuthSession.query.get(session_id)
    if session is None:
        return _json_error("Auth session not found.", 404)
    return jsonify({"ok": True, "auth_session": _auth_session_payload(session)}), 200


@api_bp.patch("/admin/auth_sessions/<session_id>")
def patch_auth_session(session_id: str) -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    session = AuthSession.query.get(session_id)
    if session is None:
        return _json_error("Auth session not found.", 404)

    data = _get_json()
    allowed_fields = {"status", "lease_expires_at", "revoke_reason"}
    unknown_fields = sorted(set(data) - allowed_fields)
    if unknown_fields:
        return _json_error(f"Unknown fields: {', '.join(unknown_fields)}", 400)

    if "status" in data:
        status = str(data["status"]).strip().lower()
        if status not in {"active", "expired", "revoked"}:
            return _json_error("status must be one of: active, expired, revoked", 400)
        session.status = status
        if status == "revoked" and session.revoked_at is None:
            session.revoked_at = utcnow()

    if "lease_expires_at" in data:
        if data["lease_expires_at"] is None:
            return _json_error("lease_expires_at cannot be null.", 400)
        session.lease_expires_at = _parse_iso_datetime(str(data["lease_expires_at"]), "lease_expires_at")

    if "revoke_reason" in data:
        session.revoke_reason = str(data["revoke_reason"]).strip() or None if data["revoke_reason"] is not None else None
        if session.revoke_reason and session.revoked_at is None and session.status == "revoked":
            session.revoked_at = utcnow()

    db.session.commit()
    return jsonify({"ok": True, "auth_session": _auth_session_payload(session)}), 200


@api_bp.delete("/admin/auth_sessions/<session_id>")
def delete_auth_session(session_id: str) -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    session = AuthSession.query.get(session_id)
    if session is None:
        return _json_error("Auth session not found.", 404)
    db.session.delete(session)
    db.session.commit()
    return jsonify({"ok": True, "message": "Auth session deleted.", "id": session_id}), 200


@api_bp.get("/admin/licenses")
def list_licenses() -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    licenses = License.query.order_by(License.created_at.desc()).all()
    return jsonify({"ok": True, "licenses": [_license_payload(license_row) for license_row in licenses]}), 200


@api_bp.get("/admin/licenses/<license_id>")
def get_license(license_id: str) -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    license_row = License.query.get(license_id)
    if license_row is None:
        return _json_error("License not found.", 404)
    return jsonify({"ok": True, "license": _license_payload(license_row)}), 200


@api_bp.patch("/admin/licenses/<license_id>")
def patch_license(license_id: str) -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    license_row = License.query.get(license_id)
    if license_row is None:
        return _json_error("License not found.", 404)

    data = _get_json()
    allowed_fields = {"status", "max_devices", "expires_at", "admin_notes"}
    unknown_fields = sorted(set(data) - allowed_fields)
    if unknown_fields:
        return _json_error(f"Unknown fields: {', '.join(unknown_fields)}", 400)

    if "status" in data:
        status = str(data["status"]).strip().lower()
        if status not in {"active", "suspended", "cancelled", "expired"}:
            return _json_error("status must be one of: active, cancelled, expired, suspended", 400)
        license_row.status = status

    if "max_devices" in data:
        try:
            max_devices = int(data["max_devices"])
        except Exception:  # noqa: BLE001
            return _json_error("max_devices must be an integer.", 400)
        if max_devices <= 0:
            return _json_error("max_devices must be greater than 0.", 400)
        license_row.max_devices = max_devices

    if "expires_at" in data:
        license_row.expires_at = (
            None if data["expires_at"] is None else _parse_iso_datetime(str(data["expires_at"]), "expires_at")
        )

    if "admin_notes" in data:
        license_row.admin_notes = (
            str(data["admin_notes"]).strip() or None if data["admin_notes"] is not None else None
        )

    db.session.commit()
    return jsonify({"ok": True, "license": _license_payload(license_row)}), 200


@api_bp.get("/admin/trials")
def list_trials() -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    _expire_stale_entitlements()
    db.session.commit()
    trials = TrialActivation.query.order_by(TrialActivation.created_at.desc()).all()
    return jsonify({"ok": True, "trials": [_trial_activation_payload(trial) for trial in trials]}), 200


@api_bp.get("/admin/checkout_sessions")
def list_checkout_sessions() -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    checkouts = CheckoutSession.query.order_by(CheckoutSession.created_at.desc()).all()
    return jsonify({"ok": True, "checkout_sessions": [_checkout_session_payload(row) for row in checkouts]}), 200


@api_bp.get("/admin/events")
def list_website_events() -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    try:
        limit = min(250, max(1, int(request.args.get("limit", "100"))))
    except Exception:  # noqa: BLE001
        return _json_error("limit must be an integer.", 400)

    events = WebsiteEvent.query.order_by(WebsiteEvent.created_at.desc()).limit(limit).all()
    return jsonify({"ok": True, "events": [_website_event_payload(event) for event in events]}), 200


@api_bp.get("/admin/downloads")
def list_downloads() -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    try:
        limit = min(250, max(1, int(request.args.get("limit", "100"))))
    except Exception:  # noqa: BLE001
        return _json_error("limit must be an integer.", 400)

    downloads = DownloadEvent.query.order_by(DownloadEvent.created_at.desc()).limit(limit).all()
    return jsonify({"ok": True, "downloads": [_download_event_payload(event) for event in downloads]}), 200


@api_bp.get("/admin/metrics")
def admin_metrics() -> tuple:
    if not _admin_authorized():
        return _json_error("Unauthorized", 401)

    now = utcnow()
    _expire_stale_entitlements(now)
    _expire_stale_sessions(now)
    db.session.commit()

    event_counts = {
        row.event_type: row.count
        for row in db.session.query(WebsiteEvent.event_type, func.count(WebsiteEvent.id).label("count"))
        .group_by(WebsiteEvent.event_type)
        .all()
    }
    online_now = AuthSession.query.filter(
        AuthSession.status == "active",
        AuthSession.lease_expires_at > now,
    ).count()
    active_trials = TrialActivation.query.filter(
        TrialActivation.status == "active",
        TrialActivation.expires_at > now,
    ).count()

    metrics = {
        "users_total": User.query.count(),
        "users_active": User.query.filter_by(is_active=True).count(),
        "licenses_total": License.query.count(),
        "licenses_active": License.query.filter_by(status="active").count(),
        "licenses_paid_active": License.query.filter_by(status="active", license_type="paid").count(),
        "licenses_trial_active": License.query.filter_by(status="active", license_type="trial").count(),
        "online_now": online_now,
        "downloads_total": DownloadEvent.query.count(),
        "trials_total": TrialActivation.query.count(),
        "trials_active": active_trials,
        "checkout_sessions_total": CheckoutSession.query.count(),
        "page_views": event_counts.get("page_view", 0),
        "interactions": event_counts.get("interaction", 0),
        "checkout_events": event_counts.get("checkout", 0),
        "download_events": event_counts.get("download", 0),
        "api_requests_total": ApiRequestLog.query.count(),
    }
    return jsonify({"ok": True, "metrics": metrics}), 200


@api_bp.post("/events")
def track_event() -> tuple:
    data = _get_json()
    event_type = str(data.get("event_type", "")).strip().lower()
    if event_type not in EVENT_TYPES:
        return _json_error(f"event_type must be one of: {', '.join(sorted(EVENT_TYPES))}", 400)

    user = _current_web_user()
    event = WebsiteEvent(
        event_type=event_type,
        path=str(data.get("path", "")).strip()[:512] or None,
        anonymous_id=str(data.get("anonymous_id", "")).strip()[:120] or None,
        user_id=user.id if user is not None else None,
        metadata_json=_safe_metadata(data.get("metadata")),
        ip_address=_client_ip(),
        user_agent=request.headers.get("User-Agent", "")[:255],
    )
    db.session.add(event)
    db.session.commit()
    return jsonify({"ok": True, "event_id": event.id}), 201


@api_bp.post("/checkout/create")
def create_checkout() -> tuple:
    """
    Create a checkout intent.

    Paid licenses use Stripe-hosted Checkout and remain pending until a signed
    Stripe webhook confirms payment. Free-trial records stay local because the
    trial clock starts only when the macOS app binds an HWID.
    """
    auth_user = _require_web_user()
    if not isinstance(auth_user, User):
        return auth_user

    data = _get_json()
    payment_provider = str(data.get("payment_provider", "")).strip().lower()
    if payment_provider not in PAYMENT_PROVIDERS:
        return _json_error(f"payment_provider must be one of: {', '.join(sorted(PAYMENT_PROVIDERS))}", 400)

    license_type = str(data.get("license_type", "paid")).strip().lower()
    if license_type in {"free_trial", "trial"}:
        license_type = "trial"
    if license_type not in {"paid", "trial"}:
        return _json_error("license_type must be paid or trial.", 400)

    if license_type == "paid" and payment_provider != "stripe":
        return _json_error("Only Stripe checkout is enabled for paid licenses right now.", 501)

    email = auth_user.email
    product_code = str(data.get("product_code", "BLOCK_BLAST_SOLVER")).strip() or "BLOCK_BLAST_SOLVER"
    currency = str(current_app.config["LICENSE_CURRENCY"]).strip().upper() or "USD"
    amount_cents = _config_int("LICENSE_PRICE_CENTS", 2000, minimum=0) if license_type == "paid" else 0
    payment_reference = str(data.get("payment_reference", "")).strip() or None

    checkout = CheckoutSession(
        user_id=auth_user.id,
        email=email,
        license_type=license_type,
        payment_provider=payment_provider,
        payment_reference=payment_reference,
        status="pending" if license_type == "paid" else "completed",
        amount_cents=amount_cents,
        currency=currency,
    )
    db.session.add(checkout)
    db.session.add(
        WebsiteEvent(
            event_type="checkout",
            path=str(data.get("path", "/dashboard/purchase")).strip()[:512] or None,
            anonymous_id=str(data.get("anonymous_id", "")).strip()[:120] or None,
            user_id=auth_user.id,
            metadata_json=_safe_metadata(
                {
                    "payment_provider": payment_provider,
                    "license_type": license_type,
                    "amount_cents": amount_cents,
                    "status": checkout.status,
                }
            ),
            ip_address=_client_ip(),
            user_agent=request.headers.get("User-Agent", "")[:255],
        )
    )
    db.session.flush()

    stripe_session = None
    if license_type == "paid":
        try:
            stripe_session = _create_stripe_checkout_session(
                checkout=checkout,
                user=auth_user,
                product_code=product_code,
            )
        except Exception as exc:  # noqa: BLE001
            db.session.rollback()
            return _json_error(str(exc), 502)

        checkout.payment_reference = str(_stripe_value(stripe_session, "id", "")).strip() or None

    db.session.commit()

    response = {
        "ok": True,
        "checkout_session": _checkout_session_payload(checkout),
        "message": "Checkout created.",
    }
    if stripe_session is not None:
        response["stripe_session_id"] = _stripe_value(stripe_session, "id")
        response["checkout_url"] = _stripe_value(stripe_session, "url")
        response["message"] = "Redirect to Stripe Checkout to complete payment."
    if license_type == "trial":
        response["message"] = "Trial checkout recorded. Start the trial from the macOS app so the HWID is bound."
    return jsonify(response), 201


@api_bp.post("/webhooks/stripe")
def stripe_webhook() -> tuple:
    payload = request.get_data(cache=False)
    sig_header = request.headers.get("Stripe-Signature", "")

    try:
        event = _construct_stripe_event(payload, sig_header)
    except RuntimeError as exc:
        return _json_error(str(exc), 503)
    except ValueError:
        return _json_error("Invalid Stripe webhook payload.", 400)
    except Exception:  # noqa: BLE001
        return _json_error("Invalid Stripe webhook signature.", 400)

    event_type = str(_stripe_value(event, "type", "")).strip()
    data = _stripe_value(event, "data", {}) or {}
    stripe_session = _stripe_value(data, "object", {}) or {}

    if event_type in {"checkout.session.completed", "checkout.session.async_payment_succeeded"}:
        payment_status = str(_stripe_value(stripe_session, "payment_status", "")).strip().lower()
        if event_type == "checkout.session.completed" and payment_status != "paid":
            _mark_stripe_checkout_status(stripe_session, "pending", "payment_not_paid")
            db.session.commit()
            return jsonify({"ok": True, "received": True, "status": "pending"}), 200

        checkout = _complete_stripe_checkout(stripe_session)
        db.session.commit()
        return (
            jsonify(
                {
                    "ok": True,
                    "received": True,
                    "status": checkout.status if checkout is not None else "ignored",
                    "checkout_session_id": checkout.id if checkout is not None else None,
                    "license_id": checkout.license_id if checkout is not None else None,
                }
            ),
            200,
        )

    if event_type == "checkout.session.async_payment_failed":
        checkout = _mark_stripe_checkout_status(stripe_session, "failed", "async_payment_failed")
        db.session.commit()
        return (
            jsonify(
                {
                    "ok": True,
                    "received": True,
                    "status": checkout.status if checkout is not None else "ignored",
                }
            ),
            200,
        )

    if event_type == "checkout.session.expired":
        checkout = _mark_stripe_checkout_status(stripe_session, "cancelled", "checkout_expired")
        db.session.commit()
        return (
            jsonify(
                {
                    "ok": True,
                    "received": True,
                    "status": checkout.status if checkout is not None else "ignored",
                }
            ),
            200,
        )

    return jsonify({"ok": True, "received": True, "ignored": event_type}), 200


@api_bp.post("/downloads/macos")
def record_macos_download() -> tuple:
    auth_user = _require_web_user()
    if not isinstance(auth_user, User):
        return auth_user

    data = _get_json()
    event = DownloadEvent(
        platform="macos",
        version=str(data.get("version", "")).strip()[:40] or None,
        user_id=auth_user.id,
        anonymous_id=str(data.get("anonymous_id", "")).strip()[:120] or None,
        ip_address=_client_ip(),
        user_agent=request.headers.get("User-Agent", "")[:255],
    )
    db.session.add(event)
    db.session.add(
        WebsiteEvent(
            event_type="download",
            path=str(data.get("path", "/dashboard/download")).strip()[:512] or None,
            anonymous_id=event.anonymous_id,
            user_id=auth_user.id,
            metadata_json=_safe_metadata({"platform": "macos", "version": event.version}),
            ip_address=event.ip_address,
            user_agent=event.user_agent,
        )
    )
    db.session.commit()
    return (
        jsonify(
            {
                "ok": True,
                "download_id": event.id,
                "download_url": current_app.config.get("DOWNLOAD_URL_MACOS") or None,
            }
        ),
        201,
    )


@api_bp.post("/auth/register")
def register() -> tuple:
    """
    Register account + bind first device using one-time activation key.
    Request JSON: {email, password, hwid, activation_key}
    """
    data = _get_json()
    ok, missing = _required_fields(data, "email", "password", "hwid", "activation_key")
    if not ok:
        return _json_error(f"Missing required fields: {', '.join(missing)}", 400)

    email = str(data["email"]).strip().lower()
    password = str(data["password"])
    hwid_raw = str(data["hwid"]).strip()
    activation_key_raw = str(data["activation_key"]).strip()

    if len(password) < 8:
        return _json_error("Password must be at least 8 characters.", 400)

    key_hash = _hash_activation_key(activation_key_raw)
    now = utcnow()
    hwid_hash = _hash_hwid(hwid_raw)

    try:
        if User.query.filter_by(email=email).first() is not None:
            db.session.rollback()
            return _json_error("Email is already registered.", 409)

        key_row = ActivationKey.query.filter_by(key_hash=key_hash).with_for_update().first()
        if key_row is None or key_row.status != "active":
            db.session.rollback()
            return _json_error("Invalid activation key.", 400)

        if key_row.expires_at is not None and _as_aware_utc(key_row.expires_at) <= now:
            key_row.status = "expired"
            db.session.commit()
            return _json_error("Activation key expired.", 400)

        user = User(email=email, password_hash=generate_password_hash(password))
        db.session.add(user)
        db.session.flush()

        db.session.add(
            License(
                user_id=user.id,
                product_code=key_row.product_code,
                license_type="paid",
                status="active",
                max_devices=1,
                payment_provider=None,
                payment_reference=None,
                amount_cents=_config_int("LICENSE_PRICE_CENTS", 2000, minimum=0),
                currency=str(current_app.config["LICENSE_CURRENCY"]).strip().upper() or "USD",
            )
        )

        db.session.add(
            Device(
                user_id=user.id,
                hwid_hash=hwid_hash,
                device_label=str(data.get("device_label", "")).strip() or None,
            )
        )

        key_row.status = "consumed"
        key_row.consumed_at = now
        key_row.consumed_by_user_id = user.id

        _audit(event="register", success=True, email=email, user_id=user.id)
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
        return _json_error("Email is already registered or activation key was already used.", 409)
    except Exception as exc:  # noqa: BLE001
        db.session.rollback()
        return _json_error(f"Registration failed: {exc}", 500)

    return jsonify({"ok": True, "message": "Registration successful."}), 201


@api_bp.post("/auth/register_trial")
def register_trial() -> tuple:
    """
    Register account + bind first device for a one-time machine trial.
    Request JSON: {email, password, hwid}
    """
    data = _get_json()
    ok, missing = _required_fields(data, "email", "password", "hwid")
    if not ok:
        return _json_error(f"Missing required fields: {', '.join(missing)}", 400)

    email = str(data["email"]).strip().lower()
    password = str(data["password"])
    hwid_hash = _hash_hwid(str(data["hwid"]))
    now = utcnow()
    trial_expires_at = now + _trial_duration_delta()

    if len(password) < 8:
        return _json_error("Password must be at least 8 characters.", 400)

    try:
        _expire_stale_entitlements(now)
        existing_trial = TrialActivation.query.filter_by(hwid_hash=hwid_hash).with_for_update().first()
        if existing_trial is not None:
            if existing_trial.status == "active" and _as_aware_utc(existing_trial.expires_at) <= now:
                existing_trial.status = "expired"
                db.session.commit()
            else:
                db.session.rollback()
            return _json_error("A free trial has already been used on this machine.", 403)

        if User.query.filter_by(email=email).first() is not None:
            db.session.rollback()
            return _json_error("Email is already registered.", 409)

        user = User(email=email, password_hash=generate_password_hash(password))
        db.session.add(user)
        db.session.flush()

        license_row = License(
            user_id=user.id,
            license_type="trial",
            status="active",
            max_devices=1,
            payment_provider=None,
            payment_reference=None,
            amount_cents=0,
            currency=str(current_app.config["LICENSE_CURRENCY"]).strip().upper() or "USD",
            starts_at=now,
            expires_at=trial_expires_at,
            admin_notes="One-time machine trial",
        )
        db.session.add(license_row)

        device = Device(
            user_id=user.id,
            hwid_hash=hwid_hash,
            device_label=str(data.get("device_label", "")).strip() or None,
            first_seen_at=now,
            last_seen_at=now,
        )
        db.session.add(device)
        db.session.flush()

        db.session.add(
            TrialActivation(
                user_id=user.id,
                device_id=device.id,
                hwid_hash=hwid_hash,
                status="active",
                starts_at=now,
                expires_at=trial_expires_at,
            )
        )
        session, raw_token = _issue_session(user, device, now)
        _audit(event="register_trial", success=True, email=email, user_id=user.id, device_id=device.id)
        db.session.commit()
    except IntegrityError:
        db.session.rollback()
        return _json_error("Email is already registered or a trial already exists for this machine.", 409)
    except Exception as exc:  # noqa: BLE001
        db.session.rollback()
        return _json_error(f"Trial registration failed: {exc}", 500)

    return jsonify(_session_login_payload(session, raw_token, license_row)), 201


@api_bp.post("/auth/login")
def login() -> tuple:
    """
    Login with email/password/HWID.
    Request JSON: {email, password, hwid}
    """
    data = _get_json()
    ok, missing = _required_fields(data, "email", "password", "hwid")
    if not ok:
        return _json_error(f"Missing required fields: {', '.join(missing)}", 400)

    email = str(data["email"]).strip().lower()
    password = str(data["password"])
    hwid_hash = _hash_hwid(str(data["hwid"]))

    user = User.query.filter_by(email=email).first()
    if user is None or not user.is_active or not check_password_hash(user.password_hash, password):
        _audit(event="login", success=False, email=email, reason="invalid_credentials")
        db.session.commit()
        return _json_error("Invalid credentials or device.", 401)

    license_row = _active_license_for_user(user.id)
    if not _license_is_active(license_row):
        _audit(event="login", success=False, email=email, user_id=user.id, reason="license_inactive")
        db.session.commit()
        return _json_error("License inactive.", 403)

    device = Device.query.filter_by(user_id=user.id, hwid_hash=hwid_hash, is_revoked=False).first()
    if device is None:
        allowed_devices = max(1, int(license_row.max_devices if license_row is not None else 1))
        existing_devices = Device.query.filter_by(user_id=user.id, is_revoked=False).count()
        if existing_devices >= allowed_devices:
            _audit(event="login", success=False, email=email, user_id=user.id, reason="hwid_not_allowed")
            db.session.commit()
            return _json_error("Invalid credentials or device.", 401)

        now = utcnow()
        device = Device(
            user_id=user.id,
            hwid_hash=hwid_hash,
            device_label=str(data.get("device_label", "")).strip() or None,
            first_seen_at=now,
            last_seen_at=now,
        )
        db.session.add(device)
        db.session.flush()

    now = utcnow()
    live_sessions = _active_live_sessions_for_user(user.id, now)
    live_other_devices = [sess for sess in live_sessions if sess.device_id != device.id]
    allowed_live_devices = max(1, int(license_row.max_devices if license_row is not None else 1))
    if len({sess.device_id for sess in live_other_devices}) >= allowed_live_devices:
        _audit(event="login", success=False, email=email, user_id=user.id, device_id=device.id, reason="license_in_use")
        db.session.commit()
        return _json_error("License is already active on another machine.", 409)

    session, raw_token = _issue_session(user, device, now)
    _audit(event="login", success=True, email=email, user_id=user.id, device_id=device.id)
    db.session.commit()

    return (
        jsonify(_session_login_payload(session, raw_token, license_row)),
        200,
    )


@api_bp.post("/auth/heartbeat")
@api_bp.post("/auth/validate")
def validate() -> tuple:
    """
    Validate active token + device binding.
    Header: Authorization: Bearer <token>
    Request JSON: {hwid}
    """
    token = _bearer_token()
    if not token:
        return _json_error("Missing bearer token.", 401)

    data = _get_json()
    ok, missing = _required_fields(data, "hwid")
    if not ok:
        return _json_error(f"Missing required fields: {', '.join(missing)}", 400)

    hwid_hash = _hash_hwid(str(data["hwid"]))
    token_hash = _hash_session_token(token)
    now = utcnow()

    sess = AuthSession.query.filter_by(token_jti=token_hash, status="active").first()
    if sess is None:
        return _json_error("Invalid or expired token.", 401)

    if _as_aware_utc(sess.lease_expires_at) <= now:
        sess.status = "expired"
        sess.revoke_reason = sess.revoke_reason or "lease_expired"
        db.session.commit()
        return _json_error("Invalid or expired token.", 401)

    user = User.query.get(sess.user_id)
    if user is None or not user.is_active:
        return _json_error("Account inactive.", 403)

    license_row = _active_license_for_user(user.id)
    if not _license_is_active(license_row):
        return _json_error("License inactive.", 403)

    device = Device.query.filter_by(id=sess.device_id, user_id=user.id, is_revoked=False).first()
    if device is None or device.hwid_hash != hwid_hash:
        return _json_error("Device not allowed.", 401)

    device.last_seen_at = now
    sess.last_heartbeat_at = now
    sess.lease_expires_at = now + _session_lease_delta()
    sess.ip_address = _client_ip()
    db.session.commit()
    return (
        jsonify(
            {
                "ok": True,
                "valid": True,
                "user_id": user.id,
                "email": user.email,
                "license": {
                    "id": license_row.id if license_row is not None else None,
                    "type": license_row.license_type if license_row is not None else None,
                    "status": license_row.status if license_row is not None else None,
                    "expires_at": _iso_or_none(license_row.expires_at) if license_row is not None else None,
                },
                "expires_at": _as_aware_utc(sess.lease_expires_at).isoformat(),
                "heartbeat_interval_seconds": 15 * 60,
            }
        ),
        200,
    )


@api_bp.post("/auth/logout")
def logout() -> tuple:
    """
    Revoke current token.
    Header: Authorization: Bearer <token>
    """
    token = _bearer_token()
    if not token:
        return _json_error("Missing bearer token.", 401)

    token_hash = _hash_session_token(token)
    sess = AuthSession.query.filter_by(token_jti=token_hash).first()
    if sess is None:
        return jsonify({"ok": True, "message": "Already logged out."}), 200

    sess.status = "revoked"
    sess.revoked_at = utcnow()
    sess.revoke_reason = "user_logout"
    db.session.commit()
    return jsonify({"ok": True, "message": "Logged out."}), 200
