from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import CheckConstraint, Index, UniqueConstraint

from .extensions import db


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class User(db.Model):
    __tablename__ = "users"

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid4()))
    email = db.Column(db.String(255), unique=True, nullable=False, index=True)
    password_hash = db.Column(db.String(255), nullable=False)
    is_active = db.Column(db.Boolean, nullable=False, default=True)
    email_confirmed = db.Column(db.Boolean, nullable=False, default=False)
    role = db.Column(db.String(20), nullable=False, default="user")
    admin_notes = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)
    last_login_at = db.Column(db.DateTime(timezone=True), nullable=True)

    licenses = db.relationship("License", back_populates="user", cascade="all, delete-orphan")
    devices = db.relationship("Device", back_populates="user", cascade="all, delete-orphan")
    sessions = db.relationship("AuthSession", back_populates="user", cascade="all, delete-orphan")
    web_sessions = db.relationship("WebSession", back_populates="user", cascade="all, delete-orphan")
    consumed_activation_keys = db.relationship(
        "ActivationKey",
        back_populates="consumed_by_user",
        cascade="save-update",
        foreign_keys="ActivationKey.consumed_by_user_id",
    )

    __table_args__ = (
        CheckConstraint("role IN ('user', 'admin')", name="ck_users_role"),
    )


class License(db.Model):
    __tablename__ = "licenses"

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid4()))
    user_id = db.Column(db.String(36), db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    product_code = db.Column(db.String(50), nullable=False, default="BLOCK_BLAST_SOLVER")
    license_type = db.Column(db.String(20), nullable=False, default="paid")
    status = db.Column(db.String(20), nullable=False, default="active")
    max_devices = db.Column(db.Integer, nullable=False, default=1)
    payment_provider = db.Column(db.String(30), nullable=True)
    payment_reference = db.Column(db.String(120), nullable=True, index=True)
    amount_cents = db.Column(db.Integer, nullable=True)
    currency = db.Column(db.String(3), nullable=False, default="USD")
    admin_notes = db.Column(db.Text, nullable=True)
    starts_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    expires_at = db.Column(db.DateTime(timezone=True), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    user = db.relationship("User", back_populates="licenses")

    __table_args__ = (
        CheckConstraint("license_type IN ('paid', 'trial')", name="ck_licenses_license_type"),
        CheckConstraint("status IN ('active', 'suspended', 'cancelled', 'expired')", name="ck_licenses_status"),
        CheckConstraint("max_devices > 0", name="ck_licenses_max_devices"),
        Index("ix_licenses_user_product", "user_id", "product_code"),
    )


class ActivationKey(db.Model):
    __tablename__ = "activation_keys"

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid4()))
    key_hash = db.Column(db.String(64), unique=True, nullable=False, index=True)
    status = db.Column(db.String(20), nullable=False, default="active")
    product_code = db.Column(db.String(50), nullable=False, default="BLOCK_BLAST_SOLVER")
    created_for_email = db.Column(db.String(255), nullable=True, index=True)
    admin_notes = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    expires_at = db.Column(db.DateTime(timezone=True), nullable=True)
    consumed_at = db.Column(db.DateTime(timezone=True), nullable=True)
    consumed_by_user_id = db.Column(
        db.String(36),
        db.ForeignKey("users.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )

    consumed_by_user = db.relationship("User", back_populates="consumed_activation_keys")

    __table_args__ = (
        CheckConstraint("status IN ('active', 'consumed', 'revoked', 'expired')", name="ck_activation_keys_status"),
        Index("ix_activation_keys_status", "status"),
    )


class Device(db.Model):
    __tablename__ = "devices"

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid4()))
    user_id = db.Column(db.String(36), db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    hwid_hash = db.Column(db.String(128), nullable=False)
    device_label = db.Column(db.String(120), nullable=True)
    is_revoked = db.Column(db.Boolean, nullable=False, default=False)
    revoked_reason = db.Column(db.String(255), nullable=True)
    admin_notes = db.Column(db.Text, nullable=True)
    first_seen_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    last_seen_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    user = db.relationship("User", back_populates="devices")
    sessions = db.relationship("AuthSession", back_populates="device", cascade="all, delete-orphan")

    __table_args__ = (
        UniqueConstraint("user_id", "hwid_hash", name="uq_devices_user_hwid"),
        Index("ix_devices_user_revoked", "user_id", "is_revoked"),
    )


class TrialActivation(db.Model):
    __tablename__ = "trial_activations"

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid4()))
    user_id = db.Column(db.String(36), db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    device_id = db.Column(db.String(36), db.ForeignKey("devices.id", ondelete="SET NULL"), nullable=True, index=True)
    hwid_hash = db.Column(db.String(128), nullable=False, unique=True, index=True)
    status = db.Column(db.String(20), nullable=False, default="active")
    starts_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    expires_at = db.Column(db.DateTime(timezone=True), nullable=False)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    __table_args__ = (
        CheckConstraint("status IN ('active', 'expired', 'revoked')", name="ck_trial_activations_status"),
        Index("ix_trial_activations_status", "status"),
    )


class AuthSession(db.Model):
    __tablename__ = "auth_sessions"

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid4()))
    user_id = db.Column(db.String(36), db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    device_id = db.Column(db.String(36), db.ForeignKey("devices.id", ondelete="CASCADE"), nullable=False, index=True)
    token_jti = db.Column(db.String(64), unique=True, nullable=False, index=True)
    status = db.Column(db.String(20), nullable=False, default="active")
    ip_address = db.Column(db.String(64), nullable=True)
    issued_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    lease_expires_at = db.Column(db.DateTime(timezone=True), nullable=False)
    last_heartbeat_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    revoked_at = db.Column(db.DateTime(timezone=True), nullable=True)
    revoke_reason = db.Column(db.String(120), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    user = db.relationship("User", back_populates="sessions")
    device = db.relationship("Device", back_populates="sessions")

    __table_args__ = (
        CheckConstraint("status IN ('active', 'expired', 'revoked')", name="ck_auth_sessions_status"),
        Index("ix_auth_sessions_user_status", "user_id", "status"),
        Index("ix_auth_sessions_device_status", "device_id", "status"),
    )


class WebSession(db.Model):
    __tablename__ = "web_sessions"

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid4()))
    user_id = db.Column(db.String(36), db.ForeignKey("users.id", ondelete="CASCADE"), nullable=False, index=True)
    token_jti = db.Column(db.String(64), unique=True, nullable=False, index=True)
    status = db.Column(db.String(20), nullable=False, default="active")
    ip_address = db.Column(db.String(64), nullable=True)
    user_agent = db.Column(db.String(255), nullable=True)
    issued_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    expires_at = db.Column(db.DateTime(timezone=True), nullable=False)
    revoked_at = db.Column(db.DateTime(timezone=True), nullable=True)
    revoke_reason = db.Column(db.String(120), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    user = db.relationship("User", back_populates="web_sessions")

    __table_args__ = (
        CheckConstraint("status IN ('active', 'expired', 'revoked')", name="ck_web_sessions_status"),
        Index("ix_web_sessions_user_status", "user_id", "status"),
        Index("ix_web_sessions_expires_at", "expires_at"),
    )


class CheckoutSession(db.Model):
    __tablename__ = "checkout_sessions"

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid4()))
    user_id = db.Column(db.String(36), db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    email = db.Column(db.String(255), nullable=True, index=True)
    license_type = db.Column(db.String(20), nullable=False, default="paid")
    payment_provider = db.Column(db.String(30), nullable=False)
    payment_reference = db.Column(db.String(120), nullable=True, index=True)
    status = db.Column(db.String(20), nullable=False, default="pending")
    amount_cents = db.Column(db.Integer, nullable=False, default=0)
    currency = db.Column(db.String(3), nullable=False, default="USD")
    license_id = db.Column(
        db.String(36),
        db.ForeignKey("licenses.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    activation_key_id = db.Column(
        db.String(36),
        db.ForeignKey("activation_keys.id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)
    updated_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow, onupdate=utcnow)

    __table_args__ = (
        CheckConstraint("license_type IN ('paid', 'trial')", name="ck_checkout_sessions_license_type"),
        CheckConstraint("payment_provider IN ('stripe', 'paypal', 'crypto')", name="ck_checkout_sessions_provider"),
        CheckConstraint("status IN ('pending', 'completed', 'failed', 'cancelled')", name="ck_checkout_sessions_status"),
        CheckConstraint("amount_cents >= 0", name="ck_checkout_sessions_amount"),
    )


class LoginAudit(db.Model):
    __tablename__ = "login_audit"

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid4()))
    user_id = db.Column(db.String(36), db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    device_id = db.Column(db.String(36), db.ForeignKey("devices.id", ondelete="SET NULL"), nullable=True, index=True)
    email = db.Column(db.String(255), nullable=True)
    event = db.Column(db.String(50), nullable=False)
    success = db.Column(db.Boolean, nullable=False, default=False)
    ip_address = db.Column(db.String(64), nullable=True)
    user_agent = db.Column(db.String(255), nullable=True)
    reason = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)

    __table_args__ = (
        Index("ix_login_audit_user_time", "user_id", "created_at"),
        Index("ix_login_audit_email_time", "email", "created_at"),
    )


class WebsiteEvent(db.Model):
    __tablename__ = "website_events"

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid4()))
    event_type = db.Column(db.String(50), nullable=False, index=True)
    path = db.Column(db.String(512), nullable=True, index=True)
    user_id = db.Column(db.String(36), db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    anonymous_id = db.Column(db.String(120), nullable=True, index=True)
    metadata_json = db.Column(db.Text, nullable=True)
    ip_address = db.Column(db.String(64), nullable=True)
    user_agent = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)

    __table_args__ = (
        Index("ix_website_events_type_time", "event_type", "created_at"),
        Index("ix_website_events_path_time", "path", "created_at"),
    )


class DownloadEvent(db.Model):
    __tablename__ = "download_events"

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid4()))
    platform = db.Column(db.String(40), nullable=False, default="macos")
    version = db.Column(db.String(40), nullable=True)
    user_id = db.Column(db.String(36), db.ForeignKey("users.id", ondelete="SET NULL"), nullable=True, index=True)
    anonymous_id = db.Column(db.String(120), nullable=True, index=True)
    ip_address = db.Column(db.String(64), nullable=True)
    user_agent = db.Column(db.String(255), nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)

    __table_args__ = (
        Index("ix_download_events_platform_time", "platform", "created_at"),
    )


class ApiRequestLog(db.Model):
    __tablename__ = "api_request_logs"

    id = db.Column(db.String(36), primary_key=True, default=lambda: str(uuid4()))
    request_id = db.Column(db.String(36), nullable=False, index=True)
    method = db.Column(db.String(10), nullable=False)
    path = db.Column(db.String(512), nullable=False, index=True)
    endpoint = db.Column(db.String(120), nullable=True)
    status_code = db.Column(db.Integer, nullable=False, index=True)
    duration_ms = db.Column(db.Integer, nullable=False)
    ip_address = db.Column(db.String(64), nullable=True)
    user_agent = db.Column(db.String(255), nullable=True)
    query_string = db.Column(db.Text, nullable=True)
    request_json = db.Column(db.Text, nullable=True)
    error = db.Column(db.Text, nullable=True)
    created_at = db.Column(db.DateTime(timezone=True), nullable=False, default=utcnow)

    __table_args__ = (
        Index("ix_api_request_logs_created_at", "created_at"),
        Index("ix_api_request_logs_path_created_at", "path", "created_at"),
    )
