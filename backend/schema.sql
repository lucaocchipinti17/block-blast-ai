-- Block Blast Solver auth schema (PostgreSQL)
-- Mirrors backend/app/models.py and is suitable for initial provisioning.

BEGIN;

CREATE TABLE IF NOT EXISTS users (
    id VARCHAR(36) PRIMARY KEY,
    email VARCHAR(255) NOT NULL UNIQUE,
    password_hash VARCHAR(255) NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE,
    email_confirmed BOOLEAN NOT NULL DEFAULT FALSE,
    role VARCHAR(20) NOT NULL DEFAULT 'user',
    admin_notes TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_login_at TIMESTAMPTZ NULL,
    CONSTRAINT ck_users_role CHECK (role IN ('user', 'admin'))
);

CREATE TABLE IF NOT EXISTS licenses (
    id VARCHAR(36) PRIMARY KEY,
    user_id VARCHAR(36) NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    product_code VARCHAR(50) NOT NULL DEFAULT 'BLOCK_BLAST_SOLVER',
    license_type VARCHAR(20) NOT NULL DEFAULT 'paid',
    status VARCHAR(20) NOT NULL DEFAULT 'active',
    max_devices INTEGER NOT NULL DEFAULT 1,
    payment_provider VARCHAR(30) NULL,
    payment_reference VARCHAR(120) NULL,
    amount_cents INTEGER NULL,
    currency VARCHAR(3) NOT NULL DEFAULT 'USD',
    admin_notes TEXT NULL,
    starts_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_licenses_license_type CHECK (license_type IN ('paid', 'trial')),
    CONSTRAINT ck_licenses_status CHECK (status IN ('active', 'suspended', 'cancelled', 'expired')),
    CONSTRAINT ck_licenses_max_devices CHECK (max_devices > 0)
);

CREATE TABLE IF NOT EXISTS devices (
    id VARCHAR(36) PRIMARY KEY,
    user_id VARCHAR(36) NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    hwid_hash VARCHAR(128) NOT NULL,
    device_label VARCHAR(120) NULL,
    is_revoked BOOLEAN NOT NULL DEFAULT FALSE,
    revoked_reason VARCHAR(255) NULL,
    admin_notes TEXT NULL,
    first_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_seen_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT uq_devices_user_hwid UNIQUE (user_id, hwid_hash)
);

CREATE TABLE IF NOT EXISTS auth_sessions (
    id VARCHAR(36) PRIMARY KEY,
    user_id VARCHAR(36) NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    device_id VARCHAR(36) NOT NULL REFERENCES devices(id) ON DELETE CASCADE,
    token_jti VARCHAR(64) NOT NULL UNIQUE,
    status VARCHAR(20) NOT NULL DEFAULT 'active',
    ip_address VARCHAR(64) NULL,
    issued_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    lease_expires_at TIMESTAMPTZ NOT NULL,
    last_heartbeat_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    revoked_at TIMESTAMPTZ NULL,
    revoke_reason VARCHAR(120) NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_auth_sessions_status CHECK (status IN ('active', 'expired', 'revoked'))
);

CREATE TABLE IF NOT EXISTS web_sessions (
    id VARCHAR(36) PRIMARY KEY,
    user_id VARCHAR(36) NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    token_jti VARCHAR(64) NOT NULL UNIQUE,
    status VARCHAR(20) NOT NULL DEFAULT 'active',
    ip_address VARCHAR(64) NULL,
    user_agent VARCHAR(255) NULL,
    issued_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL,
    revoked_at TIMESTAMPTZ NULL,
    revoke_reason VARCHAR(120) NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_web_sessions_status CHECK (status IN ('active', 'expired', 'revoked'))
);

CREATE TABLE IF NOT EXISTS activation_keys (
    id VARCHAR(36) PRIMARY KEY,
    key_hash VARCHAR(64) NOT NULL UNIQUE,
    status VARCHAR(20) NOT NULL DEFAULT 'active',
    product_code VARCHAR(50) NOT NULL DEFAULT 'BLOCK_BLAST_SOLVER',
    created_for_email VARCHAR(255) NULL,
    admin_notes TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NULL,
    consumed_at TIMESTAMPTZ NULL,
    consumed_by_user_id VARCHAR(36) NULL REFERENCES users(id) ON DELETE SET NULL,
    CONSTRAINT ck_activation_keys_status CHECK (status IN ('active', 'consumed', 'revoked', 'expired'))
);

CREATE TABLE IF NOT EXISTS trial_activations (
    id VARCHAR(36) PRIMARY KEY,
    user_id VARCHAR(36) NULL REFERENCES users(id) ON DELETE SET NULL,
    device_id VARCHAR(36) NULL REFERENCES devices(id) ON DELETE SET NULL,
    hwid_hash VARCHAR(128) NOT NULL UNIQUE,
    status VARCHAR(20) NOT NULL DEFAULT 'active',
    starts_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at TIMESTAMPTZ NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_trial_activations_status CHECK (status IN ('active', 'expired', 'revoked'))
);

CREATE TABLE IF NOT EXISTS checkout_sessions (
    id VARCHAR(36) PRIMARY KEY,
    user_id VARCHAR(36) NULL REFERENCES users(id) ON DELETE SET NULL,
    email VARCHAR(255) NULL,
    license_type VARCHAR(20) NOT NULL DEFAULT 'paid',
    payment_provider VARCHAR(30) NOT NULL,
    payment_reference VARCHAR(120) NULL,
    status VARCHAR(20) NOT NULL DEFAULT 'pending',
    amount_cents INTEGER NOT NULL DEFAULT 0,
    currency VARCHAR(3) NOT NULL DEFAULT 'USD',
    license_id VARCHAR(36) NULL REFERENCES licenses(id) ON DELETE SET NULL,
    activation_key_id VARCHAR(36) NULL REFERENCES activation_keys(id) ON DELETE SET NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT ck_checkout_sessions_license_type CHECK (license_type IN ('paid', 'trial')),
    CONSTRAINT ck_checkout_sessions_provider CHECK (payment_provider IN ('stripe', 'paypal', 'crypto')),
    CONSTRAINT ck_checkout_sessions_status CHECK (status IN ('pending', 'completed', 'failed', 'cancelled')),
    CONSTRAINT ck_checkout_sessions_amount CHECK (amount_cents >= 0)
);

CREATE TABLE IF NOT EXISTS login_audit (
    id VARCHAR(36) PRIMARY KEY,
    user_id VARCHAR(36) NULL REFERENCES users(id) ON DELETE SET NULL,
    device_id VARCHAR(36) NULL REFERENCES devices(id) ON DELETE SET NULL,
    email VARCHAR(255) NULL,
    event VARCHAR(50) NOT NULL,
    success BOOLEAN NOT NULL DEFAULT FALSE,
    ip_address VARCHAR(64) NULL,
    user_agent VARCHAR(255) NULL,
    reason VARCHAR(255) NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS website_events (
    id VARCHAR(36) PRIMARY KEY,
    event_type VARCHAR(50) NOT NULL,
    path VARCHAR(512) NULL,
    user_id VARCHAR(36) NULL REFERENCES users(id) ON DELETE SET NULL,
    anonymous_id VARCHAR(120) NULL,
    metadata_json TEXT NULL,
    ip_address VARCHAR(64) NULL,
    user_agent VARCHAR(255) NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS download_events (
    id VARCHAR(36) PRIMARY KEY,
    platform VARCHAR(40) NOT NULL DEFAULT 'macos',
    version VARCHAR(40) NULL,
    user_id VARCHAR(36) NULL REFERENCES users(id) ON DELETE SET NULL,
    anonymous_id VARCHAR(120) NULL,
    ip_address VARCHAR(64) NULL,
    user_agent VARCHAR(255) NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS api_request_logs (
    id VARCHAR(36) PRIMARY KEY,
    request_id VARCHAR(36) NOT NULL,
    method VARCHAR(10) NOT NULL,
    path VARCHAR(512) NOT NULL,
    endpoint VARCHAR(120) NULL,
    status_code INTEGER NOT NULL,
    duration_ms INTEGER NOT NULL,
    ip_address VARCHAR(64) NULL,
    user_agent VARCHAR(255) NULL,
    query_string TEXT NULL,
    request_json TEXT NULL,
    error TEXT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS ix_users_email ON users(email);
CREATE INDEX IF NOT EXISTS ix_licenses_user_product ON licenses(user_id, product_code);
CREATE INDEX IF NOT EXISTS ix_licenses_payment_reference ON licenses(payment_reference);
CREATE INDEX IF NOT EXISTS ix_devices_user_revoked ON devices(user_id, is_revoked);
CREATE INDEX IF NOT EXISTS ix_auth_sessions_user_status ON auth_sessions(user_id, status);
CREATE INDEX IF NOT EXISTS ix_auth_sessions_device_status ON auth_sessions(device_id, status);
CREATE INDEX IF NOT EXISTS ix_web_sessions_user_id ON web_sessions(user_id);
CREATE INDEX IF NOT EXISTS ix_web_sessions_token_jti ON web_sessions(token_jti);
CREATE INDEX IF NOT EXISTS ix_web_sessions_user_status ON web_sessions(user_id, status);
CREATE INDEX IF NOT EXISTS ix_web_sessions_expires_at ON web_sessions(expires_at);
CREATE INDEX IF NOT EXISTS ix_activation_keys_status ON activation_keys(status);
CREATE INDEX IF NOT EXISTS ix_activation_keys_created_for_email ON activation_keys(created_for_email);
CREATE INDEX IF NOT EXISTS ix_trial_activations_hwid_hash ON trial_activations(hwid_hash);
CREATE INDEX IF NOT EXISTS ix_trial_activations_status ON trial_activations(status);
CREATE INDEX IF NOT EXISTS ix_checkout_sessions_email ON checkout_sessions(email);
CREATE INDEX IF NOT EXISTS ix_checkout_sessions_user_id ON checkout_sessions(user_id);
CREATE INDEX IF NOT EXISTS ix_checkout_sessions_payment_reference ON checkout_sessions(payment_reference);
CREATE INDEX IF NOT EXISTS ix_checkout_sessions_license_id ON checkout_sessions(license_id);
CREATE INDEX IF NOT EXISTS ix_checkout_sessions_activation_key_id ON checkout_sessions(activation_key_id);
CREATE INDEX IF NOT EXISTS ix_login_audit_user_time ON login_audit(user_id, created_at);
CREATE INDEX IF NOT EXISTS ix_login_audit_email_time ON login_audit(email, created_at);
CREATE INDEX IF NOT EXISTS ix_website_events_event_type ON website_events(event_type);
CREATE INDEX IF NOT EXISTS ix_website_events_path ON website_events(path);
CREATE INDEX IF NOT EXISTS ix_website_events_user_id ON website_events(user_id);
CREATE INDEX IF NOT EXISTS ix_website_events_anonymous_id ON website_events(anonymous_id);
CREATE INDEX IF NOT EXISTS ix_website_events_type_time ON website_events(event_type, created_at);
CREATE INDEX IF NOT EXISTS ix_website_events_path_time ON website_events(path, created_at);
CREATE INDEX IF NOT EXISTS ix_download_events_user_id ON download_events(user_id);
CREATE INDEX IF NOT EXISTS ix_download_events_anonymous_id ON download_events(anonymous_id);
CREATE INDEX IF NOT EXISTS ix_download_events_platform_time ON download_events(platform, created_at);
CREATE INDEX IF NOT EXISTS ix_api_request_logs_request_id ON api_request_logs(request_id);
CREATE INDEX IF NOT EXISTS ix_api_request_logs_path ON api_request_logs(path);
CREATE INDEX IF NOT EXISTS ix_api_request_logs_status_code ON api_request_logs(status_code);
CREATE INDEX IF NOT EXISTS ix_api_request_logs_created_at ON api_request_logs(created_at);
CREATE INDEX IF NOT EXISTS ix_api_request_logs_path_created_at ON api_request_logs(path, created_at);

COMMIT;
