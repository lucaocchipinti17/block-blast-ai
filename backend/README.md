# Block Blast Backend MVP

Minimal Flask + PostgreSQL backend for the packaged macOS client MVP.

The backend currently focuses on:

- one-time activation keys
- account registration
- HWID-bound login
- one-time 30-minute machine trials
- opaque bearer session tokens with renewable heartbeat leases
- single-machine session enforcement for one-device licenses
- session heartbeat/validation/logout
- Stripe Checkout session creation and signed webhook fulfillment for paid licenses
- browser login sessions for the React frontend
- website event and download metrics
- admin metrics and CRUD inspection routes
- internal login audit records
- all-request API logging to JSONL file and, when enabled, the database

## Stack

- Flask
- Flask-SQLAlchemy
- PostgreSQL via `psycopg`

## Endpoint Contract

### System

- `GET /health`
- `GET /openapi.yaml`
- `GET /docs`

### Admin

- `POST /admin/add_key`
- `GET /admin/activation_keys`
- `DELETE /admin/activation_keys/<key_id>`
- `GET /admin/users`
- `GET /admin/users/<user_id>`
- `PATCH /admin/users/<user_id>`
- `GET /admin/devices`
- `GET /admin/devices/<device_id>`
- `PATCH /admin/devices/<device_id>`
- `DELETE /admin/devices/<device_id>`
- `GET /admin/auth_sessions`
- `GET /admin/auth_sessions/<session_id>`
- `PATCH /admin/auth_sessions/<session_id>`
- `DELETE /admin/auth_sessions/<session_id>`
- `GET /admin/licenses`
- `GET /admin/licenses/<license_id>`
- `PATCH /admin/licenses/<license_id>`
- `GET /admin/trials`
- `GET /admin/checkout_sessions`
- `GET /admin/events`
- `GET /admin/downloads`
- `GET /admin/metrics`

Requires either a logged-in admin browser bearer token:

```text
Authorization: Bearer <web_admin_token>
```

or the internal script/admin secret:

```text
X-Admin-Secret: <ADMIN_API_SECRET>
```

Body:

```json
{
  "count": 1,
  "created_for_email": "buyer@example.com",
  "admin_notes": "Discord preorder",
  "product_code": "BLOCK_BLAST_SOLVER"
}
```

### Auth

Browser/frontend auth:

- `POST /web/auth/login`
- `GET /web/auth/me`
- `POST /web/auth/logout`

Packaged macOS client auth:

- `POST /auth/register`
- `POST /auth/register_trial`
- `POST /auth/login`
- `POST /auth/heartbeat`
- `POST /auth/validate`
- `POST /auth/logout`

### Website

- `POST /events`
- `POST /checkout/create`
- `POST /webhooks/stripe`
- `GET /web/licenses`
- `POST /downloads/macos`

## Setup

1. Create and activate a virtualenv from the repo root or backend folder.

   ```bash
   cd backend
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies.

   ```bash
   pip install -r requirements.txt
   ```

3. Configure environment variables.

   ```bash
   cp .env.example .env
   ```

   Stripe local development requires:

   ```text
   STRIPE_SECRET_KEY=sk_test_...
   STRIPE_WEBHOOK_SECRET=whsec_...
   PUBLIC_FRONTEND_URL=http://127.0.0.1:5173
   STRIPE_SUCCESS_URL=http://127.0.0.1:5173/dashboard/licenses?checkout=success&session_id={CHECKOUT_SESSION_ID}
   STRIPE_CANCEL_URL=http://127.0.0.1:5173/dashboard/purchase?checkout=cancelled
   ```

4. Create a PostgreSQL database and set `DATABASE_URL` in `.env`.

   Example local URL:

   ```text
   postgresql+psycopg://postgres:postgres@localhost:5432/blockblast_auth
   ```

5. Apply migrations.

   ```bash
   alembic upgrade head
   ```

6. Create or repair the built-in admin account.

   ```bash
   flask --app app:create_app bootstrap-admin
   ```

   Default local admin login:

   ```text
   admin / admin
   ```

7. Run locally.

   ```bash
   flask --app app:create_app run --no-debugger --no-reload
   ```

## Manual Test Flow

Use the same `HWID` value throughout the flow.

### 1. Health Check

```bash
curl http://127.0.0.1:5000/health
```

### 2. Create An Activation Key

```bash
curl -X POST http://127.0.0.1:5000/admin/add_key \
  -H "Content-Type: application/json" \
  -H "X-Admin-Secret: change-me" \
  -d '{"count":1}'
```


### List Activation Keys

```bash
curl http://127.0.0.1:5000/admin/activation_keys \
  -H "X-Admin-Secret: change-this-admin-secret"
```

Optional status filter:

```bash
curl "http://127.0.0.1:5000/admin/activation_keys?status=active" \
  -H "X-Admin-Secret: change-this-admin-secret"
```

Note: raw activation keys cannot be listed because the backend only stores hashes. The response includes `key_hash_prefix` so you can distinguish records without exposing full hashes.

### Delete Activation Key

```bash
curl -X DELETE http://127.0.0.1:5000/admin/activation_keys/KEY_ID_FROM_LIST \
  -H "X-Admin-Secret: change-this-admin-secret"
```

### 3. Register

```bash
curl -X POST http://127.0.0.1:5000/auth/register \
  -H "Content-Type: application/json" \
  -d '{
    "email":"test@example.com",
    "password":"StrongPass123!",
    "hwid":"MAC-ABC-123",
    "activation_key":"BB_FROM_STEP_2",
    "device_label":"MacBook Pro"
  }'
```

### 4. Login

```bash
curl -X POST http://127.0.0.1:5000/auth/login \
  -H "Content-Type: application/json" \
  -d '{
    "email":"test@example.com",
    "password":"StrongPass123!",
    "hwid":"MAC-ABC-123"
  }'
```

### 5. Validate

```bash
curl -X POST http://127.0.0.1:5000/auth/validate \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer TOKEN_FROM_LOGIN" \
  -d '{"hwid":"MAC-ABC-123"}'
```

### 6. Logout

```bash
curl -X POST http://127.0.0.1:5000/auth/logout \
  -H "Authorization: Bearer TOKEN_FROM_LOGIN"
```

## API Request Logging

Every request is logged by middleware. Logs are written to a local JSONL file first, then optionally mirrored into the `api_request_logs` database table.

Default local file:

```text
logs/api_requests.jsonl
```

Configure logging with:

```text
API_LOG_FILE=logs/api_requests.jsonl
API_LOG_TO_DB=true
```

Sensitive request fields are redacted before storage, including:

- `password`
- `hwid`
- `activation_key`
- `access_token`
- `token`
- `secret`
- `authorization`
- `x-admin-secret`

If database logging fails, the request still gets written to the JSONL file with a `db_log_error` field. This keeps observability working even during database setup issues.

## Security Notes

- Passwords are hashed with Werkzeug.
- Activation keys are stored as peppered hashes; raw keys are only returned once.
- HWIDs are stored as peppered hashes.
- Session tokens are stored as peppered hashes.
- Stripe webhook requests are verified with the configured `STRIPE_WEBHOOK_SECRET` before paid licenses are granted.
- Do not ship default `.env` secrets to production.
- Use HTTPS in production. The packaged client should never talk to this API over plain HTTP outside local development.

## Deferred Until Production Hardening

- self-service HWID transfer
- PayPal and crypto payment providers
- real email-link confirmation
- public license-log APIs


## Admin API Cheat Sheet

All admin routes require:

```text
X-Admin-Secret: change-this-admin-secret
```

### Users

List users:

```bash
curl http://127.0.0.1:5000/admin/users \
  -H "X-Admin-Secret: change-this-admin-secret"
```

Get one user:

```bash
curl http://127.0.0.1:5000/admin/users/USER_ID \
  -H "X-Admin-Secret: change-this-admin-secret"
```

Patch a user:

```bash
curl -X PATCH http://127.0.0.1:5000/admin/users/USER_ID \
  -H "Content-Type: application/json" \
  -H "X-Admin-Secret: change-this-admin-secret" \
  -d '{
    "email":"new@example.com",
    "is_active":true,
    "role":"user",
    "admin_notes":"VIP account"
  }'
```

### Devices

List devices:

```bash
curl http://127.0.0.1:5000/admin/devices \
  -H "X-Admin-Secret: change-this-admin-secret"
```

Get one device:

```bash
curl http://127.0.0.1:5000/admin/devices/DEVICE_ID \
  -H "X-Admin-Secret: change-this-admin-secret"
```

Patch a device:

```bash
curl -X PATCH http://127.0.0.1:5000/admin/devices/DEVICE_ID \
  -H "Content-Type: application/json" \
  -H "X-Admin-Secret: change-this-admin-secret" \
  -d '{
    "device_label":"MacBook Pro 16",
    "is_revoked":true,
    "revoked_reason":"Chargeback",
    "admin_notes":"Flagged by support"
  }'
```

Delete a device:

```bash
curl -X DELETE http://127.0.0.1:5000/admin/devices/DEVICE_ID \
  -H "X-Admin-Secret: change-this-admin-secret"
```

### Auth Sessions

List sessions:

```bash
curl http://127.0.0.1:5000/admin/auth_sessions \
  -H "X-Admin-Secret: change-this-admin-secret"
```

Get one session:

```bash
curl http://127.0.0.1:5000/admin/auth_sessions/SESSION_ID \
  -H "X-Admin-Secret: change-this-admin-secret"
```

Patch a session:

```bash
curl -X PATCH http://127.0.0.1:5000/admin/auth_sessions/SESSION_ID \
  -H "Content-Type: application/json" \
  -H "X-Admin-Secret: change-this-admin-secret" \
  -d '{
    "status":"revoked",
    "lease_expires_at":"2026-12-31T23:59:59+00:00",
    "revoke_reason":"Manual admin revoke"
  }'
```

Delete a session:

```bash
curl -X DELETE http://127.0.0.1:5000/admin/auth_sessions/SESSION_ID \
  -H "X-Admin-Secret: change-this-admin-secret"
```

### Licenses

List licenses:

```bash
curl http://127.0.0.1:5000/admin/licenses \
  -H "X-Admin-Secret: change-this-admin-secret"
```

Get one license:

```bash
curl http://127.0.0.1:5000/admin/licenses/LICENSE_ID \
  -H "X-Admin-Secret: change-this-admin-secret"
```

Patch a license:

```bash
curl -X PATCH http://127.0.0.1:5000/admin/licenses/LICENSE_ID \
  -H "Content-Type: application/json" \
  -H "X-Admin-Secret: change-this-admin-secret" \
  -d '{
    "status":"active",
    "max_devices":2,
    "expires_at":"2026-12-31T23:59:59+00:00",
    "admin_notes":"Extended after support ticket"
  }'
```
