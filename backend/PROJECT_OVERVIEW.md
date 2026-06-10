# Backend Project Overview

## What This Backend Does

This backend is the licensing/auth server for the packaged Block Blast Solver app.

Its job is not to run the solver. The solver runs locally on the user's Mac. The backend only answers questions like:

- Is this user registered?
- Did they use a valid activation key?
- Is their license active?
- Is this Mac's HWID allowed?
- Is their session token still valid?
- What API calls happened?

## Minimal Folder Structure

```text
backend/
  app/
    __init__.py          Flask app factory; wires everything together
    config.py            Environment-based settings
    extensions.py        Shared SQLAlchemy database object
    models.py            Database table definitions as Python classes
    request_logging.py   Logs every API request to JSONL and optionally DB
    routes.py            Actual API endpoints
  .env.example           Template environment config
  README.md              Setup and manual testing instructions
  MVP_DEPLOYMENT_PLAN.md Planning notes for backend/client/website order
  PROJECT_OVERVIEW.md    Plain-English repo explanation
  openapi.yaml           API documentation spec used by /docs
  requirements.txt       Python dependencies
  run.py                 Convenience script for running the Flask app
  schema.sql             SQL version of the table schema
```

## Request Flow

A normal customer/client flow looks like this:

1. Admin creates an activation key with `POST /admin/add_key`.
1. Admin can list activation keys with `GET /admin/activation_keys`.
1. Admin can delete unused/unwanted keys with `DELETE /admin/activation_keys/<key_id>`.
2. User registers with `POST /auth/register` using email, password, HWID, and activation key.
3. User opens the packaged Mac app and logs in with `POST /auth/login`.
4. Backend returns a bearer token.
5. Client app sends that bearer token to `POST /auth/validate` while starting/running.
6. Client app sends that bearer token to `POST /auth/logout` when logging out.

## Endpoint Contract

### `GET /health`

Checks whether the API and database are alive.

Request body: none

Response:

```json
{ "ok": true, "status": "ok" }
```

### `POST /admin/add_key`

Creates activation keys. This is private/admin-only.

Headers:

```text
X-Admin-Secret: your-admin-secret
```

Request:

```json
{ "count": 1 }
```

Response:

```json
{ "ok": true, "activation_key": "BB-..." }
```

Notes:

- The raw activation key is returned once.
- Only a hash of the key is stored in the database.

### `GET /admin/activation_keys`

Lists activation keys and the account associated with each consumed key.

Headers:

```text
X-Admin-Secret: your-admin-secret
```

Optional query parameter:

```text
status=active | consumed | revoked | expired
```

Response includes `key_hash_prefix`, not the raw activation key, because raw activation keys are not stored.

### `DELETE /admin/activation_keys/<key_id>`

Deletes an activation key by database id.

Headers:

```text
X-Admin-Secret: your-admin-secret
```

Response:

```json
{ "ok": true, "message": "Activation key deleted.", "id": "..." }
```

### `POST /auth/register`

Creates a user account, creates a license, binds the first device, and consumes an activation key.

Request:

```json
{
  "email": "test@example.com",
  "password": "StrongPass123!",
  "hwid": "MAC-ABC-123",
  "activation_key": "BB-...",
  "device_label": "MacBook Pro"
}
```

Response:

```json
{ "ok": true, "message": "Registration successful." }
```

### `POST /auth/login`

Authenticates a registered user and returns a bearer token.

Request:

```json
{
  "email": "test@example.com",
  "password": "StrongPass123!",
  "hwid": "MAC-ABC-123"
}
```

Response:

```json
{
  "ok": true,
  "access_token": "bbs_...",
  "token_type": "bearer",
  "expires_at": "2026-04-21T12:00:00+00:00"
}
```

### `POST /auth/validate`

Checks whether a bearer token is still valid for the current HWID.

Headers:

```text
Authorization: Bearer bbs_...
```

Request:

```json
{ "hwid": "MAC-ABC-123" }
```

Response:

```json
{
  "ok": true,
  "valid": true,
  "user_id": "...",
  "email": "test@example.com",
  "expires_at": "2026-04-21T12:00:00+00:00"
}
```

### `POST /auth/logout`

Revokes the bearer token.

Headers:

```text
Authorization: Bearer bbs_...
```

Request body: none

Response:

```json
{ "ok": true, "message": "Logged out." }
```

## New Admin Fields

The backend now has a few extra admin-friendly fields:

- `users.admin_notes`
- `licenses.admin_notes`
- `devices.revoked_reason`
- `devices.admin_notes`
- `auth_sessions.ip_address`
- `activation_keys.created_for_email`
- `activation_keys.admin_notes`

These are operational fields. They exist to make administration easier without exposing or editing raw secrets and hashes.

## New Admin Resources

The backend now supports admin CRUD-style operations for:

- users: list, get, patch
- devices: list, get, patch, delete
- auth sessions: list, get, patch, delete
- licenses: list, get, patch

All of these routes still use the same admin auth model:

```text
X-Admin-Secret: <ADMIN_API_SECRET>
```

## Bearer Token Clarification

The bearer token returned by `/auth/login` is used by:

- `POST /auth/validate`
- `POST /auth/logout`

The token is passed in the HTTP `Authorization` header like this:

```text
Authorization: Bearer bbs_example_token_here
```

The server does not store the raw token. It hashes the token and stores the hash in `auth_sessions.token_jti`. When a request comes in, the backend hashes the provided token and looks for a matching active session.

## What SQLAlchemy Means Here

PostgreSQL is the database. It stores tables like `users`, `licenses`, and `devices`.

SQLAlchemy is the Python library that lets us work with those database tables using Python classes instead of writing raw SQL everywhere.

For example, this class in `models.py`:

```python
class User(db.Model):
    __tablename__ = "users"
    id = db.Column(db.String(36), primary_key=True)
    email = db.Column(db.String(255), unique=True, nullable=False)
```

means there is a database table called `users` with columns like `id` and `email`.

When code does this:

```python
User.query.filter_by(email=email).first()
```

SQLAlchemy turns it into a database query roughly like:

```sql
SELECT * FROM users WHERE email = '...' LIMIT 1;
```

## What PostgreSQL Means Here

PostgreSQL is the actual database server. It runs separately from Flask.

Flask is the web API.

PostgreSQL is where durable data lives.

The backend connects to PostgreSQL using `DATABASE_URL`, for example:

```text
postgresql+psycopg://postgres:postgres@localhost:5432/blockblast_auth
```

That URL means:

- database type: PostgreSQL
- driver: psycopg
- username: postgres
- password: postgres
- host: localhost
- port: 5432
- database name: blockblast_auth

## Database Tables

### `users`

Stores user accounts.

Important columns:

- `email`
- `password_hash`
- `is_active`
- `role`

### `activation_keys`

Stores one-time keys that allow registration.

Important columns:

- `key_hash`
- `status`
- `consumed_at`
- `consumed_by_user_id`

### `licenses`

Stores whether a user is allowed to use the product.

Important columns:

- `user_id`
- `status`
- `max_devices`
- `expires_at`

### `devices`

Stores registered/bound Macs.

Important columns:

- `user_id`
- `hwid_hash`
- `is_revoked`
- `last_seen_at`

### `auth_sessions`

Stores current live login sessions only. A new login on the same device replaces the old session, and logout deletes the session.

Important columns:

- `user_id`
- `device_id`
- `token_jti`
- `status`
- `lease_expires_at`

### `login_audit`

Stores auth-specific events like successful/failed registration and login.

### `api_request_logs`

Stores metadata for every API call.

Sensitive fields like `password`, `hwid`, `activation_key`, and `token` are redacted before logging.

## What Happens When You Run `init-db`

This command:

```bash
flask --app app:create_app init-db
```

starts the Flask app, connects to the database, reads the classes in `models.py`, and creates the matching database tables if they do not already exist.

It does not usually delete existing data.

## What The Client Will Need Later

The packaged macOS client needs to know:

- the backend API URL
- the user's email/password during login
- the local Mac HWID
- the bearer token after login

Then it should:

- call `/auth/login`
- store the token securely
- call `/auth/validate` at startup
- call `/auth/validate` periodically while running
- call `/auth/logout` when the user logs out
