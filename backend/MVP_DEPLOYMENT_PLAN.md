# Block Blast MVP Deployment Plan

## Goal

Prepare the project for a first deployable MVP in this order:

1. Backend auth/licensing server.
2. Packaged macOS client app (`.app` and then `.dmg`).
3. Website/dashboard integration after the backend and client contract are stable.

## MVP Backend Functions

These are the minimal backend functions worth implementing first.

### Keep For MVP

1. `GET /health`

   Confirms the API and database are reachable. This is useful for local testing, deployment monitoring, and smoke checks.

2. `POST /admin/add_key`

   Creates one-time activation keys. This should be protected by `X-Admin-Secret` and used manually at first or by a payment webhook later.

3. `POST /auth/register`

   Registers a user with `email`, `password`, `hwid`, and `activation_key`. This consumes the activation key, creates one active license, and binds the first device.

4. `POST /auth/login`

   Authenticates the packaged client using `email`, `password`, and `hwid`. Returns a short-lived bearer token only if the account, license, and device are valid.

5. `POST /auth/validate`

   The packaged client calls this on startup and periodically while running. It checks token validity, account status, license status, and HWID binding.

6. `POST /auth/logout`

   Revokes the current client session token.

7. request logging middleware

   Logs every API call to `logs/api_requests.jsonl` and, when enabled, the `api_request_logs` DB table. Sensitive fields are redacted.

## Functions To Defer

These are useful, but not necessary for the first packaged-client MVP.

1. Website `current user` lookup

   Defer until the website dashboard is active. The client can use `/auth/validate` for identity and validity checks.

2. Public license creation

   Do not expose this publicly. For MVP, license creation should happen through activation keys or an admin/payment-only path.

3. License transfer/revoke self-service

   Defer. HWID transfer is easy to get wrong and can become an abuse vector. Start with manual/admin-managed resets.

4. Public license logs API

   Store audit logs internally now, but do not expose them until the dashboard needs them.

5. Website purchase endpoint

   Avoid a public `/purchase` endpoint that accepts a shared secret from the browser. Later, use a server-to-server payment webhook.

## Backend Cleanup Status

- The old split `backend/api/` implementation has been removed.
- The unused `backend/database/` setup stub has been removed.
- The backend now uses one route file: `backend/app/routes.py`.
- The unused `purchases` model/table has been removed until a real payment webhook is added.
- The backend uses opaque bearer tokens stored as hashes in `auth_sessions`, not JWTs.

## Recommended MVP Data Model

### `users`

- `id`
- `email`
- `password_hash`
- `is_active`
- `role`
- `created_at`
- `updated_at`
- `last_login_at`

### `licenses`

- `id`
- `user_id`
- `product_code`
- `status`
- `max_devices`
- `starts_at`
- `expires_at`
- `created_at`
- `updated_at`

### `devices`

- `id`
- `user_id`
- `hwid_hash`
- `device_label`
- `is_revoked`
- `first_seen_at`
- `last_seen_at`

### `auth_sessions`

- `id`
- `user_id`
- `device_id`
- `token_jti`
- `status`
- `issued_at`
- `lease_expires_at`
- `last_heartbeat_at`

### `activation_keys`

- `id`
- `key_hash`
- `status`
- `product_code`
- `created_at`
- `expires_at`
- `consumed_at`
- `consumed_by_user_id`

### `login_audit`

- internal-only audit events for register/login/validate failures.

## macOS Client Packaging Plan

The current client is Python/Tkinter/OpenCV-based, so the simplest packaging path is PyInstaller first, then DMG creation.

### Packaging Steps

1. Choose the entrypoint.

   Current likely GUI entrypoint:

   ```bash
   client/planner/round_planner_gui.py
   ```

2. Add a client auth module that talks to the backend.

   It should support:

   - collecting/storing email
   - collecting/storing bearer token securely if possible
   - deriving HWID locally
   - calling `/auth/login`
   - calling `/auth/validate` on startup and periodically
   - calling `/auth/logout`

3. Package with PyInstaller.

   Initial target:

   ```bash
   pyinstaller --windowed --name "Block Blast Solver" client/planner/round_planner_gui.py
   ```

4. Include native/shared assets.

   The C++ engine dylib must be included:

   ```text
   client/engine/cxx/libblockblast_engine.dylib
   ```

5. Test the `.app` locally.

   Confirm:

   - app launches without terminal
   - Tkinter UI opens
   - OpenCV imports successfully
   - screen capture permissions are requested/handled
   - the dylib loads inside the bundled app
   - auth login/validate works against deployed backend

6. Build a DMG.

   Use `create-dmg` or `hdiutil` after the `.app` bundle works.

7. Code signing/notarization.

   For a real distribution outside your own machine, Apple signing and notarization will eventually be required. For MVP testing, unsigned builds are acceptable but users will see security warnings.

## Immediate Next Actions

1. Configure a local PostgreSQL database and run `flask --app app:create_app init-db`.
2. Run the manual backend curl flow from `backend/README.md`.
3. Add a minimal client auth module and decide where login UI should live.
4. Create a PyInstaller spec that bundles the dylib and runtime config.
5. Test the packaged `.app` before wrapping it in a `.dmg`.
