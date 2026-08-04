# BlockBlast Platform

Full-stack licensing, desktop-client, and analytics platform for a macOS computer-vision puzzle assistant.

This repository is structured as a launch-ready MVP: a packaged Python/C++ macOS client, a Flask licensing backend, and a React dashboard for purchases, downloads, license operations, and product metrics.

## Why This Project Matters

BlockBlast Platform demonstrates the kind of end-to-end engineering work required to turn a local algorithm into a commercial software product:

- a native desktop client with authentication, HWID binding, and a C++ search engine
- a backend licensing service with trial enforcement, session leases, admin CRUD, and audit logging
- a customer-facing website with paid checkout entry points, free-trial flow, download tracking, and admin observability
- security-aware boundaries between public purchase flows, admin-only operations, and local app execution

The result is not just an algorithm prototype. It is a product system with authentication, monetization, device policy, telemetry, and an operator dashboard.

## Product Overview

Users download the macOS app, log in with their account, and can use the solver only when the backend confirms that their license or trial is valid.

The app supports two access paths:

- **Paid license**: A user purchases a `$20` license through Stripe Checkout. A signed Stripe webhook grants the backend license, and the macOS app binds the first machine on login.
- **Free trial**: A user can start a one-time 30-minute trial. The backend binds that trial to the machine HWID so creating a second account on the same Mac does not restart the trial.

The client calls the backend on startup and sends heartbeat validation during use. The backend renews short session leases and prevents the same single-device license from being active on multiple machines at once.

## Architecture

```mermaid
flowchart LR
  Website["React Website + Dashboard"] --> API["Flask Licensing API"]
  Admin["Admin Operator"] --> Website
  Client["macOS Client<br/>Python/Tkinter"] --> API
  Client --> CV["Computer Vision Pipeline"]
  Client --> Engine["C++ Search Engine"]
  API --> DB["PostgreSQL"]
  API --> Logs["JSONL + DB Request Logs"]
  Website --> Payments["Stripe Checkout"]
  Payments --> API
```

## Tech Stack

| Layer | Technologies |
| --- | --- |
| Backend | Python, Flask, SQLAlchemy, PostgreSQL, OpenAPI |
| Frontend | React, Vite, React Router, Tailwind CSS |
| Desktop client | Python, Tkinter, OpenCV, macOS runtime packaging path |
| Native engine | C++ dynamic library loaded from the Python client |
| Operations | Stripe webhooks, Admin dashboard, request logs, metrics, activation-key management |

## Core Capabilities

### macOS Client

- Login, activation-key registration, free-trial registration, logout, and heartbeat validation
- HWID reporting for license and trial policy enforcement
- Tkinter GUI entrypoint at `client/planner/round_planner_gui.py`
- Local session persistence with backend-issued bearer tokens
- OpenCV-based screen/window capture and piece-bank recognition
- C++ search engine integration through a bundled dynamic library
- Runtime calibration through `client/config/runtime_config.json`

### Backend

- Flask application factory with SQLAlchemy models and PostgreSQL support
- Account registration and password hashing
- One-time activation keys stored as hashes
- Stripe Checkout creation and signed webhook fulfillment for paid licenses
- Paid and trial license records
- HWID-bound device records
- One-machine-at-a-time session enforcement for single-device licenses
- Renewable heartbeat leases, currently configured around 15-minute intervals
- Admin CRUD for users, devices, licenses, sessions, activation keys, trials, checkout sessions, events, and downloads
- API request logging with sensitive-field redaction
- OpenAPI documentation served from the backend

### Frontend

- React/Vite public landing page and dashboard
- Stripe Checkout payment flow for paid licenses
- Free-trial checkout intent flow
- macOS download tracking
- Admin dashboard for metrics, active users, licenses, devices, sessions, trials, events, and downloads
- Backend API wrapper with configurable `VITE_API_BASE_URL`

## Engineering Highlights

### Licensing and Abuse Prevention

The backend treats license access as server-authoritative. The macOS app never decides on its own whether a user is entitled to run. Instead, it sends credentials, an HWID, and heartbeat requests to the backend, which validates:

- account status
- license status and expiry
- device binding
- session lease expiry
- whether another machine is actively using the same one-device license
- whether the same HWID has already consumed a free trial

### Session Design

The backend uses opaque bearer tokens stored as server-side hashes rather than putting long-lived authorization state into client-readable tokens. This makes revocation straightforward and keeps policy decisions on the server.

### Trial Enforcement

Trial activations are stored separately from paid licenses. A trial is bound to the HWID hash and remains one-time-use even after the trial expires. This prevents the common abuse pattern of creating new accounts to restart local trials.

### Search and Vision Split

The desktop app keeps performance-sensitive puzzle search local. The backend handles licensing, not move generation. That separation keeps the solver responsive while still letting access control, metrics, and commercial policy live on the server.

### Operator Visibility

The admin dashboard is designed around questions an operator actually needs to answer:

- How many users, licenses, trials, checkouts, downloads, and API calls exist?
- Who is online now?
- Which sessions are active or revoked?
- Which HWIDs have consumed trials?
- Which website events and download events are being recorded?

## Repository Layout

```text
.
|-- backend/              Flask API, SQLAlchemy models, schema, OpenAPI docs
|-- client/               macOS client, auth module, CV pipeline, C++ engine bridge
|-- frontend/             React/Vite website and admin dashboard
|-- docs/                 Solver, CV, and calibration documentation
`-- plotting/             Analysis and visualization utilities
```

## Key Files To Review

| Area | File | Why it matters |
| --- | --- | --- |
| Backend API | `backend/app/routes.py` | Auth, trials, heartbeats, checkout records, metrics, admin CRUD |
| Data model | `backend/app/models.py` | Users, licenses, devices, sessions, trials, events, downloads |
| Request logging | `backend/app/request_logging.py` | API audit trail and redaction boundary |
| Client auth | `client/auth/service.py` | Client-side orchestration of login, trial start, validation, logout |
| Client GUI | `client/planner/round_planner_gui.py` | Desktop app entrypoint and authenticated planner workflow |
| C++ engine | `client/engine/cxx/search_engine.cpp` | Native search implementation |
| Frontend API | `frontend/src/lib/backendApi.js` | Browser-to-backend integration layer |
| Admin dashboard | `frontend/src/pages/Admin.jsx` | Operational view into licenses, sessions, trials, and metrics |

## Local Development

### Backend

```bash
cd backend
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
alembic upgrade head
flask --app app:create_app bootstrap-admin
flask --app app:create_app run --no-debugger --no-reload
```

Default local API:

```text
http://127.0.0.1:5000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Optional `frontend/.env.local`:

```text
VITE_API_BASE_URL=http://127.0.0.1:5000
```

Default local frontend:

```text
http://127.0.0.1:5173
```

### Client

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r client/requirements.txt
python -m client.planner.round_planner_gui
```

The client expects backend connection settings through its runtime configuration and auth module. The main solver UI remains `round_planner_gui.py`; the login/trial/license gate runs before access to the planner.

## Verification

Useful smoke checks:

```bash
python3 -m pytest
python3 -m compileall backend/app backend/migrations backend/tests backend/run.py client/auth client/planner/round_planner.py client/planner/round_planner_gui.py
```

```bash
cd backend
alembic upgrade head
```

```bash
cd frontend
npm run build
```

Backend manual test flows are documented in `backend/README.md`, including activation-key creation, registration, login, validation, logout, admin metrics, and website event tracking.

## Security-Aware Design Choices

- Passwords are hashed server-side.
- Raw activation keys are returned once and stored only as hashes.
- Bearer tokens are stored as hashes in the database.
- Stripe webhooks are verified with Stripe's signature header before granting paid licenses.
- Frontend admin access is role-based through a logged-in admin user.
- Internal admin API access can still use `X-Admin-Secret` for scripts and local operations.
- Request logging redacts sensitive fields.
- Device and trial policy is enforced by the backend, not trusted to the client.
- Session leases expire unless renewed by heartbeat.
- License revocation and session revocation are admin-controllable.

## Production Readiness Roadmap

The current codebase is positioned as a strong MVP. Before a public production launch, the next engineering steps are:

- Add PayPal and crypto providers after the Stripe purchase path is fully production-tested.
- Expand Alembic migrations as the schema evolves.
- Add CI for backend tests, frontend builds, and client import/packaging checks.
- Package the macOS app with PyInstaller, then sign and notarize the app for distribution.
- Move externally hosted landing-page assets into controlled project storage.
- Add rate limiting and stronger admin authentication before exposing the admin dashboard publicly.
- Add structured integration tests for trial abuse prevention and concurrent-login enforcement.

## What This Demonstrates

This project shows practical software engineering across product surfaces:

- backend API design and data modeling
- authentication and authorization boundaries
- stateful license enforcement
- desktop-client integration with a web backend
- computer-vision-assisted local automation
- native performance optimization through C++
- operational dashboards and metrics
- launch-minded sequencing from MVP to production

It is intentionally built as more than a coding exercise: it is a realistic product architecture with the tradeoffs, interfaces, and operational concerns that appear in production software.
