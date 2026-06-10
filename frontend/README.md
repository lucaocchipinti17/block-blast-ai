# Block Blast Frontend

React/Vite frontend for the public purchase/download flow and the internal license operations dashboard.

## Stack

- React 18
- Vite
- React Router
- Tailwind CSS utilities

## Local Setup

```bash
cd frontend
npm install
npm run dev
```

Create `frontend/.env.local` when the backend is not running at the default local URL:

```text
VITE_API_BASE_URL=http://127.0.0.1:5000
VITE_DASHBOARD_PASSWORD=admin
```

## Backend Integration

The frontend API wrapper lives in `src/lib/backendApi.js`.

Currently wired flows:

- page-view and interaction event collection through `POST /events`
- paid license checkout through `POST /checkout/create`
- free trial checkout intent through `POST /checkout/create`
- macOS download metric through `POST /downloads/macos`
- admin metrics/users/licenses/devices/sessions/trials/events/downloads through `/admin/*`

The dashboard shell still uses a lightweight local operator login. The backend admin console data requires `X-Admin-Secret`, entered in the admin page and stored in `sessionStorage`.

## Build

```bash
npm run build
```

`src/lib/lucide-shim.js` intentionally exports only the Lucide icons used by the app so Vite does not transform the full icon barrel.

