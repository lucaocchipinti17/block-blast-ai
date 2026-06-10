const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:5000').replace(/\/$/, '');
const ADMIN_SECRET_KEY = 'bb_admin_api_secret';
const ANONYMOUS_ID_KEY = 'bb_anonymous_id';

function getAnonymousId() {
  let value = window.localStorage.getItem(ANONYMOUS_ID_KEY);
  if (!value) {
    value = crypto.randomUUID();
    window.localStorage.setItem(ANONYMOUS_ID_KEY, value);
  }
  return value;
}

export function getAdminSecret() {
  return window.sessionStorage.getItem(ADMIN_SECRET_KEY) || '';
}

export function setAdminSecret(secret) {
  const clean = String(secret || '').trim();
  if (clean) {
    window.sessionStorage.setItem(ADMIN_SECRET_KEY, clean);
  } else {
    window.sessionStorage.removeItem(ADMIN_SECRET_KEY);
  }
}

async function request(path, { method = 'GET', payload, adminSecret } = {}) {
  const headers = { Accept: 'application/json' };
  let body;

  if (payload !== undefined) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(payload);
  }

  if (adminSecret) {
    headers['X-Admin-Secret'] = adminSecret;
  }

  const response = await fetch(`${API_BASE_URL}${path}`, {
    method,
    headers,
    body,
  });
  const data = await response.json().catch(() => ({}));

  if (!response.ok || data.ok === false) {
    const error = new Error(data.error || data.message || `HTTP ${response.status}`);
    error.status = response.status;
    throw error;
  }

  return data;
}

export async function trackEvent(eventType, metadata = {}) {
  return request('/events', {
    method: 'POST',
    payload: {
      event_type: eventType,
      path: window.location.pathname,
      anonymous_id: getAnonymousId(),
      metadata,
    },
  });
}

export async function createCheckout({ paymentProvider, licenseType, email }) {
  return request('/checkout/create', {
    method: 'POST',
    payload: {
      payment_provider: paymentProvider,
      license_type: licenseType,
      email,
      path: window.location.pathname,
      anonymous_id: getAnonymousId(),
    },
  });
}

export async function recordMacDownload(version = 'latest') {
  return request('/downloads/macos', {
    method: 'POST',
    payload: {
      version,
      path: window.location.pathname,
      anonymous_id: getAnonymousId(),
    },
  });
}

export const adminApi = {
  get(path) {
    return request(path, { adminSecret: getAdminSecret() });
  },
  patch(path, payload) {
    return request(path, { method: 'PATCH', payload, adminSecret: getAdminSecret() });
  },
  delete(path) {
    return request(path, { method: 'DELETE', adminSecret: getAdminSecret() });
  },
};

