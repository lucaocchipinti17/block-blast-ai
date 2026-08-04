const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL || 'http://127.0.0.1:5000').replace(/\/$/, '');
const WEB_TOKEN_KEY = 'bb_web_access_token';
const ANONYMOUS_ID_KEY = 'bb_anonymous_id';

function getAnonymousId() {
  let value = window.localStorage.getItem(ANONYMOUS_ID_KEY);
  if (!value) {
    value = crypto.randomUUID();
    window.localStorage.setItem(ANONYMOUS_ID_KEY, value);
  }
  return value;
}

export function getWebToken() {
  return window.localStorage.getItem(WEB_TOKEN_KEY) || '';
}

export function setWebToken(token) {
  const clean = String(token || '').trim();
  if (clean) {
    window.localStorage.setItem(WEB_TOKEN_KEY, clean);
  } else {
    window.localStorage.removeItem(WEB_TOKEN_KEY);
  }
}

async function request(path, { method = 'GET', payload, authToken = getWebToken() } = {}) {
  const headers = { Accept: 'application/json' };
  let body;

  if (payload !== undefined) {
    headers['Content-Type'] = 'application/json';
    body = JSON.stringify(payload);
  }

  if (authToken) {
    headers.Authorization = `Bearer ${authToken}`;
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

export async function webLogin({ email, confirmEmail, password }) {
  const data = await request('/web/auth/login', {
    method: 'POST',
    authToken: '',
    payload: {
      email,
      confirm_email: confirmEmail,
      password,
    },
  });
  setWebToken(data.access_token);
  return data;
}

export async function webMe() {
  return request('/web/auth/me');
}

export async function webLicenses() {
  return request('/web/licenses');
}

export async function webLogout() {
  try {
    return await request('/web/auth/logout', { method: 'POST' });
  } finally {
    setWebToken('');
  }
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
    return request(path);
  },
  patch(path, payload) {
    return request(path, { method: 'PATCH', payload });
  },
  delete(path) {
    return request(path, { method: 'DELETE' });
  },
};
