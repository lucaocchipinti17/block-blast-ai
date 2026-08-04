import React, { createContext, useContext, useEffect, useMemo, useState } from 'react';
import { createCheckout, getWebToken, recordMacDownload, webLicenses, webLogin, webLogout, webMe } from '@/lib/backendApi';

const AuthContext = createContext(null);

const STORAGE_KEYS = {
  data: 'bb_dashboard_data_v3',
};

function createId(prefix) {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}-${crypto.randomUUID()}`;
  }

  return `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function createSeedData() {
  return {
    users: [],
    licenses: [],
    logs: [],
  };
}

function readStorage(key, fallback) {
  try {
    const value = window.localStorage.getItem(key);
    return value ? JSON.parse(value) : fallback;
  } catch {
    return fallback;
  }
}

function persistStorage(key, value) {
  window.localStorage.setItem(key, JSON.stringify(value));
}

function stripeDisplayId(value) {
  const clean = String(value || '').replace(/[^a-zA-Z0-9]/g, '').toUpperCase();
  return clean ? `STRIPE-${clean.slice(-10)}` : 'STRIPE-PENDING';
}

function mapServerLicense(license) {
  return {
    id: license.id,
    backend_id: license.id,
    source: 'backend',
    license_key: license.payment_provider === 'stripe'
      ? stripeDisplayId(license.payment_reference || license.id)
      : `LICENSE-${String(license.id || '').slice(0, 8).toUpperCase()}`,
    created_by: license.user_email,
    hwid: null,
    status: license.status,
    license_type: license.license_type,
    payment_provider: license.payment_provider || 'manual',
    amount_cents: license.amount_cents ?? 0,
    purchase_date: license.created_at,
    transfer_history: [],
    created_date: license.created_at,
    updated_date: license.updated_at,
  };
}

function mapServerCheckout(checkout) {
  return {
    id: checkout.id,
    backend_id: checkout.id,
    source: 'backend',
    license_key: checkout.license_type === 'trial' ? 'TRIAL-STARTS-IN-APP' : stripeDisplayId(checkout.payment_reference),
    created_by: checkout.email,
    hwid: null,
    status: checkout.status,
    license_type: checkout.license_type,
    payment_provider: checkout.payment_provider,
    amount_cents: checkout.amount_cents ?? 0,
    purchase_date: checkout.created_at,
    transfer_history: [],
    created_date: checkout.created_at,
    updated_date: checkout.updated_at,
  };
}

export const AuthProvider = ({ children }) => {
  const [data, setData] = useState(() => createSeedData());
  const [user, setUser] = useState(null);
  const [isLoadingAuth, setIsLoadingAuth] = useState(true);
  const [authError, setAuthError] = useState(null);

  const mergeServerDashboardData = (payload) => {
    const serverLicenses = (payload?.licenses || []).map(mapServerLicense);
    const serverCheckouts = (payload?.checkout_sessions || [])
      .filter((checkout) => !checkout.license_id)
      .map(mapServerCheckout);
    const serverRecords = [...serverLicenses, ...serverCheckouts];
    const serverIds = new Set(serverRecords.map((record) => record.backend_id));

    setData((current) => {
      const localRecords = current.licenses.filter((license) => (
        license.source !== 'backend' && !serverIds.has(license.backend_id || license.id)
      ));
      const next = {
        ...current,
        licenses: [...serverRecords, ...localRecords],
      };
      persistStorage(STORAGE_KEYS.data, next);
      return next;
    });
  };

  const refreshServerLicenses = async () => {
    const payload = await webLicenses();
    mergeServerDashboardData(payload);
    return payload;
  };

  useEffect(() => {
    const storedData = readStorage(STORAGE_KEYS.data, null) ?? createSeedData();

    persistStorage(STORAGE_KEYS.data, storedData);
    setData(storedData);

    const token = getWebToken();
    if (!token) {
      setIsLoadingAuth(false);
      return;
    }

    webMe()
      .then(async (session) => {
        setUser(session.user);
        await webLicenses().then(mergeServerDashboardData).catch(() => undefined);
      })
      .catch(() => {
        setUser(null);
      })
      .finally(() => setIsLoadingAuth(false));
  }, []);

  const commitData = (updater) => {
    setData((current) => {
      const next = typeof updater === 'function' ? updater(current) : updater;
      persistStorage(STORAGE_KEYS.data, next);
      return next;
    });
  };

  const createLog = (action, licenseKey, details, extra = {}) => ({
    id: createId('log'),
    action,
    license_key: licenseKey,
    user_email: extra.user_email ?? user?.email ?? 'unknown',
    hwid: extra.hwid ?? null,
    details,
    api_status: extra.api_status ?? 'success',
    created_date: new Date().toISOString(),
  });

  const login = async ({ email, confirmEmail, password }) => {
    setAuthError(null);
    setIsLoadingAuth(true);

    try {
      const session = await webLogin({ email, confirmEmail, password });
      setUser(session.user);
      await refreshServerLicenses().catch(() => undefined);
      return session.user;
    } catch (error) {
      setUser(null);
      setAuthError({
        type: 'invalid_credentials',
        message: error.message,
      });
      throw error;
    } finally {
      setIsLoadingAuth(false);
    }
  };

  const logout = async (redirectTo = '/login') => {
    await webLogout().catch(() => undefined);
    setUser(null);
    setAuthError({
      type: 'auth_required',
      message: 'Authentication required',
    });

    if (redirectTo) {
      window.location.assign(redirectTo);
    }
  };

  const navigateToLogin = () => {
    window.location.assign('/login');
  };

  const purchaseLicense = async (paymentMethod) => {
    const now = new Date().toISOString();
    const checkout = await createCheckout({
      paymentProvider: paymentMethod,
      licenseType: 'paid',
      email: user?.email,
    });
    const nextLicense = {
      id: checkout.checkout_session?.id || createId('checkout'),
      backend_id: checkout.checkout_session?.id,
      source: 'backend',
      license_key: stripeDisplayId(checkout.checkout_session?.payment_reference),
      created_by: user?.email,
      hwid: null,
      status: checkout.checkout_session?.status || 'pending',
      license_type: 'paid',
      payment_provider: paymentMethod,
      amount_cents: checkout.checkout_session?.amount_cents ?? 2000,
      purchase_date: now,
      transfer_history: [],
      created_date: now,
      updated_date: now,
      redirect_url: checkout.checkout_url,
    };

    commitData((current) => ({
      ...current,
      licenses: [...current.licenses, nextLicense],
      logs: [
        createLog('checkout_started', nextLicense.license_key, 'Stripe checkout started. License activates after payment webhook confirmation.'),
        ...current.logs,
      ],
    }));

    if (checkout.checkout_url) {
      window.location.assign(checkout.checkout_url);
    }

    return nextLicense;
  };

  const startTrialCheckout = async () => {
    const now = new Date().toISOString();
    const checkout = await createCheckout({
      paymentProvider: 'stripe',
      licenseType: 'trial',
      email: user?.email,
    });
    const trialRecord = {
      id: checkout.checkout_session?.id || createId('trial'),
      license_key: 'TRIAL-STARTS-IN-APP',
      created_by: user?.email,
      hwid: null,
      status: 'pending',
      license_type: 'trial',
      payment_provider: 'free',
      amount_cents: 0,
      purchase_date: now,
      transfer_history: [],
      created_date: now,
      updated_date: now,
    };

    commitData((current) => ({
      ...current,
      licenses: [...current.licenses, trialRecord],
      logs: [
        createLog('trial_checkout', trialRecord.license_key, 'Trial checkout recorded. Trial clock starts inside the macOS app.'),
        ...current.logs,
      ],
    }));

    return trialRecord;
  };

  const recordDownload = async () => recordMacDownload('latest');

  const unassignLicense = async (licenseId) => {
    const timestamp = new Date().toISOString();
    let updatedLicense = null;

    commitData((current) => {
      const licenses = current.licenses.map((license) => {
        if (license.id !== licenseId) {
          return license;
        }

        updatedLicense = {
          ...license,
          hwid: null,
          transfer_history: [
            ...(license.transfer_history || []),
            {
              from_hwid: license.hwid || 'UNASSIGNED',
              to_hwid: 'UNASSIGNED',
              transferred_at: timestamp,
            },
          ],
          updated_date: timestamp,
        };

        return updatedLicense;
      });

      return {
        ...current,
        licenses,
        logs: updatedLicense
          ? [
              createLog('transfer', updatedLicense.license_key, `HWID unassigned. Previous HWID: ${updatedLicense.hwid || 'UNASSIGNED'}`),
              createLog('hwid_unassigned', updatedLicense.license_key, 'HWID assignment cleared in dashboard state'),
              ...current.logs,
            ]
          : current.logs,
      };
    });
  };

  const revokeLicense = async (licenseId) => {
    const timestamp = new Date().toISOString();
    let updatedLicense = null;

    commitData((current) => {
      const licenses = current.licenses.map((license) => {
        if (license.id !== licenseId) {
          return license;
        }

        updatedLicense = {
          ...license,
          status: 'inactive',
          updated_date: timestamp,
        };

        return updatedLicense;
      });

      return {
        ...current,
        licenses,
        logs: updatedLicense
          ? [
              createLog('revoke', updatedLicense.license_key, 'License revoked by admin', {
                user_email: updatedLicense.created_by,
                hwid: updatedLicense.hwid,
              }),
              ...current.logs,
            ]
          : current.logs,
      };
    });
  };

  const banUser = async (userId) => {
    const targetUser = data.users.find((entry) => entry.id === userId);
    if (!targetUser) {
      return;
    }

    commitData((current) => {
      const affectedLicenses = current.licenses.filter((license) => license.created_by === targetUser.email);
      const licenses = current.licenses.map((license) => (
        license.created_by === targetUser.email
          ? { ...license, status: 'inactive', updated_date: new Date().toISOString() }
          : license
      ));

      return {
        ...current,
        licenses,
        logs: [
          createLog(
            'ban',
            affectedLicenses.map((license) => license.license_key).join(', ') || 'N/A',
            `User banned. ${affectedLicenses.length} license(s) revoked.`,
            { user_email: targetUser.email },
          ),
          ...current.logs,
        ],
      };
    });
  };

  const value = useMemo(() => ({
    user,
    isAuthenticated: Boolean(user),
    isLoadingAuth,
    isLoadingPublicSettings: false,
    authError,
    appPublicSettings: {
      id: 'local-operator',
      public_settings: {
        auth_required: true,
        mode: 'operator',
      },
    },
    users: data.users,
    licenses: data.licenses,
    logs: data.logs,
    login,
    logout,
    navigateToLogin,
    checkAppState: () => undefined,
    purchaseLicense,
    startTrialCheckout,
    recordDownload,
    unassignLicense,
    revokeLicense,
    banUser,
    refreshServerLicenses,
  }), [authError, data.licenses, data.logs, data.users, isLoadingAuth, user]);

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>;
};

export const useAuth = () => {
  const context = useContext(AuthContext);

  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }

  return context;
};
