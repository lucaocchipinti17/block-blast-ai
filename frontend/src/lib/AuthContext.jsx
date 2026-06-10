import React, { createContext, useContext, useEffect, useMemo, useState } from 'react';
import { createCheckout, recordMacDownload } from '@/lib/backendApi';

const AuthContext = createContext(null);

const STORAGE_KEYS = {
  session: 'bb_demo_session_v2',
  data: 'bb_demo_data_v2',
};

const DEMO_USER = {
  id: 'user-admin',
  username: 'admin',
  email: 'admin',
  full_name: 'Administrator',
  role: 'admin',
};

const DASHBOARD_PASSWORD = import.meta.env.VITE_DASHBOARD_PASSWORD || 'admin';

function createId(prefix) {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return `${prefix}-${crypto.randomUUID()}`;
  }

  return `${prefix}-${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

function createSeedData() {
  const now = new Date().toISOString();

  return {
    users: [DEMO_USER],
    licenses: [
      {
        id: 'license-demo-1',
        license_key: 'DEMO-CORE-0001-NODE',
        created_by: DEMO_USER.email,
        hwid: 'MAC-DEMO-LOCAL',
        status: 'active',
        purchase_date: now,
        transfer_history: [],
        created_date: now,
        updated_date: now,
      },
    ],
    logs: [
      {
        id: 'log-demo-1',
        action: 'seed',
        license_key: 'DEMO-CORE-0001-NODE',
        user_email: DEMO_USER.email,
        hwid: 'MAC-DEMO-LOCAL',
        details: 'Seeded local operator data',
        api_status: 'success',
        created_date: now,
      },
    ],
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

function generateLicenseKey() {
  const chars = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789';
  const segments = [];

  for (let segmentIndex = 0; segmentIndex < 4; segmentIndex += 1) {
    let segment = '';

    for (let charIndex = 0; charIndex < 4; charIndex += 1) {
      segment += chars[Math.floor(Math.random() * chars.length)];
    }

    segments.push(segment);
  }

  return segments.join('-');
}

export const AuthProvider = ({ children }) => {
  const [data, setData] = useState(() => createSeedData());
  const [user, setUser] = useState(null);
  const [isLoadingAuth, setIsLoadingAuth] = useState(true);
  const [authError, setAuthError] = useState(null);

  useEffect(() => {
    const storedData = readStorage(STORAGE_KEYS.data, null) ?? createSeedData();
    const storedSession = readStorage(STORAGE_KEYS.session, null);

    persistStorage(STORAGE_KEYS.data, storedData);
    setData(storedData);
    setUser(storedSession);
    setIsLoadingAuth(false);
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
    user_email: extra.user_email ?? user?.email ?? DEMO_USER.email,
    hwid: extra.hwid ?? null,
    details,
    api_status: extra.api_status ?? 'success',
    created_date: new Date().toISOString(),
  });

  const login = async (username, password) => {
    setAuthError(null);
    setIsLoadingAuth(true);

    try {
      if (username !== 'admin' || password !== DASHBOARD_PASSWORD) {
        throw new Error('Invalid username or password');
      }

      persistStorage(STORAGE_KEYS.session, DEMO_USER);
      setUser(DEMO_USER);
      return DEMO_USER;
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

  const logout = (redirectTo = '/login') => {
    window.localStorage.removeItem(STORAGE_KEYS.session);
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
      email: user?.email ?? DEMO_USER.email,
    });
    const licenseKey = checkout.activation_key || generateLicenseKey();
    const nextLicense = {
      id: checkout.checkout_session?.activation_key_id || createId('license'),
      license_key: licenseKey,
      created_by: user?.email ?? DEMO_USER.email,
      hwid: null,
      status: 'active',
      license_type: 'paid',
      payment_provider: paymentMethod,
      amount_cents: checkout.checkout_session?.amount_cents ?? 2000,
      purchase_date: now,
      transfer_history: [],
      created_date: now,
      updated_date: now,
    };

    commitData((current) => ({
      ...current,
      licenses: [...current.licenses, nextLicense],
      logs: [
        createLog('purchase', licenseKey, `License purchased via ${paymentMethod}`),
        createLog('activation_key_created', licenseKey, 'Activation key created by backend checkout'),
        ...current.logs,
      ],
    }));

    return nextLicense;
  };

  const startTrialCheckout = async () => {
    const now = new Date().toISOString();
    const checkout = await createCheckout({
      paymentProvider: 'stripe',
      licenseType: 'trial',
      email: user?.email ?? DEMO_USER.email,
    });
    const trialRecord = {
      id: checkout.checkout_session?.id || createId('trial'),
      license_key: 'TRIAL-STARTS-IN-APP',
      created_by: user?.email ?? DEMO_USER.email,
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
