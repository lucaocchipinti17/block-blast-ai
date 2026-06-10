import React, { useEffect, useMemo, useState } from 'react';
import { Ban, Clock, Download, Key, RefreshCw, Shield, Trash2, Users, Wifi } from 'lucide-react';
import { Link } from 'react-router-dom';
import { format } from 'date-fns';
import { adminApi, getAdminSecret, setAdminSecret } from '@/lib/backendApi';
import { useAuth } from '@/lib/AuthContext';

const metricLabels = {
  users_total: 'TOTAL USERS',
  licenses_active: 'ACTIVE LICENSES',
  online_now: 'ONLINE NOW',
  downloads_total: 'DOWNLOADS',
  trials_total: 'TRIALS STARTED',
  page_views: 'PAGE VIEWS',
  interactions: 'INTERACTIONS',
  checkout_sessions_total: 'CHECKOUTS',
};

const statusColors = {
  active: 'text-green-400',
  pending: 'text-ember',
  expired: 'text-signal',
  revoked: 'text-signal',
  suspended: 'text-signal',
  cancelled: 'text-muted-foreground',
};

function safeDate(value) {
  if (!value) {
    return '-';
  }
  try {
    return format(new Date(value), 'MMM dd HH:mm');
  } catch {
    return '-';
  }
}

export default function Admin() {
  const { user } = useAuth();
  const [secretInput, setSecretInput] = useState(getAdminSecret());
  const [data, setData] = useState(null);
  const [error, setError] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [processing, setProcessing] = useState(null);

  const loadAdminData = async () => {
    setError('');
    setIsLoading(true);
    try {
      setAdminSecret(secretInput);
      const [
        metrics,
        users,
        licenses,
        devices,
        sessions,
        trials,
        events,
        downloads,
        activationKeys,
      ] = await Promise.all([
        adminApi.get('/admin/metrics'),
        adminApi.get('/admin/users'),
        adminApi.get('/admin/licenses'),
        adminApi.get('/admin/devices'),
        adminApi.get('/admin/auth_sessions'),
        adminApi.get('/admin/trials'),
        adminApi.get('/admin/events?limit=60'),
        adminApi.get('/admin/downloads?limit=60'),
        adminApi.get('/admin/activation_keys'),
      ]);

      setData({
        metrics: metrics.metrics,
        users: users.users,
        licenses: licenses.licenses,
        devices: devices.devices,
        sessions: sessions.auth_sessions,
        trials: trials.trials,
        events: events.events,
        downloads: downloads.downloads,
        activationKeys: activationKeys.activation_keys,
      });
    } catch (loadError) {
      setData(null);
      setError(loadError.message || 'Could not load admin data.');
    } finally {
      setIsLoading(false);
    }
  };

  useEffect(() => {
    if (secretInput) {
      loadAdminData();
    }
  }, []);

  const licensesByUser = useMemo(() => {
    const grouped = new Map();
    for (const license of data?.licenses || []) {
      const key = license.user_id || 'unassigned';
      grouped.set(key, [...(grouped.get(key) || []), license]);
    }
    return grouped;
  }, [data?.licenses]);

  const handleRevoke = async (license) => {
    setProcessing(`license-${license.id}`);
    try {
      await adminApi.patch(`/admin/licenses/${license.id}`, {
        status: 'suspended',
        admin_notes: 'Suspended from admin dashboard',
      });
      await loadAdminData();
    } finally {
      setProcessing(null);
    }
  };

  const handleBan = async (listedUser) => {
    setProcessing(`user-${listedUser.id}`);
    try {
      await adminApi.patch(`/admin/users/${listedUser.id}`, {
        is_active: false,
        admin_notes: 'Deactivated from admin dashboard',
      });
      await loadAdminData();
    } finally {
      setProcessing(null);
    }
  };

  const handleRevokeSession = async (session) => {
    setProcessing(`session-${session.id}`);
    try {
      await adminApi.patch(`/admin/auth_sessions/${session.id}`, {
        status: 'revoked',
        revoke_reason: 'manual_admin_revoke',
      });
      await loadAdminData();
    } finally {
      setProcessing(null);
    }
  };

  if (user?.role !== 'admin') {
    return (
      <div className="min-h-screen bg-obsidian font-mono flex items-center justify-center">
        <div className="text-center">
          <Shield className="w-12 h-12 text-signal mx-auto mb-4" />
          <p className="text-xs text-signal tracking-[0.3em] mb-2">ACCESS DENIED</p>
          <Link to="/" className="text-xs text-ember tracking-wider hover:text-ember/80">
            RETURN TO BASE
          </Link>
        </div>
      </div>
    );
  }

  return (
    <div className="min-h-screen bg-obsidian font-mono text-foreground">
      <div className="border-b border-carbon px-6 py-4 flex items-center justify-between">
        <div>
          <p className="text-xs text-signal tracking-[0.3em]">// ADMIN CONSOLE</p>
          <h1 className="text-lg font-extrabold tracking-tight mt-0.5">
            OPERATOR COMMAND <span className="text-signal">CENTER</span>
          </h1>
        </div>
        <Link to="/dashboard" className="text-xs text-muted-foreground hover:text-ember tracking-wider transition-colors">
          DASHBOARD
        </Link>
      </div>

      <div className="max-w-7xl mx-auto px-6 py-8 space-y-8">
        <form
          onSubmit={(event) => {
            event.preventDefault();
            loadAdminData();
          }}
          className="border border-carbon bg-carbon/20 p-4 flex flex-col md:flex-row gap-3 md:items-end"
        >
          <label className="flex-1">
            <span className="block text-[10px] text-muted-foreground tracking-[0.2em] mb-2">ADMIN API SECRET</span>
            <input
              type="password"
              value={secretInput}
              onChange={(event) => setSecretInput(event.target.value)}
              className="w-full bg-obsidian border border-carbon px-3 py-2 text-sm outline-none focus:border-signal"
              placeholder="X-Admin-Secret"
            />
          </label>
          <button
            type="submit"
            disabled={isLoading || !secretInput.trim()}
            className="inline-flex items-center justify-center gap-2 border border-signal bg-signal/10 px-5 py-2 text-xs tracking-[0.2em] text-signal disabled:opacity-50"
          >
            <RefreshCw className={`w-4 h-4 ${isLoading ? 'animate-spin' : ''}`} />
            LOAD LIVE DATA
          </button>
        </form>

        {error && (
          <div className="border border-signal/40 bg-signal/10 px-4 py-3 text-xs text-signal">{error}</div>
        )}

        {data && (
          <>
            <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
              {Object.entries(metricLabels).map(([key, label]) => (
                <div key={key} className="border border-carbon bg-carbon/30 p-4">
                  <p className="text-[10px] text-muted-foreground tracking-wider mb-1">{label}</p>
                  <p className="text-2xl font-bold text-signal">{data.metrics?.[key] ?? 0}</p>
                </div>
              ))}
            </div>

            <section>
              <p className="text-xs text-ember tracking-[0.3em] mb-4">// USERS & LICENSES</p>
              <div className="border border-carbon divide-y divide-carbon">
                {data.users.map((listedUser) => {
                  const userLicenses = licensesByUser.get(listedUser.id) || [];
                  const isBanning = processing === `user-${listedUser.id}`;

                  return (
                    <div key={listedUser.id} className="px-5 py-4">
                      <div className="flex flex-col md:flex-row md:items-center justify-between gap-3">
                        <div className="flex items-center gap-3">
                          <Users className="w-4 h-4 text-muted-foreground" />
                          <div>
                            <p className="text-xs font-bold text-foreground">{listedUser.email}</p>
                            <p className="text-[10px] text-muted-foreground tracking-wider">
                              {listedUser.role.toUpperCase()} · {listedUser.is_active ? 'ACTIVE' : 'DISABLED'} · {userLicenses.length} license(s)
                            </p>
                          </div>
                        </div>
                        <button
                          type="button"
                          onClick={() => handleBan(listedUser)}
                          disabled={Boolean(processing) || !listedUser.is_active}
                          className="inline-flex items-center justify-center gap-1.5 border border-signal/30 text-signal hover:bg-signal/10 px-3 py-1.5 text-[10px] tracking-wider transition-colors disabled:opacity-50"
                        >
                          <Ban className="w-3 h-3" />
                          {isBanning ? 'DISABLING...' : 'DISABLE USER'}
                        </button>
                      </div>

                      {userLicenses.length > 0 && (
                        <div className="mt-4 overflow-x-auto">
                          <table className="w-full text-left text-[10px]">
                            <thead className="text-muted-foreground tracking-wider">
                              <tr>
                                <th className="py-2 pr-4">TYPE</th>
                                <th className="py-2 pr-4">STATUS</th>
                                <th className="py-2 pr-4">EXPIRES</th>
                                <th className="py-2 pr-4">PAYMENT</th>
                                <th className="py-2 text-right">ACTION</th>
                              </tr>
                            </thead>
                            <tbody>
                              {userLicenses.map((license) => (
                                <tr key={license.id} className="border-t border-carbon/60">
                                  <td className="py-2 pr-4">{license.license_type}</td>
                                  <td className={`py-2 pr-4 uppercase ${statusColors[license.status] || 'text-muted-foreground'}`}>{license.status}</td>
                                  <td className="py-2 pr-4 text-muted-foreground">{safeDate(license.expires_at)}</td>
                                  <td className="py-2 pr-4 text-muted-foreground">
                                    {license.payment_provider || '-'} {license.amount_cents ? `$${(license.amount_cents / 100).toFixed(2)}` : ''}
                                  </td>
                                  <td className="py-2 text-right">
                                    <button
                                      type="button"
                                      onClick={() => handleRevoke(license)}
                                      disabled={Boolean(processing) || license.status !== 'active'}
                                      className="inline-flex items-center gap-1.5 border border-carbon hover:border-signal/50 text-muted-foreground hover:text-signal px-3 py-1.5 tracking-wider transition-colors disabled:opacity-40"
                                    >
                                      <Trash2 className="w-3 h-3" />
                                      {processing === `license-${license.id}` ? 'SUSPENDING...' : 'SUSPEND'}
                                    </button>
                                  </td>
                                </tr>
                              ))}
                            </tbody>
                          </table>
                        </div>
                      )}
                    </div>
                  );
                })}
              </div>
            </section>

            <div className="grid grid-cols-1 xl:grid-cols-2 gap-8">
              <section>
                <p className="text-xs text-ember tracking-[0.3em] mb-4">// LIVE SESSIONS</p>
                <div className="border border-carbon divide-y divide-carbon max-h-96 overflow-y-auto">
                  {data.sessions.length === 0 ? (
                    <div className="p-5 text-xs text-muted-foreground">NO SESSIONS</div>
                  ) : (
                    data.sessions.map((session) => (
                      <div key={session.id} className="px-5 py-3 flex items-center justify-between gap-3">
                        <div className="min-w-0">
                          <div className="flex items-center gap-2">
                            <Wifi className={`w-3 h-3 ${statusColors[session.status] || 'text-muted-foreground'}`} />
                            <p className="text-[11px] font-bold truncate">{session.user_email || session.user_id}</p>
                          </div>
                          <p className="text-[10px] text-muted-foreground mt-1">
                            {session.device_label || session.device_id} · lease {safeDate(session.lease_expires_at)}
                          </p>
                        </div>
                        <button
                          type="button"
                          onClick={() => handleRevokeSession(session)}
                          disabled={Boolean(processing) || session.status !== 'active'}
                          className="border border-carbon px-3 py-1.5 text-[10px] text-muted-foreground hover:text-signal hover:border-signal/50 disabled:opacity-40"
                        >
                          REVOKE
                        </button>
                      </div>
                    ))
                  )}
                </div>
              </section>

              <section>
                <p className="text-xs text-ember tracking-[0.3em] mb-4">// TRIALS & DOWNLOADS</p>
                <div className="border border-carbon divide-y divide-carbon max-h-96 overflow-y-auto">
                  {[...data.trials.slice(0, 20).map((trial) => ({
                    id: `trial-${trial.id}`,
                    icon: Clock,
                    label: `${trial.user_email || 'unknown'} · ${trial.status}`,
                    detail: `expires ${safeDate(trial.expires_at)} · ${trial.device_label || trial.hwid_hash_prefix}`,
                    tone: statusColors[trial.status] || 'text-muted-foreground',
                  })), ...data.downloads.slice(0, 20).map((download) => ({
                    id: `download-${download.id}`,
                    icon: Download,
                    label: `macOS download · ${download.version || 'latest'}`,
                    detail: `${safeDate(download.created_at)} · ${download.ip_address || 'unknown ip'}`,
                    tone: 'text-ember',
                  }))].map((entry) => (
                    <div key={entry.id} className="px-5 py-3 flex items-start gap-3">
                      <entry.icon className={`w-3 h-3 mt-0.5 ${entry.tone}`} />
                      <div>
                        <p className="text-[11px] text-foreground">{entry.label}</p>
                        <p className="text-[10px] text-muted-foreground mt-1">{entry.detail}</p>
                      </div>
                    </div>
                  ))}
                </div>
              </section>
            </div>

            <section>
              <p className="text-xs text-ember tracking-[0.3em] mb-4">// RECENT WEBSITE EVENTS</p>
              <div className="border border-carbon divide-y divide-carbon max-h-96 overflow-y-auto">
                {data.events.length === 0 ? (
                  <div className="p-5 text-xs text-muted-foreground">NO EVENTS</div>
                ) : (
                  data.events.map((event) => (
                    <div key={event.id} className="flex items-start gap-4 px-5 py-3 hover:bg-carbon/10">
                      <Clock className="w-3 h-3 text-muted-foreground mt-0.5 shrink-0" />
                      <div className="flex-1 min-w-0">
                        <div className="flex items-center gap-3 flex-wrap">
                          <span className="text-[10px] font-bold tracking-wider uppercase text-ember">
                            {String(event.event_type || '').replace('_', ' ')}
                          </span>
                          <span className="text-[10px] text-foreground">{event.path || '-'}</span>
                          <span className="text-[10px] text-muted-foreground">{event.anonymous_id || '-'}</span>
                        </div>
                      </div>
                      <span className="text-[10px] text-muted-foreground shrink-0">{safeDate(event.created_at)}</span>
                    </div>
                  ))
                )}
              </div>
            </section>
          </>
        )}
      </div>
    </div>
  );
}
