import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { Shield, LockKeyhole, UserRound } from 'lucide-react';
import { useAuth } from '@/lib/AuthContext';

export default function Login() {
  const navigate = useNavigate();
  const { login, isLoadingAuth, authError } = useAuth();
  const [form, setForm] = useState({ email: '', confirmEmail: '', password: '' });
  const [localError, setLocalError] = useState('');

  const handleSubmit = async (event) => {
    event.preventDefault();
    setLocalError('');

    try {
      const nextUser = await login(form);
      navigate(nextUser.role === 'admin' ? '/admin' : '/dashboard');
    } catch (error) {
      setLocalError(error.message || 'Invalid email or password');
    }
  };

  return (
    <div className="min-h-screen bg-obsidian font-mono text-foreground relative overflow-hidden">
      <div className="absolute inset-0 bg-[radial-gradient(circle_at_top,rgba(239,68,68,0.18),transparent_32%),linear-gradient(135deg,rgba(24,24,27,0.98),rgba(9,9,11,0.98))]" />
      <div className="relative min-h-screen flex items-center justify-center px-6 py-16">
        <div className="w-full max-w-md border border-carbon bg-black/30 backdrop-blur-sm">
          <div className="border-b border-carbon px-6 py-5">
            <p className="text-xs text-signal tracking-[0.3em] mb-2">ACCOUNT ACCESS</p>
            <h1 className="text-2xl font-extrabold tracking-tight">LICENSE <span className="text-ember">PORTAL</span></h1>
          </div>

          <form onSubmit={handleSubmit} className="p-6 space-y-5">
            <div className="border border-carbon bg-carbon/20 px-4 py-3 text-[11px] text-muted-foreground leading-relaxed">
              Log in to purchase, download, or manage licenses. New users are created automatically after confirming their email. Admin access uses admin / admin.
            </div>

            <label className="block space-y-2">
              <span className="text-[10px] tracking-[0.2em] text-muted-foreground">EMAIL OR ADMIN LOGIN</span>
              <div className="flex items-center gap-3 border border-carbon bg-carbon/20 px-3">
                <UserRound className="w-4 h-4 text-muted-foreground" />
                <input
                  value={form.email}
                  onChange={(event) => setForm((current) => ({ ...current, email: event.target.value }))}
                  className="w-full bg-transparent py-3 text-sm outline-none"
                  autoComplete="username"
                />
              </div>
            </label>

            <label className="block space-y-2">
              <span className="text-[10px] tracking-[0.2em] text-muted-foreground">CONFIRM EMAIL</span>
              <div className="flex items-center gap-3 border border-carbon bg-carbon/20 px-3">
                <UserRound className="w-4 h-4 text-muted-foreground" />
                <input
                  value={form.confirmEmail}
                  onChange={(event) => setForm((current) => ({ ...current, confirmEmail: event.target.value }))}
                  className="w-full bg-transparent py-3 text-sm outline-none"
                  autoComplete="email"
                  placeholder="Required for new user accounts"
                />
              </div>
            </label>

            <label className="block space-y-2">
              <span className="text-[10px] tracking-[0.2em] text-muted-foreground">PASSWORD</span>
              <div className="flex items-center gap-3 border border-carbon bg-carbon/20 px-3">
                <LockKeyhole className="w-4 h-4 text-muted-foreground" />
                <input
                  type="password"
                  value={form.password}
                  onChange={(event) => setForm((current) => ({ ...current, password: event.target.value }))}
                  className="w-full bg-transparent py-3 text-sm outline-none"
                  autoComplete="current-password"
                />
              </div>
            </label>

            {(localError || authError?.type === 'invalid_credentials') && (
              <div className="border border-signal/40 bg-signal/10 px-4 py-3 text-[11px] text-signal">
                {localError || authError?.message}
              </div>
            )}

            <button
              type="submit"
              disabled={isLoadingAuth}
              className="w-full flex items-center justify-center gap-2 border border-signal bg-signal/10 hover:bg-signal/20 py-3 text-xs tracking-[0.2em] text-signal transition-colors disabled:opacity-50"
            >
              <Shield className="w-4 h-4" />
              {isLoadingAuth ? 'AUTHENTICATING...' : 'CONTINUE'}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}
