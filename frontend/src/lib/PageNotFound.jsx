import React from 'react';
import { useLocation } from 'react-router-dom';
import { useAuth } from '@/lib/AuthContext';

export default function PageNotFound() {
  const location = useLocation();
  const pageName = location.pathname.substring(1);
  const { user, isAuthenticated, isLoadingAuth } = useAuth();

  return (
    <div className="min-h-screen flex items-center justify-center p-6 bg-obsidian font-mono">
      <div className="max-w-md w-full">
        <div className="text-center space-y-6">
          <div className="space-y-2">
            <h1 className="text-7xl font-extrabold text-signal">404</h1>
            <div className="h-px w-16 bg-carbon mx-auto" />
          </div>

          <div className="space-y-3">
            <h2 className="text-xl font-bold text-foreground tracking-wider">NODE NOT FOUND</h2>
            <p className="text-xs text-muted-foreground tracking-wider leading-relaxed">
              TARGET <span className="font-bold text-ember">"{pageName}"</span> DOES NOT EXIST IN THIS SYSTEM
            </p>
          </div>

          {!isLoadingAuth && isAuthenticated && user?.role === 'admin' && (
            <div className="mt-8 p-4 bg-carbon/50 border border-carbon">
              <div className="text-left space-y-1">
                <p className="text-xs font-bold text-ember tracking-wider">ADMIN NOTICE</p>
                <p className="text-[11px] text-muted-foreground leading-relaxed">
                  This standalone route has not been implemented yet.
                </p>
              </div>
            </div>
          )}

          <div className="pt-6">
            <button
              type="button"
              onClick={() => window.location.assign('/')}
              className="inline-flex items-center px-6 py-2.5 text-xs font-semibold tracking-[0.2em] text-foreground bg-carbon border border-carbon hover:border-signal transition-colors"
            >
              RETURN TO BASE
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
