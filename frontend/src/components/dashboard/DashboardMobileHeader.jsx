import React, { useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import { AnimatePresence, motion } from 'framer-motion';
import { Download, Key, LayoutDashboard, LogOut, Menu, ShieldAlert, ShoppingCart, X } from 'lucide-react';
import { useAuth } from '@/lib/AuthContext';

const navItems = [
  { icon: LayoutDashboard, label: 'OVERVIEW', path: '/dashboard' },
  { icon: Key, label: 'LICENSES', path: '/dashboard/licenses' },
  { icon: ShoppingCart, label: 'PURCHASE', path: '/dashboard/purchase' },
  { icon: Download, label: 'DOWNLOAD', path: '/dashboard/download' },
];

export default function DashboardMobileHeader() {
  const [open, setOpen] = useState(false);
  const location = useLocation();
  const { user, logout } = useAuth();

  return (
    <div className="lg:hidden border-b border-carbon">
      <div className="flex items-center justify-between px-4 py-3">
        <Link to="/" className="text-signal font-bold text-sm tracking-widest">
          BB//SOLVER
        </Link>

        <button type="button" onClick={() => setOpen((current) => !current)} className="text-muted-foreground">
          {open ? <X className="w-5 h-5" /> : <Menu className="w-5 h-5" />}
        </button>
      </div>

      <AnimatePresence>
        {open && (
          <motion.nav
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            className="overflow-hidden border-t border-carbon"
          >
            {navItems.map((item) => {
              const isActive = location.pathname === item.path;

              return (
                <Link
                  key={item.path}
                  to={item.path}
                  onClick={() => setOpen(false)}
                  className={`flex items-center gap-3 px-6 py-3 text-xs tracking-wider ${
                    isActive ? 'text-signal bg-signal/10' : 'text-muted-foreground'
                  }`}
                >
                  <item.icon className="w-4 h-4" />
                  {item.label}
                </Link>
              );
            })}

            {user?.role === 'admin' && (
              <Link
                to="/admin"
                onClick={() => setOpen(false)}
                className={`flex items-center gap-3 px-6 py-3 text-xs tracking-wider ${
                  location.pathname === '/admin' ? 'text-signal bg-signal/10' : 'text-muted-foreground'
                }`}
              >
                <ShieldAlert className="w-4 h-4" />
                ADMIN
              </Link>
            )}

            <button
              type="button"
              onClick={() => logout('/login')}
              className="flex items-center gap-3 px-6 py-3 text-xs tracking-wider text-muted-foreground w-full border-t border-carbon"
            >
              <LogOut className="w-4 h-4" />
              DISCONNECT
            </button>
          </motion.nav>
        )}
      </AnimatePresence>
    </div>
  );
}
