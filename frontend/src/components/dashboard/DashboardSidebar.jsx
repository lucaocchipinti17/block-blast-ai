import React from 'react';
import { Link, useLocation } from 'react-router-dom';
import { Download, Key, LayoutDashboard, LogOut, ShieldAlert, ShoppingCart } from 'lucide-react';
import { useAuth } from '@/lib/AuthContext';

const navItems = [
  { icon: LayoutDashboard, label: 'OVERVIEW', path: '/dashboard' },
  { icon: Key, label: 'LICENSES', path: '/dashboard/licenses' },
  { icon: ShoppingCart, label: 'PURCHASE', path: '/dashboard/purchase' },
  { icon: Download, label: 'DOWNLOAD', path: '/dashboard/download' },
];

export default function DashboardSidebar() {
  const location = useLocation();
  const { user, logout } = useAuth();

  return (
    <aside className="w-64 bg-obsidian border-r border-carbon min-h-screen flex-col shrink-0 hidden lg:flex">
      <div className="p-6 border-b border-carbon">
        <Link to="/" className="text-signal font-bold text-sm tracking-widest">
          BB//SOLVER
        </Link>
        <p className="text-[10px] text-muted-foreground tracking-wider mt-1">LICENSE OPERATIONS CONSOLE</p>
      </div>

      <nav className="flex-1 p-4 space-y-1">
        {navItems.map((item) => {
          const isActive = location.pathname === item.path;

          return (
            <Link
              key={item.path}
              to={item.path}
              className={`flex items-center gap-3 px-4 py-2.5 text-xs tracking-wider transition-all ${
                isActive
                  ? 'bg-signal/10 text-signal border-l-2 border-signal'
                  : 'text-muted-foreground hover:text-foreground hover:bg-carbon/50 border-l-2 border-transparent'
              }`}
            >
              <item.icon className="w-4 h-4" />
              {item.label}
            </Link>
          );
        })}
      </nav>

      <div className="p-4 border-t border-carbon space-y-1">
        {user?.role === 'admin' && (
          <Link
            to="/admin"
            className={`flex items-center gap-3 px-4 py-2.5 text-xs tracking-wider transition-all ${
              location.pathname === '/admin'
                ? 'bg-signal/10 text-signal border-l-2 border-signal'
                : 'text-muted-foreground hover:text-signal hover:bg-carbon/50 border-l-2 border-transparent'
            }`}
          >
            <ShieldAlert className="w-4 h-4" />
            ADMIN
          </Link>
        )}

        <button
          type="button"
          onClick={() => logout('/login')}
          className="flex items-center gap-3 px-4 py-2.5 text-xs tracking-wider text-muted-foreground hover:text-signal transition-colors w-full"
        >
          <LogOut className="w-4 h-4" />
          DISCONNECT
        </button>
      </div>
    </aside>
  );
}
