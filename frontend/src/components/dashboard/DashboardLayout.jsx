import React from 'react';
import { Outlet } from 'react-router-dom';
import DashboardSidebar from './DashboardSidebar';
import DashboardMobileHeader from './DashboardMobileHeader';

export default function DashboardLayout() {
  return (
    <div className="min-h-screen bg-obsidian font-mono text-foreground lg:flex">
      <DashboardSidebar />
      <div className="flex-1 min-h-screen">
        <DashboardMobileHeader />
        <main className="p-6 md:p-10">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
