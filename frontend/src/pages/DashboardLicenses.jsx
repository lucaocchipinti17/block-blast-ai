import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { Plus } from 'lucide-react';
import LicenseCard from '@/components/dashboard/LicenseCard';
import TransferTerminal from '@/components/dashboard/TransferTerminal';
import { useAuth } from '@/lib/AuthContext';

export default function DashboardLicenses() {
  const [transferLicense, setTransferLicense] = useState(null);
  const { licenses } = useAuth();

  return (
    <div>
      <div className="flex items-start justify-between mb-10">
        <div>
          <p className="text-xs text-ember tracking-[0.3em] mb-2">// LICENSE MANAGEMENT</p>
          <h1 className="text-2xl md:text-3xl font-extrabold tracking-tight">
            ACTIVE <span className="text-signal">NODES</span>
          </h1>
        </div>
        <Link
          to="/dashboard/purchase"
          className="flex items-center gap-2 bg-signal hover:bg-signal/90 text-white px-5 py-2.5 text-[11px] tracking-[0.15em] font-semibold transition-all"
        >
          <Plus className="w-4 h-4" />
          NEW NODE
        </Link>
      </div>

      {licenses.length === 0 ? (
        <div className="border border-carbon bg-carbon/30 p-16 text-center">
          <p className="text-muted-foreground text-xs tracking-wider mb-4">NO ACTIVE NODES DETECTED</p>
          <Link
            to="/dashboard/purchase"
            className="inline-flex items-center gap-2 bg-signal hover:bg-signal/90 text-white px-6 py-2.5 text-[11px] tracking-[0.15em] font-semibold transition-all"
          >
            DEPLOY FIRST NODE
          </Link>
        </div>
      ) : (
        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {licenses.map((license) => (
            <LicenseCard key={license.id} license={license} onTransfer={setTransferLicense} />
          ))}
        </div>
      )}

      {transferLicense && (
        <TransferTerminal
          license={transferLicense}
          onClose={() => setTransferLicense(null)}
        />
      )}
    </div>
  );
}
