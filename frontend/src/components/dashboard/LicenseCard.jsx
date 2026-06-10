import React from 'react';
import { format } from 'date-fns';
import { ArrowRightLeft, Circle, Key } from 'lucide-react';

const statusColors = {
  active: 'text-green-400',
  inactive: 'text-muted-foreground',
  expired: 'text-signal',
  transferring: 'text-ember',
  pending: 'text-ember',
};

export default function LicenseCard({ license, onTransfer }) {
  return (
    <div className="border border-carbon bg-carbon/30 p-6 hover:border-signal/20 transition-colors">
      <div className="flex items-start justify-between mb-4">
        <div className="flex items-center gap-3">
          <Key className="w-5 h-5 text-signal" />
          <div>
            <p className="text-xs font-bold tracking-wider text-foreground">{license.license_key}</p>
            <div className="flex items-center gap-2 mt-1">
              <Circle className={`w-2 h-2 fill-current ${statusColors[license.status]}`} />
              <span className={`text-[10px] tracking-wider uppercase ${statusColors[license.status]}`}>
                {license.status}
              </span>
            </div>
          </div>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-4 mb-4 text-[11px]">
        <div>
          <p className="text-muted-foreground tracking-wider mb-0.5">HWID</p>
          <p className="text-foreground font-medium">{license.hwid || 'UNASSIGNED'}</p>
        </div>
        <div>
          <p className="text-muted-foreground tracking-wider mb-0.5">PURCHASED</p>
          <p className="text-foreground font-medium">
            {license.purchase_date ? format(new Date(license.purchase_date), 'MMM dd, yyyy') : '-'}
          </p>
        </div>
      </div>

      {license.transfer_history?.length > 0 && (
        <div className="border-t border-carbon pt-3 mb-4">
          <p className="text-[10px] text-muted-foreground tracking-wider mb-2">
            TRANSFER LOG ({license.transfer_history.length})
          </p>
          <div className="space-y-1 max-h-24 overflow-y-auto">
            {license.transfer_history.map((entry) => (
              <p key={entry.transferred_at} className="text-[10px] text-muted-foreground">
                {entry.from_hwid} to {entry.to_hwid}
              </p>
            ))}
          </div>
        </div>
      )}

      <button
        type="button"
        onClick={() => onTransfer(license)}
        className="w-full flex items-center justify-center gap-2 text-[11px] tracking-[0.15em] border border-carbon hover:border-ember hover:text-ember py-2.5"
      >
        <ArrowRightLeft className="w-3 h-3" />
        RE-ASSIGN HWID
      </button>
    </div>
  );
}
