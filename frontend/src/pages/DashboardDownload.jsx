import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { Apple, CheckCircle, Download, Lock } from 'lucide-react';
import { useAuth } from '@/lib/AuthContext';

export default function DashboardDownload() {
  const { licenses, recordDownload } = useAuth();
  const [isDownloading, setIsDownloading] = useState(false);
  const [downloadMessage, setDownloadMessage] = useState('');
  const activeLicense = licenses.find((license) => license.status === 'active');

  if (!activeLicense) {
    return (
      <div className="max-w-lg mx-auto text-center py-24">
        <Lock className="w-12 h-12 text-signal/40 mx-auto mb-6" />
        <p className="text-xs text-signal tracking-[0.3em] mb-2">// ACCESS RESTRICTED</p>
        <h2 className="text-xl font-extrabold tracking-tight mb-3">
          NO ACTIVE <span className="text-signal">LICENSE</span>
        </h2>
        <p className="text-xs text-muted-foreground leading-relaxed">
          Purchase a license to unlock the macOS download.
        </p>
      </div>
    );
  }

  return (
    <div className="max-w-2xl mx-auto">
      <div className="mb-10">
        <p className="text-xs text-ember tracking-[0.3em] mb-2">// SOFTWARE DISTRIBUTION</p>
        <h1 className="text-2xl md:text-3xl font-extrabold tracking-tight">
          DOWNLOAD <span className="text-signal">CENTER</span>
        </h1>
      </div>

      <div className="flex items-center gap-3 border border-green-500/20 bg-green-500/5 px-5 py-3 mb-8">
        <CheckCircle className="w-4 h-4 text-green-400 shrink-0" />
        <div>
          <p className="text-[10px] text-green-400 tracking-wider">LICENSE VERIFIED</p>
          <p className="text-xs text-muted-foreground font-mono">{activeLicense.license_key}</p>
        </div>
      </div>

      <motion.div
        initial={{ opacity: 0, y: 20 }}
        animate={{ opacity: 1, y: 0 }}
        className="border border-carbon bg-carbon/30 p-8 mb-6"
      >
        <div className="flex items-start justify-between mb-6">
          <div className="flex items-center gap-4">
            <div className="w-12 h-12 border border-carbon flex items-center justify-center">
              <Apple className="w-6 h-6 text-foreground" />
            </div>
            <div>
              <p className="text-sm font-bold tracking-wider">BB_SOLVER_v4.2.1.dmg</p>
              <p className="text-[10px] text-muted-foreground mt-0.5">macOS Universal (Intel + Apple Silicon)</p>
            </div>
          </div>
          <span className="text-[10px] text-muted-foreground border border-carbon px-2 py-1">~48 MB</span>
        </div>

        <div className="grid grid-cols-3 gap-3 mb-6 text-center">
          {[
            { label: 'VERSION', value: 'v4.2.1' },
            { label: 'PLATFORM', value: 'macOS 12+' },
            { label: 'ARCH', value: 'Universal' },
          ].map((spec) => (
            <div key={spec.label} className="border border-carbon/50 py-3">
              <p className="text-[9px] text-muted-foreground tracking-wider mb-1">{spec.label}</p>
              <p className="text-xs font-bold">{spec.value}</p>
            </div>
          ))}
        </div>

        <button
          type="button"
          disabled={isDownloading}
          onClick={async () => {
            setIsDownloading(true);
            setDownloadMessage('');
            try {
              const result = await recordDownload();
              if (result.download_url) {
                window.location.assign(result.download_url);
                return;
              }
              setDownloadMessage('Download recorded. Configure DOWNLOAD_URL_MACOS on the backend to serve the DMG.');
            } catch (error) {
              setDownloadMessage(error.message || 'Download request failed.');
            } finally {
              setIsDownloading(false);
            }
          }}
          className="w-full flex items-center justify-center gap-3 border-2 border-ember bg-ember/10 hover:bg-ember/20 py-4 text-xs tracking-[0.2em] text-ember transition-colors disabled:opacity-50"
        >
          <Download className="w-4 h-4" />
          {isDownloading ? 'PREPARING DOWNLOAD...' : 'DOWNLOAD FOR MACOS'}
        </button>
        {downloadMessage && (
          <p className="mt-3 text-[10px] text-muted-foreground leading-relaxed">{downloadMessage}</p>
        )}
      </motion.div>
    </div>
  );
}
