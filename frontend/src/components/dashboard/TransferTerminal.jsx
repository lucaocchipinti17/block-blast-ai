import React, { useEffect, useState } from 'react';
import { motion } from 'framer-motion';
import { X } from 'lucide-react';
import { useAuth } from '@/lib/AuthContext';

const terminalLines = [
  'Initiating HWID unassign protocol...',
  'Preparing license transfer request...',
  'De-authorizing current node...',
];

export default function TransferTerminal({ license, onClose }) {
  const [step, setStep] = useState(0);
  const [isTransferring, setIsTransferring] = useState(false);
  const [done, setDone] = useState(false);
  const { unassignLicense } = useAuth();

  useEffect(() => {
    if (step < terminalLines.length) {
      const timer = window.setTimeout(() => setStep((current) => current + 1), 700);
      return () => window.clearTimeout(timer);
    }

    return undefined;
  }, [step]);

  const handleUnassign = async () => {
    setIsTransferring(true);

    try {
      await unassignLicense(license.id);
      setDone(true);
    } finally {
      setIsTransferring(false);
    }
  };

  return (
    <motion.div
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      className="fixed inset-0 z-50 bg-obsidian/90 flex items-center justify-center p-4"
      onClick={onClose}
    >
      <motion.div
        initial={{ scale: 0.95, opacity: 0 }}
        animate={{ scale: 1, opacity: 1 }}
        exit={{ scale: 0.95, opacity: 0 }}
        onClick={(event) => event.stopPropagation()}
        className="w-full max-w-lg border border-signal/30 bg-obsidian"
      >
        <div className="flex items-center justify-between px-4 py-2 border-b border-carbon bg-carbon/50">
          <div className="flex items-center gap-2">
            <div className="w-2 h-2 rounded-full bg-signal" />
            <span className="text-[10px] text-muted-foreground tracking-wider">HWID UNASSIGN TERMINAL</span>
          </div>
          <button type="button" onClick={onClose} className="text-muted-foreground hover:text-signal">
            <X className="w-4 h-4" />
          </button>
        </div>

        <div className="p-6 font-mono text-xs space-y-2">
          {terminalLines.slice(0, step).map((line, index) => (
            <motion.div
              key={line}
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              transition={{ delay: index * 0.05 }}
              className="flex items-center gap-2"
            >
              <span className="text-signal">&gt;</span>
              <span className="text-muted-foreground">{line}</span>
              <span className="text-green-400">OK</span>
            </motion.div>
          ))}

          {step >= terminalLines.length && !done && (
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-4 space-y-4">
              <div>
                <p className="text-muted-foreground mb-1">
                  CURRENT NODE: <span className="text-ember">{license.hwid || 'UNASSIGNED'}</span>
                </p>
                <p className="text-muted-foreground mb-3">
                  LICENSE: <span className="text-foreground">{license.license_key}</span>
                </p>
              </div>
              <div className="border border-carbon/50 bg-carbon/20 px-4 py-3 text-muted-foreground text-[10px] leading-relaxed">
                This clears the local dashboard assignment. Production transfers should call an authenticated backend support endpoint.
              </div>
              <button
                type="button"
                onClick={handleUnassign}
                disabled={isTransferring}
                className="w-full bg-signal hover:bg-signal/90 text-xs tracking-[0.2em] text-white py-3 disabled:opacity-50"
              >
                {isTransferring ? 'UPDATING LICENSE DATA...' : 'EXECUTE UNASSIGN'}
              </button>
            </motion.div>
          )}

          {done && (
            <motion.div initial={{ opacity: 0 }} animate={{ opacity: 1 }} className="mt-4">
              <div className="space-y-1 text-green-400">
                <div className="flex items-center gap-2">
                  <span>&gt;</span>
                  <span>LICENSE {license.license_key} IS NOW UNASSIGNED</span>
                </div>
                <div className="flex items-center gap-2">
                  <span>&gt;</span>
                  <span>HWID will be rebound by a future local launch flow.</span>
                </div>
              </div>
              <button
                type="button"
                onClick={onClose}
                className="mt-4 w-full text-xs tracking-[0.2em] border border-carbon hover:border-ember py-3"
              >
                CLOSE TERMINAL
              </button>
            </motion.div>
          )}
        </div>
      </motion.div>
    </motion.div>
  );
}
