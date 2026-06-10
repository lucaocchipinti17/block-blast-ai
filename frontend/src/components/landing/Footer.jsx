import React, { useEffect, useState } from 'react';

export default function Footer() {
  const [time, setTime] = useState(new Date());

  useEffect(() => {
    const interval = setInterval(() => setTime(new Date()), 1000);
    return () => clearInterval(interval);
  }, []);

  const formattedTime = time.toLocaleTimeString('en-US', {
    hour12: false,
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });

  return (
    <footer className="relative border-t border-carbon py-8">
      <div className="absolute bottom-0 left-1/2 -translate-x-1/2 w-[600px] h-[100px] bg-signal/5 rounded-full blur-[80px] animate-pulse-red" />

      <div className="relative max-w-7xl mx-auto px-6 flex flex-col md:flex-row items-center justify-between gap-4">
        <div className="flex items-center gap-6 text-[11px] text-muted-foreground tracking-wider">
          <span>&copy; {new Date().getFullYear()} BB//SOLVER</span>
          <span className="hidden md:inline">|</span>
          <span className="hidden md:inline">TERMS</span>
          <span className="hidden md:inline">|</span>
          <span className="hidden md:inline">PRIVACY</span>
        </div>

        <div className="flex items-center gap-3 text-[11px] tracking-wider">
          <span className="relative flex h-1.5 w-1.5">
            <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-green-500 opacity-75" />
            <span className="relative inline-flex rounded-full h-1.5 w-1.5 bg-green-500" />
          </span>
          <span className="text-green-400">SYSTEM STATUS: NOMINAL</span>
          <span className="text-muted-foreground font-mono">{formattedTime}</span>
        </div>
      </div>
    </footer>
  );
}
