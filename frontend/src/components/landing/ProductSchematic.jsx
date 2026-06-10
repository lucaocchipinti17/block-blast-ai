import React from 'react';
import { motion } from 'framer-motion';
import { Monitor, Wifi, Cpu, Trophy } from 'lucide-react';

const steps = [
  {
    icon: Monitor,
    label: 'SOURCE',
    desc: 'macOS Application',
    detail: 'Runs natively on your Mac with zero footprint',
  },
  {
    icon: Wifi,
    label: 'INPUT',
    desc: 'Screen Capture',
    detail: 'Streams Triumph / gambling app screens in real-time',
  },
  {
    icon: Cpu,
    label: 'PROCESS',
    desc: 'C++ CV Engine',
    detail: 'Computer vision detects pieces & calculates optimal placement',
  },
  {
    icon: Trophy,
    label: 'OUTPUT',
    desc: 'Calculated Win',
    detail: 'Best possible piece arrangements delivered instantly to maximize profits',
  },
];

export default function ProductSchematic() {
  return (
    <section className="relative py-32 overflow-hidden">
      <div className="absolute inset-0 grid-bg opacity-20" />

      <div className="relative max-w-7xl mx-auto px-6">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="text-center mb-20"
        >
          <p className="text-xs tracking-[0.3em] text-ember mb-3">// SYSTEM ARCHITECTURE</p>
          <h2 className="text-3xl md:text-4xl font-extrabold tracking-tight">
            HOW IT <span className="text-signal">WORKS</span>
          </h2>
        </motion.div>

        <div className="grid md:grid-cols-4 gap-6 relative">
          <div className="hidden md:block absolute top-12 left-[12.5%] right-[12.5%] h-px">
            <div className="w-full h-full bg-gradient-to-r from-signal/50 via-ember/50 to-signal/50" />
            <motion.div
              className="absolute top-1/2 -translate-y-1/2 w-2 h-2 bg-signal rounded-full shadow-[0_0_10px_rgba(255,59,63,0.8)]"
              animate={{ left: ['0%', '100%'] }}
              transition={{ duration: 4, repeat: Infinity, ease: 'linear' }}
            />
          </div>

          {steps.map((step, i) => (
            <motion.div
              key={step.label}
              initial={{ opacity: 0, y: 30 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ delay: i * 0.15 }}
              className="relative text-center group"
            >
              <div className="w-24 h-24 mx-auto mb-6 border border-carbon bg-carbon/50 flex items-center justify-center relative group-hover:border-signal/50 transition-colors">
                <step.icon className="w-8 h-8 text-signal group-hover:text-ember transition-colors" />
                <div className="absolute -top-2 -right-2 bg-obsidian border border-carbon px-1.5 py-0.5 text-[10px] text-muted-foreground tracking-wider">
                  {String(i + 1).padStart(2, '0')}
                </div>
              </div>
              <p className="text-xs tracking-[0.2em] text-ember font-semibold mb-1">{step.label}</p>
              <p className="text-sm font-bold text-foreground mb-2">{step.desc}</p>
              <p className="text-xs text-muted-foreground leading-relaxed px-2">{step.detail}</p>
            </motion.div>
          ))}
        </div>
      </div>
    </section>
  );
}
