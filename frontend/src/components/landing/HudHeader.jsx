import React, { useState } from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';

const navItems = [
  { label: '01 // SYSTEM', href: '#hero' },
  { label: '02 // GALLERY', href: '#gallery' },
  { label: '03 // INTEL', href: '#faq' },
];

export default function HudHeader() {
  const [hoveredLogin, setHoveredLogin] = useState(false);

  const scrollTo = (id) => {
    const el = document.querySelector(id);
    if (el) el.scrollIntoView({ behavior: 'smooth' });
  };

  return (
    <header className="fixed top-0 left-0 right-0 z-50 border-b border-carbon bg-obsidian/80 backdrop-blur-md">
      <div className="max-w-7xl mx-auto px-6 h-14 flex items-center justify-between">
        <nav className="flex items-center gap-8">
          <span className="text-signal font-bold text-sm tracking-widest">BB//SOLVER</span>
          {navItems.map((item) => (
            <button
              key={item.href}
              onClick={() => scrollTo(item.href)}
              className="text-xs text-muted-foreground hover:text-ember transition-colors tracking-wider hidden md:block focus:outline-2 focus:outline-ember"
            >
              {item.label}
            </button>
          ))}
        </nav>

        <Link
          to="/dashboard"
          onMouseEnter={() => setHoveredLogin(true)}
          onMouseLeave={() => setHoveredLogin(false)}
          className="relative overflow-hidden border border-ember text-ember px-5 py-1.5 text-xs tracking-widest hover:bg-ember hover:text-obsidian transition-all duration-300 focus:outline-2 focus:outline-ember"
        >
          <motion.span
            animate={{ y: hoveredLogin ? -20 : 0, opacity: hoveredLogin ? 0 : 1 }}
            transition={{ duration: 0.2 }}
            className="block"
          >
            RE-ROUTE
          </motion.span>
          <motion.span
            animate={{ y: hoveredLogin ? 0 : 20, opacity: hoveredLogin ? 1 : 0 }}
            transition={{ duration: 0.2 }}
            className="absolute inset-0 flex items-center justify-center text-xs tracking-widest"
          >
            ACCESS GRANTED
          </motion.span>
        </Link>
      </div>
    </header>
  );
}
