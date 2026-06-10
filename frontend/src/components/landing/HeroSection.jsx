import React from 'react';
import { motion } from 'framer-motion';
import { Link } from 'react-router-dom';

const HERO_PHONE_IMG = "https://media.base44.com/images/public/69c440322d4814f20ac5bfe2/a87049d21_generated_71615c25.png";

export default function HeroSection() {
  return (
    <section id="hero" className="relative min-h-screen flex items-center overflow-hidden pt-14">
      <div className="absolute inset-0 pointer-events-none overflow-hidden">
        <div className="w-full h-px bg-signal/20 animate-scanline" />
      </div>

      <div className="absolute inset-0 grid-bg opacity-30" />
      <div className="absolute bottom-0 left-1/2 -translate-x-1/2 w-[800px] h-[400px] bg-signal/5 rounded-full blur-[120px]" />

      <div className="relative max-w-7xl mx-auto px-6 w-full grid lg:grid-cols-2 gap-12 items-center py-20">
        <motion.div
          initial={{ opacity: 0, x: -40 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.8, ease: 'easeOut' }}
        >
          <h1 className="text-4xl md:text-5xl lg:text-6xl font-extrabold leading-[1.1] tracking-tight">
            <span className="text-foreground">THE </span>
            <span className="bg-gradient-to-r from-signal to-ember bg-clip-text text-transparent">
              FASTEST BLOCK BLAST SOLVER
            </span>
            <span className="text-foreground">IN THE WORLD, DESIGNED SPECIFICALLY FOR TRIUMPH</span>
          </h1>

          <div className="mt-8 inline-flex items-center gap-3 border border-carbon bg-carbon/50 px-4 py-2.5">
            <span className="relative flex h-2 w-2">
              <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-green-500 opacity-75" />
              <span className="relative inline-flex rounded-full h-2 w-2 bg-green-500" />
            </span>
            <span className="text-xs tracking-[0.2em] text-green-400 font-medium">
              SYSTEM: ACTIVE
            </span>
            <span className="text-muted-foreground text-xs">—</span>
            <span className="text-xs tracking-[0.15em] text-muted-foreground">
              COMPLETELY UNDETECTABLE ON TRIUMPH
            </span>
          </div>

          <p className="mt-6 text-sm text-muted-foreground leading-relaxed max-w-md">
            99% Accurate computer vision engine with zero detection from Triumph.
            A professional level C++ engine to search all board arrangements and return the optimal solution.
            Win every game with calculated precision and accuracy.
          </p>

          <div className="mt-8 flex gap-4">
            <Link
              to="/dashboard"
              className="bg-signal hover:bg-signal/90 text-white px-8 py-3 text-xs tracking-[0.2em] font-semibold transition-all hover:shadow-[0_0_30px_rgba(255,59,63,0.3)] focus:outline-2 focus:outline-ember"
            >
              PURCHASE NOW - $20
            </Link>
            <button
              onClick={() => document.querySelector('#gallery')?.scrollIntoView({ behavior: 'smooth' })}
              className="border border-carbon hover:border-ember text-muted-foreground hover:text-ember px-8 py-3 text-xs tracking-[0.2em] transition-all focus:outline-2 focus:outline-ember"
            >
              VIEW PROOF OF PRODUCT
            </button>
          </div>
        </motion.div>

        <motion.div
          initial={{ opacity: 0, x: 40 }}
          animate={{ opacity: 1, x: 0 }}
          transition={{ duration: 0.8, delay: 0.2, ease: 'easeOut' }}
          className="relative flex justify-center"
        >
          <div className="relative">
            <div className="absolute inset-0 bg-signal/10 blur-[80px] rounded-full scale-75" />
            <img
              src={HERO_PHONE_IMG}
              alt="3D visualization of solver software processing game data on a mobile device"
              className="relative w-full max-w-md drop-shadow-[0_0_40px_rgba(255,59,63,0.2)]"
            />
          </div>
        </motion.div>
      </div>
    </section>
  );
}
