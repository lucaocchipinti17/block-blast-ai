import React, { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { X } from 'lucide-react';

const galleryItems = [
  {
    type: 'image',
    src: 'https://media.base44.com/images/public/69c440322d4814f20ac5bfe2/85682a4d4_generated_c35fdbb4.png',
    alt: 'Computer vision overlay analyzing block puzzle game pieces with detection boundaries',
    label: 'CV OVERLAY // DETECTION',
  },
  {
    type: 'image',
    src: 'https://media.base44.com/images/public/69c440322d4814f20ac5bfe2/927ea39cd_generated_b34ca0d5.png',
    alt: 'MacBook displaying real-time game analysis dashboard with probability indicators',
    label: 'SYSTEM // DASHBOARD',
  },
  {
    type: 'image',
    src: 'https://media.base44.com/images/public/69c440322d4814f20ac5bfe2/b76181eba_generated_0b346a2d.png',
    alt: 'Neural network visualization showing data processing pipeline',
    label: 'NEURAL // ENGINE',
  },
  {
    type: 'image',
    src: 'https://media.base44.com/images/public/69c440322d4814f20ac5bfe2/c6f3aa522_generated_46d7fb68.png',
    alt: 'Top-down analysis of block puzzle board with heat map overlays',
    label: 'ANALYSIS // HEATMAP',
  },
  {
    type: 'image',
    src: 'https://media.base44.com/images/public/69c440322d4814f20ac5bfe2/d85e18ec6_generated_865722bf.png',
    alt: 'macOS application capturing and analyzing mobile game screen in real-time',
    label: 'CAPTURE // STREAM',
  },
];

export default function Gallery() {
  const [selected, setSelected] = useState(null);

  return (
    <section id="gallery" className="relative py-32 overflow-hidden">
      <div className="absolute inset-0 grid-bg opacity-20" />

      <div className="relative max-w-7xl mx-auto px-6">
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          viewport={{ once: true }}
          className="text-center mb-16"
        >
          <p className="text-xs tracking-[0.3em] text-ember mb-3">// VISUAL INTELLIGENCE</p>
          <h2 className="text-3xl md:text-4xl font-extrabold tracking-tight">
            SYSTEM <span className="text-signal">GALLERY</span>
          </h2>
        </motion.div>

        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {galleryItems.map((item, i) => (
            <motion.div
              key={i}
              initial={{ opacity: 0, y: 20 }}
              whileInView={{ opacity: 1, y: 0 }}
              viewport={{ once: true }}
              transition={{ delay: i * 0.1 }}
              className={`group relative cursor-pointer border border-carbon hover:border-signal/30 transition-all overflow-hidden ${
                i === 0 ? 'sm:col-span-2 lg:col-span-2 lg:row-span-2' : ''
              }`}
              onClick={() => setSelected(item)}
            >
              <div className="relative overflow-hidden">
                <img
                  src={item.src}
                  alt={item.alt}
                  className="w-full h-full object-cover transition-all duration-500 group-hover:grayscale"
                />
                <div className="absolute inset-0 bg-signal/10 opacity-0 group-hover:opacity-100 transition-opacity duration-300">
                  <div className="absolute inset-4 border border-signal/40 border-dashed" />
                  <div className="absolute top-4 left-4 w-3 h-3 border-t border-l border-signal" />
                  <div className="absolute top-4 right-4 w-3 h-3 border-t border-r border-signal" />
                  <div className="absolute bottom-4 left-4 w-3 h-3 border-b border-l border-signal" />
                  <div className="absolute bottom-4 right-4 w-3 h-3 border-b border-r border-signal" />
                </div>
              </div>
              <div className="absolute bottom-0 left-0 right-0 bg-gradient-to-t from-obsidian/90 to-transparent p-4">
                <p className="text-[10px] tracking-[0.2em] text-ember">{item.label}</p>
              </div>
            </motion.div>
          ))}
        </div>
      </div>

      <AnimatePresence>
        {selected && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 bg-obsidian/95 flex items-center justify-center p-6"
            onClick={() => setSelected(null)}
          >
            <button
              className="absolute top-6 right-6 text-muted-foreground hover:text-signal transition-colors focus:outline-2 focus:outline-ember"
              onClick={() => setSelected(null)}
            >
              <X className="w-6 h-6" />
            </button>
            <motion.img
              initial={{ scale: 0.9, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.9, opacity: 0 }}
              src={selected.src}
              alt={selected.alt}
              className="max-w-full max-h-[80vh] object-contain"
            />
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  );
}
