import React from 'react';
import HudHeader from '../components/landing/HudHeader';
import HeroSection from '../components/landing/HeroSection';
import ProductSchematic from '../components/landing/ProductSchematic';
import Gallery from '../components/landing/Gallery';
import FAQ from '../components/landing/FAQ';
import Footer from '../components/landing/Footer';

export default function Landing() {
  return (
    <div className="min-h-screen bg-obsidian font-mono">
      <HudHeader />
      <HeroSection />
      <ProductSchematic />
      <Gallery />
      <FAQ />
      <Footer />
    </div>
  );
}
