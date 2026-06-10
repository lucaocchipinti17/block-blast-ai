import React, { useState } from 'react';
import { motion } from 'framer-motion';
import { Bitcoin, Check, Cpu, CreditCard, RefreshCw, Shield, Zap } from 'lucide-react';
import { useNavigate } from 'react-router-dom';
import { useAuth } from '@/lib/AuthContext';

const specs = [
  { icon: Cpu, label: 'CV ENGINE', value: 'v4.2.1 NEURAL' },
  { icon: Shield, label: 'DETECTION', value: 'ZERO FOOTPRINT' },
  { icon: RefreshCw, label: 'UPDATES', value: 'AUTOMATIC' },
  { icon: Zap, label: 'LATENCY', value: '<50ms' },
];

const paymentMethods = [
  { id: 'stripe', label: 'STRIPE', icon: CreditCard, sub: 'Cards, wallets, bank methods' },
  { id: 'paypal', label: 'PAYPAL', icon: null, sub: 'Instant payment' },
  { id: 'crypto', label: 'CRYPTO', icon: Bitcoin, sub: 'BTC, ETH, USDT' },
];

export default function DashboardPurchase() {
  const [paymentMethod, setPaymentMethod] = useState('stripe');
  const [isPurchasing, setIsPurchasing] = useState(false);
  const [purchased, setPurchased] = useState(false);
  const [purchaseKind, setPurchaseKind] = useState('paid');
  const [newKey, setNewKey] = useState('');
  const navigate = useNavigate();
  const { purchaseLicense, startTrialCheckout } = useAuth();

  const handlePurchase = async () => {
    setIsPurchasing(true);

    try {
      const createdLicense = await purchaseLicense(paymentMethod);
      setNewKey(createdLicense.license_key);
      setPurchaseKind('paid');
      setPurchased(true);
    } finally {
      setIsPurchasing(false);
    }
  };

  const handleTrial = async () => {
    setIsPurchasing(true);

    try {
      await startTrialCheckout();
      setNewKey('');
      setPurchaseKind('trial');
      setPurchased(true);
    } finally {
      setIsPurchasing(false);
    }
  };

  if (purchased) {
    return (
      <div className="max-w-lg mx-auto text-center py-20">
        <motion.div initial={{ scale: 0.8, opacity: 0 }} animate={{ scale: 1, opacity: 1 }}>
          <div className="w-16 h-16 mx-auto mb-6 border border-green-500/30 bg-green-500/10 flex items-center justify-center">
            <Check className="w-8 h-8 text-green-400" />
          </div>
          <p className="text-xs text-green-400 tracking-[0.3em] mb-2">
            {purchaseKind === 'trial' ? '// TRIAL READY' : '// DEPLOYMENT SUCCESSFUL'}
          </p>
          <h2 className="text-2xl font-extrabold tracking-tight mb-6">
            {purchaseKind === 'trial' ? 'FREE TRIAL ' : 'NODE '}
            <span className="text-green-400">{purchaseKind === 'trial' ? 'QUEUED' : 'ACTIVATED'}</span>
          </h2>
          <div className="border border-carbon bg-carbon/30 p-6 mb-6">
            <p className="text-[10px] text-muted-foreground tracking-wider mb-2">
              {purchaseKind === 'trial' ? 'NEXT STEP' : 'YOUR LICENSE KEY'}
            </p>
            {purchaseKind === 'trial' ? (
              <p className="text-sm text-ember font-bold tracking-[0.08em]">
                Open the macOS app and choose Start Trial.
              </p>
            ) : (
              <p className="text-lg text-ember font-bold tracking-[0.15em]">{newKey}</p>
            )}
            <p className="text-[10px] text-muted-foreground mt-3">
              {purchaseKind === 'trial'
                ? 'The 30-minute clock starts when the app binds this Mac.'
                : 'HWID will be auto-bound on first activation'}
            </p>
          </div>
          <div className="flex gap-3 justify-center">
            <button
              type="button"
              onClick={() => navigate('/dashboard/download')}
              className="bg-signal hover:bg-signal/90 text-white px-8 py-3 text-xs tracking-[0.2em] font-semibold transition-all"
            >
              GO TO DOWNLOAD
            </button>
            <button
              type="button"
              onClick={() => navigate('/dashboard/licenses')}
              className="border border-carbon hover:border-ember text-muted-foreground hover:text-ember px-8 py-3 text-xs tracking-[0.2em] transition-all"
            >
              VIEW LICENSES
            </button>
          </div>
        </motion.div>
      </div>
    );
  }

  return (
    <div className="max-w-2xl mx-auto">
      <div className="mb-10">
        <p className="text-xs text-ember tracking-[0.3em] mb-2">// ACQUIRE LICENSE</p>
        <h1 className="text-2xl md:text-3xl font-extrabold tracking-tight">
          DEPLOY NEW <span className="text-signal">NODE</span>
        </h1>
      </div>

      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3 mb-10">
        {specs.map((spec, index) => (
          <motion.div
            key={spec.label}
            initial={{ opacity: 0, y: 10 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: index * 0.1 }}
            className="border border-carbon bg-carbon/30 p-4 text-center"
          >
            <spec.icon className="w-4 h-4 text-signal mx-auto mb-2" />
            <p className="text-[9px] text-muted-foreground tracking-wider mb-1">{spec.label}</p>
            <p className="text-[11px] text-foreground font-bold">{spec.value}</p>
          </motion.div>
        ))}
      </div>

      <div className="mb-6">
        <p className="text-[11px] text-muted-foreground tracking-wider mb-3">SELECT PAYMENT METHOD</p>
        <div className="grid grid-cols-3 gap-3">
          {paymentMethods.map((method) => (
            <button
              key={method.id}
              type="button"
              onClick={() => setPaymentMethod(method.id)}
              className={`border p-4 text-left transition-all ${
                paymentMethod === method.id
                  ? 'border-signal bg-signal/10'
                  : 'border-carbon bg-carbon/30 hover:border-carbon/80'
              }`}
            >
              <div className="flex items-center gap-2 mb-1.5">
                {method.icon ? (
                  <method.icon className={`w-4 h-4 ${paymentMethod === method.id ? 'text-signal' : 'text-muted-foreground'}`} />
                ) : (
                  <span className={`text-sm font-bold ${paymentMethod === method.id ? 'text-signal' : 'text-muted-foreground'}`}>P</span>
                )}
                <span className={`text-[10px] font-bold tracking-wider ${paymentMethod === method.id ? 'text-signal' : 'text-foreground'}`}>
                  {method.label}
                </span>
              </div>
              <p className="text-[9px] text-muted-foreground">{method.sub}</p>
            </button>
          ))}
        </div>
      </div>

      <div className="border border-carbon/50 bg-carbon/10 px-4 py-3 mb-6 text-[10px] text-muted-foreground tracking-wide">
        {paymentMethod === 'stripe' && 'MVP Stripe checkout records an activation key for local launch testing.'}
        {paymentMethod === 'paypal' && 'MVP PayPal checkout records the selected provider and creates a paid activation key.'}
        {paymentMethod === 'crypto' && 'MVP crypto checkout records the selected provider and creates a paid activation key.'}
      </div>

      <div className="grid gap-3">
        <motion.button
          type="button"
          onClick={handlePurchase}
          disabled={isPurchasing}
          whileHover={{ scale: 1.01 }}
          whileTap={{ scale: 0.99 }}
          className="w-full relative overflow-hidden border-2 border-signal bg-signal/10 hover:bg-signal/20 py-7 transition-all group disabled:opacity-50"
        >
          <div className="absolute inset-0 bg-gradient-to-r from-signal/0 via-signal/5 to-signal/0 group-hover:via-signal/10 transition-all" />
          <div className="relative">
            <p className="text-3xl font-extrabold text-signal mb-1">$20</p>
            <p className="text-xs tracking-[0.3em] text-muted-foreground">
              {isPurchasing ? 'CREATING LICENSE...' : `PAY VIA ${paymentMethod.toUpperCase()} // CREATE LICENSE`}
            </p>
          </div>
        </motion.button>

        <button
          type="button"
          onClick={handleTrial}
          disabled={isPurchasing}
          className="w-full border border-ember/50 bg-ember/5 hover:bg-ember/10 py-4 text-xs tracking-[0.2em] text-ember transition-all disabled:opacity-50"
        >
          START FREE 30-MINUTE TRIAL
        </button>
      </div>
    </div>
  );
}
