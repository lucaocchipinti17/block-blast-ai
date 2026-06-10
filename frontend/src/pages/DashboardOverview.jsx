import React from 'react';
import { Link } from 'react-router-dom';
import { motion } from 'framer-motion';
import { Activity, Key, Shield, ShoppingCart } from 'lucide-react';
import { useAuth } from '@/lib/AuthContext';

export default function DashboardOverview() {
  const { user, licenses } = useAuth();
  const activeLicenses = licenses.filter((license) => license.status === 'active');

  return (
    <div>
      <div className="mb-10">
        <p className="text-xs text-ember tracking-[0.3em] mb-2">// SYSTEM OVERVIEW</p>
        <h1 className="text-2xl md:text-3xl font-extrabold tracking-tight">
          COMMAND <span className="text-signal">CENTER</span>
        </h1>
        {user && (
          <p className="text-xs text-muted-foreground mt-2 tracking-wider">
            OPERATOR: {user.email}
          </p>
        )}
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 mb-10">
        {[
          { label: 'ACTIVE NODES', value: activeLicenses.length, icon: Activity, color: 'text-green-400' },
          { label: 'TOTAL LICENSES', value: licenses.length, icon: Key, color: 'text-ember' },
          { label: 'SYSTEM STATUS', value: 'NOMINAL', icon: Shield, color: 'text-signal' },
        ].map((stat, index) => (
          <motion.div
            key={stat.label}
            initial={{ opacity: 0, y: 20 }}
            animate={{ opacity: 1, y: 0 }}
            transition={{ delay: index * 0.1 }}
            className="border border-carbon bg-carbon/30 p-6"
          >
            <div className="flex items-center justify-between mb-4">
              <stat.icon className={`w-5 h-5 ${stat.color}`} />
              <span className="text-[10px] text-muted-foreground tracking-wider">{stat.label}</span>
            </div>
            <p className={`text-2xl font-bold ${stat.color}`}>{stat.value}</p>
          </motion.div>
        ))}
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
        <Link
          to="/dashboard/purchase"
          className="border border-carbon bg-carbon/30 p-8 hover:border-ember/50 transition-all group"
        >
          <ShoppingCart className="w-8 h-8 text-ember mb-4 group-hover:scale-110 transition-transform" />
          <p className="text-sm font-bold tracking-wider mb-1">ACQUIRE LICENSE</p>
          <p className="text-xs text-muted-foreground">Create a paid license or start a one-time Mac trial. $20</p>
        </Link>

        <Link
          to="/dashboard/licenses"
          className="border border-carbon bg-carbon/30 p-8 hover:border-signal/50 transition-all group"
        >
          <Key className="w-8 h-8 text-signal mb-4 group-hover:scale-110 transition-transform" />
          <p className="text-sm font-bold tracking-wider mb-1">MANAGE LICENSES</p>
          <p className="text-xs text-muted-foreground">View and transfer active nodes</p>
        </Link>
      </div>
    </div>
  );
}
