import React, { useState } from 'react';
import {
  Activity,
  BarChart3,
  Cpu,
  Database,
  FileSpreadsheet,
  LayoutDashboard,
  Lightbulb,
  Menu,
  ShieldCheck,
  Thermometer,
  X,
  Zap,
} from 'lucide-react';

export const NAV_ITEMS = [
  { id: 'overview', label: 'Overview Dashboard', icon: LayoutDashboard, tag: 'Summary' },
  { id: 'workload', label: 'Workload Analytics', icon: Cpu, tag: 'Bitbrains' },
  { id: 'power', label: 'Power Prediction', icon: Zap, tag: 'PM100' },
  { id: 'telemetry', label: 'Cooling & Telemetry', icon: Thermometer, tag: 'M100' },
  { id: 'forecasting', label: 'Forecasting & Models', icon: BarChart3, tag: 'ML Eval' },
  { id: 'explorer', label: 'Dataset Explorer', icon: Database, tag: '3 Datasets' },
  { id: 'insights', label: 'Optimization Insights', icon: Lightbulb, tag: 'Analysis' },
  { id: 'reports', label: 'Reports', icon: FileSpreadsheet, tag: 'CSV / PDF' },
];

export default function Layout({ activePage, onNavigate, cacheTimestamp, children }) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const currentNav = NAV_ITEMS.find((n) => n.id === activePage) || NAV_ITEMS[0];

  const SidebarBody = () => (
    <div className="flex flex-col h-full bg-navy-900 text-slate-200 select-none">
      {/* Brand */}
      <div className="px-5 py-5 border-b border-navy-800 flex items-center justify-between">
        <div className="flex items-center gap-3">
          <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-teal-400 to-emerald-500 flex items-center justify-center shadow-md shadow-teal-950/50">
            <Activity className="w-5 h-5 text-navy-950 stroke-[2.5]" />
          </div>
          <div>
            <div className="text-sm font-bold tracking-wider text-white">GREENPULSE</div>
            <div className="text-[11px] text-teal-300/90 font-medium">
              Data Center Intelligence
            </div>
          </div>
        </div>
        <button
          type="button"
          className="lg:hidden text-slate-400 hover:text-white"
          onClick={() => setMobileOpen(false)}
        >
          <X className="w-5 h-5" />
        </button>
      </div>

      {/* Mode Badge */}
      <div className="px-4 pt-4 pb-2">
        <div className="rounded-lg bg-navy-800/80 border border-navy-700 px-3 py-2">
          <div className="flex items-center justify-between">
            <span className="text-[10px] uppercase tracking-wider font-semibold text-teal-300">
              Analytics Preview
            </span>
            <span className="px-1.5 py-0.5 rounded bg-slate-700 text-[10px] font-medium text-slate-200">
              Offline Eval
            </span>
          </div>
          <p className="text-[11px] text-slate-400 mt-1 leading-snug">
            Live equipment telemetry is not connected. Metrics reflect verified datasets.
          </p>
        </div>
      </div>

      {/* Navigation */}
      <nav className="flex-1 px-3 py-3 space-y-1 overflow-y-auto">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const isActive = activePage === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => {
                onNavigate(item.id);
                setMobileOpen(false);
              }}
              className={`w-full flex items-center justify-between px-3 py-2.5 rounded-lg text-left text-[13px] font-medium transition-all ${
                isActive
                  ? 'bg-teal-500/15 text-teal-300 border border-teal-500/30 shadow-sm'
                  : 'text-slate-300 hover:bg-navy-800 hover:text-white border border-transparent'
              }`}
            >
              <span className="flex items-center gap-2.5 min-w-0">
                <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-teal-400' : 'text-slate-400'}`} />
                <span className="truncate">{item.label}</span>
              </span>
              <span
                className={`text-[10px] px-1.5 py-0.5 rounded font-medium shrink-0 ${
                  isActive ? 'bg-teal-500/20 text-teal-200' : 'bg-navy-800 text-slate-400'
                }`}
              >
                {item.tag}
              </span>
            </button>
          );
        })}
      </nav>

      {/* Footer Boundary */}
      <div className="p-4 border-t border-navy-800 text-[11px] text-slate-400 space-y-1">
        <div className="flex items-center gap-1.5 text-emerald-400 font-medium">
          <ShieldCheck className="w-3.5 h-3.5" />
          <span>Predictive Monitoring Only</span>
        </div>
        <p className="leading-snug text-slate-400">
          Predictive Cooling & Resource Optimization Capstone
        </p>
      </div>
    </div>
  );

  return (
    <div className="min-h-screen flex bg-slate-50">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:block w-68 shrink-0 fixed inset-y-0 left-0 z-30 w-[268px]">
        <SidebarBody />
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/60 backdrop-blur-xs"
            onClick={() => setMobileOpen(false)}
          />
          <div className="relative w-72 max-w-full z-10">
            <SidebarBody />
          </div>
        </div>
      )}

      {/* Main Content */}
      <div className="flex-1 lg:pl-[268px] flex flex-col min-w-0">
        <header className="sticky top-0 z-20 bg-white/95 backdrop-blur border-b border-slate-200 px-4 sm:px-6 py-3 flex flex-wrap items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="lg:hidden p-2 rounded-lg border border-slate-200 text-slate-600 hover:bg-slate-100"
              aria-label="Open navigation"
            >
              <Menu className="w-4 h-4" />
            </button>
            <div>
              <h1 className="text-base sm:text-lg font-bold text-slate-900 leading-tight">
                {currentNav.label}
              </h1>
              <p className="text-xs text-slate-500">
                Predictive Cooling & Resource Optimization for Green Data Centers
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2.5 flex-wrap">
            <span className="inline-flex items-center gap-1.5 px-2.5 py-1 rounded-full text-xs font-medium bg-slate-100 text-slate-700 border border-slate-200">
              <span className="w-2 h-2 rounded-full bg-amber-500" />
              Offline Dataset Mode (Not Live)
            </span>
            {cacheTimestamp && (
              <span className="hidden sm:inline-flex items-center px-2.5 py-1 rounded-full text-xs font-mono text-slate-500 bg-slate-50 border border-slate-200">
                Indexed {cacheTimestamp.slice(0, 10)}
              </span>
            )}
          </div>
        </header>

        <main className="flex-1 p-4 sm:p-6 max-w-[1440px] w-full mx-auto space-y-6">
          {children}
        </main>
      </div>
    </div>
  );
}
