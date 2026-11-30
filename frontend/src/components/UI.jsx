import React, { useRef } from 'react';
import { AlertCircle, Download, Info, Loader2 } from 'lucide-react';
import { exportContainerChartPng } from '../api';

export function KpiCard({ title, value, subtitle, accent = 'teal', icon: Icon, badge }) {
  const accentMap = {
    teal: 'border-t-teal-500 text-teal-600 bg-teal-50',
    blue: 'border-t-blue-600 text-blue-600 bg-blue-50',
    emerald: 'border-t-emerald-500 text-emerald-600 bg-emerald-50',
    slate: 'border-t-slate-600 text-slate-600 bg-slate-100',
    amber: 'border-t-amber-500 text-amber-600 bg-amber-50',
  };
  const style = accentMap[accent] || accentMap.teal;
  const [borderCls, iconTextCls, iconBgCls] = style.split(' ');

  return (
    <div
      className={`bg-white rounded-xl border border-slate-200 border-t-4 ${borderCls} p-4 shadow-sm hover:shadow transition-shadow`}
    >
      <div className="flex items-start justify-between gap-2">
        <div>
          <p className="text-xs font-semibold uppercase tracking-wider text-slate-500">{title}</p>
          <p className="mt-1.5 text-2xl font-bold text-slate-900 tabular-nums">{value}</p>
        </div>
        {Icon && (
          <div className={`p-2 rounded-lg ${iconBgCls} ${iconTextCls}`}>
            <Icon className="w-5 h-5" />
          </div>
        )}
      </div>
      <div className="mt-2 flex items-center justify-between gap-2">
        {subtitle && <p className="text-xs text-slate-500">{subtitle}</p>}
        {badge && (
          <span className="inline-flex items-center px-2 py-0.5 rounded-full text-[11px] font-medium bg-slate-100 text-slate-700">
            {badge}
          </span>
        )}
      </div>
    </div>
  );
}

export function ChartCard({ title, subtitle, children, exportName, rightSlot, className = '' }) {
  const containerRef = useRef(null);

  return (
    <div className={`bg-white rounded-xl border border-slate-200 shadow-sm p-5 ${className}`}>
      <div className="flex flex-wrap items-start justify-between gap-3 mb-4">
        <div>
          <h3 className="text-sm font-semibold text-slate-900">{title}</h3>
          {subtitle && <p className="text-xs text-slate-500 mt-0.5">{subtitle}</p>}
        </div>
        <div className="flex items-center gap-2">
          {rightSlot}
          {exportName && (
            <button
              type="button"
              onClick={() => exportContainerChartPng(containerRef.current, exportName, title)}
              className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium text-slate-600 bg-slate-50 hover:bg-slate-100 border border-slate-200 transition-colors"
              title="Export chart as PNG"
            >
              <Download className="w-3.5 h-3.5" />
              PNG
            </button>
          )}
        </div>
      </div>
      <div ref={containerRef} className="w-full">
        {children}
      </div>
    </div>
  );
}

export function NoticeBanner({ title, children, tone = 'info' }) {
  const styles =
    tone === 'warning'
      ? 'bg-amber-50 border-amber-200 text-amber-900'
      : tone === 'teal'
      ? 'bg-teal-50 border-teal-200 text-teal-900'
      : 'bg-blue-50 border-blue-200 text-blue-900';

  return (
    <div className={`rounded-xl border px-4 py-3 flex items-start gap-3 ${styles}`}>
      <Info className="w-4 h-4 mt-0.5 shrink-0" />
      <div className="text-xs leading-relaxed">
        {title && <span className="font-semibold mr-1.5">{title}:</span>}
        <span>{children}</span>
      </div>
    </div>
  );
}

export function LoadingState({ label = 'Loading verified analytics...' }) {
  return (
    <div className="bg-white rounded-xl border border-slate-200 p-12 flex flex-col items-center justify-center text-slate-500">
      <Loader2 className="w-7 h-7 animate-spin text-teal-600 mb-3" />
      <p className="text-sm font-medium">{label}</p>
    </div>
  );
}

export function ErrorState({ message, onRetry }) {
  return (
    <div className="bg-red-50 rounded-xl border border-red-200 p-6 flex items-start gap-3 text-red-900">
      <AlertCircle className="w-5 h-5 text-red-600 shrink-0 mt-0.5" />
      <div className="flex-1">
        <h4 className="text-sm font-semibold">Unable to load data</h4>
        <p className="text-xs text-red-700 mt-1">{message}</p>
        {onRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="mt-3 px-3 py-1.5 rounded-lg bg-red-600 text-white text-xs font-medium hover:bg-red-700 transition-colors"
          >
            Retry
          </button>
        )}
      </div>
    </div>
  );
}
