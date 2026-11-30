import React, { useState, useEffect } from 'react';
import {
  BarChart, Bar, XAxis, YAxis, CartesianGrid, Tooltip,
  ResponsiveContainer, Cell,
} from 'recharts';
import { apiGet } from '../api';
import { NoticeBanner, LoadingState, ErrorState } from '../components/UI';
import { CheckCircle2, AlertTriangle, XCircle, TrendingUp, Zap, Activity, Layers } from 'lucide-react';

const BADGE_MEASURED   = 'bg-teal-100 text-teal-800 border border-teal-200';
const BADGE_RECOMMEND  = 'bg-blue-100 text-blue-800 border border-blue-200';
const BADGE_BOUNDARY   = 'bg-amber-100 text-amber-800 border border-amber-200';

const CATEGORY_ICONS = {
  Workload:    <TrendingUp size={18} className="text-teal-500" />,
  Power:       <Zap        size={18} className="text-yellow-500" />,
  Forecasting: <Activity   size={18} className="text-blue-500" />,
  Telemetry:   <Layers     size={18} className="text-purple-500" />,
};

const AUDIT_ICON = {
  true:  <CheckCircle2  size={16} className="text-green-500" />,
  false: <XCircle       size={16} className="text-red-500"   />,
  amber: <AlertTriangle size={16} className="text-amber-500" />,
};

function AuditBadge({ value, label }) {
  const icon = value === true ? AUDIT_ICON.true : value === 'amber' ? AUDIT_ICON.amber : AUDIT_ICON.false;
  const cls  = value === true
    ? 'bg-green-50 border-green-200 text-green-700'
    : value === 'amber'
    ? 'bg-amber-50 border-amber-200 text-amber-700'
    : 'bg-red-50 border-red-200 text-red-700';
  return (
    <div className={`flex items-center gap-2 px-4 py-3 rounded-xl border ${cls}`}>
      {icon}
      <span className="text-xs font-semibold">{label}</span>
    </div>
  );
}

export default function InsightsPage() {
  const [data,    setData]    = useState(null);
  const [loading, setLoading] = useState(true);
  const [error,   setError]   = useState(null);

  const fetchData = async () => {
    setLoading(true);
    setError(null);
    try {
      const d = await apiGet('/api/insights');
      setData(d);
    } catch (e) {
      setError(e.message || 'Failed to load insights');
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => { fetchData(); }, []);

  const measured   = data?.measured_findings ?? data?.insights?.filter(i => i.type === 'measured') ?? [];
  const allOpps    = data?.planning_opportunities ?? [];
  const recommend  = allOpps.filter(i => i.badge !== 'Boundary & Audit Note');
  const boundaries = allOpps.filter(i => i.badge === 'Boundary & Audit Note');
  const audit      = data?.audit_flags ?? {};
  const topVMs     = data?.top_vms     ?? [];
  const corr       = data?.sensor_correlations ?? [];

  return (
    <div className="p-6 space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-800">Optimization Insights</h1>
        <p className="text-slate-500 mt-1 text-sm">
          Analytical findings derived from your verified dataset experiments.
          Claims are limited to what the data and models have directly demonstrated.
        </p>
      </div>

      <NoticeBanner type="warning">
        This dashboard does not claim measured cooling electricity savings or automated equipment control.
        All insights are analytical observations derived from offline dataset experiments.
      </NoticeBanner>

      {loading && <LoadingState message="Loading insights…" />}
      {error   && !loading && <ErrorState message={error} onRetry={fetchData} />}

      {!loading && !error && data && (
        <>
          {/* ---- Audit flags ---- */}
          <section>
            <h2 className="text-sm font-semibold text-slate-600 uppercase tracking-wider mb-3">Scientific Boundary Flags</h2>
            <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-3">
              <AuditBadge value={audit.measured_energy_savings_available     ?? false} label="Measured energy savings available" />
              <AuditBadge value={audit.measured_cooling_savings_available    ?? false} label="Measured cooling savings available" />
              <AuditBadge value={audit.automated_cooling_control_enabled     ?? false} label="Automated cooling control enabled" />
              <AuditBadge value={audit.actual_counterfactual_power_available ?? false} label="Counterfactual power data available" />
              <AuditBadge value={audit.predictions_served_live               ?? false} label="Live predictions served" />
              <AuditBadge value={audit.m100_power_units_calibrated           ? true : 'amber'} label="M100 power units independently calibrated" />
            </div>
          </section>

          {/* ---- Measured results ---- */}
          {measured.length > 0 && (
            <section>
              <h2 className="text-sm font-semibold text-slate-600 uppercase tracking-wider mb-3">Measured Findings</h2>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {measured.map((ins, i) => (
                  <InsightCard key={i} insight={ins} badge={BADGE_MEASURED} badgeLabel="Measured Result" />
                ))}
              </div>
            </section>
          )}

          {/* ---- Planning opportunities ---- */}
          {recommend.length > 0 && (
            <section>
              <h2 className="text-sm font-semibold text-slate-600 uppercase tracking-wider mb-3">Planning Opportunities</h2>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {recommend.map((ins, i) => (
                  <InsightCard key={i} insight={ins} badge={BADGE_RECOMMEND} badgeLabel="Planning Opportunity" />
                ))}
              </div>
            </section>
          )}

          {/* ---- Boundaries ---- */}
          {boundaries.length > 0 && (
            <section>
              <h2 className="text-sm font-semibold text-slate-600 uppercase tracking-wider mb-3">Boundaries &amp; Audit Notes</h2>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
                {boundaries.map((ins, i) => (
                  <InsightCard key={i} insight={ins} badge={BADGE_BOUNDARY} badgeLabel="Boundary / Audit Note" />
                ))}
              </div>
            </section>
          )}

          {/* ---- Top VMs ---- */}
          {topVMs.length > 0 && (
            <section>
              <h2 className="text-sm font-semibold text-slate-600 uppercase tracking-wider mb-3">Top 5 VMs by Mean CPU Utilisation</h2>
              <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5">
                <ResponsiveContainer width="100%" height={220}>
                  <BarChart data={topVMs} margin={{ top: 5, right: 20, left: 0, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                    <XAxis dataKey="node_id" tick={{ fontSize: 11 }} />
                    <YAxis tick={{ fontSize: 11 }} unit="%" />
                    <Tooltip formatter={v => [`${Number(v).toFixed(2)}%`, 'Mean CPU']} />
                    <Bar dataKey="cpu_mean" radius={[6, 6, 0, 0]} name="Mean CPU %">
                      {topVMs.map((_, idx) => (
                        <Cell key={idx} fill={['#14b8a6','#3b82f6','#8b5cf6','#f59e0b','#10b981'][idx % 5]} />
                      ))}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </section>
          )}

          {/* ---- Sensor correlations ---- */}
          {corr.length > 0 && (
            <section>
              <h2 className="text-sm font-semibold text-slate-600 uppercase tracking-wider mb-3">M100 Sensor Correlations (top 8)</h2>
              <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
                <table className="w-full text-sm">
                  <thead className="bg-slate-50">
                    <tr>
                      <th className="px-5 py-3 text-left text-xs font-semibold text-slate-500 uppercase">Sensor</th>
                      <th className="px-5 py-3 text-left text-xs font-semibold text-slate-500 uppercase">Nodes</th>
                      <th className="px-5 py-3 text-left text-xs font-semibold text-slate-500 uppercase">Mean Pearson r</th>
                      <th className="px-5 py-3 text-left text-xs font-semibold text-slate-500 uppercase">Mean Spearman ρ</th>
                      <th className="px-5 py-3 text-left text-xs font-semibold text-slate-500 uppercase">Strength</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-slate-100">
                    {corr.slice(0, 8).map((r, i) => {
                      const val = r.mean_pearson ?? r.correlation ?? 0;
                      const absR = Math.abs(Number(val));
                      const strength = absR > 0.7 ? 'Strong' : absR > 0.4 ? 'Moderate' : 'Weak';
                      const cls = absR > 0.7 ? 'text-teal-600' : absR > 0.4 ? 'text-blue-500' : 'text-slate-400';
                      return (
                        <tr key={i} className="hover:bg-slate-50 transition">
                          <td className="px-5 py-3 font-mono text-xs text-slate-700">{r.sensor ?? r.var_a}</td>
                          <td className="px-5 py-3 text-slate-600">{r.nodes ?? '—'}</td>
                          <td className="px-5 py-3 text-slate-700">{Number(val).toFixed(4)}</td>
                          <td className="px-5 py-3 text-slate-700">{r.mean_spearman != null ? Number(r.mean_spearman).toFixed(4) : '—'}</td>
                          <td className={`px-5 py-3 font-semibold text-sm ${cls}`}>{strength}</td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
            </section>
          )}
        </>
      )}
    </div>
  );
}

function InsightCard({ insight, badge, badgeLabel }) {
  const icon = CATEGORY_ICONS[insight.category] ?? <Activity size={18} className="text-slate-400" />;
  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 flex flex-col gap-3">
      <div className="flex items-start justify-between gap-2">
        <div className="flex items-center gap-2">
          {icon}
          <span className="text-xs font-semibold text-slate-500 uppercase tracking-wide">{insight.category}</span>
        </div>
        <span className={`text-xs font-semibold px-2 py-0.5 rounded-full ${badge}`}>{badgeLabel}</span>
      </div>
      <div>
        <h3 className="font-semibold text-slate-800 text-sm mb-1">{insight.title}</h3>
        <p className="text-slate-500 text-xs leading-relaxed">{insight.detail}</p>
      </div>
      {insight.metric && (
        <div className="mt-auto">
          <span className="inline-block bg-slate-100 text-slate-700 text-xs font-mono px-3 py-1 rounded-full">
            {insight.metric}
          </span>
        </div>
      )}
    </div>
  );
}
