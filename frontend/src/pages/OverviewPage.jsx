import React, { useEffect, useState } from 'react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Activity, Clock, Cpu, Database, HardDrive, Server, ShieldAlert, Zap } from 'lucide-react';
import { apiGet } from '../api';
import { ChartCard, ErrorState, KpiCard, LoadingState, NoticeBanner } from '../components/UI';

const COLORS = ['#0d9488', '#2563eb', '#10b981'];

export default function OverviewPage({ onNavigate }) {
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');
  const [selectedDataset, setSelectedDataset] = useState('bitbrains');

  const load = () => {
    setLoading(true);
    setError('');
    apiGet('/api/overview')
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(load, []);

  if (loading) return <LoadingState label="Loading GREENPULSE overview..." />;
  if (error) return <ErrorState message={error} onRetry={load} />;

  const { overview, datasets, bitbrains_trend, bitbrains_models, pm100_models, m100_trend, m100_rolling } = data;
  const kpis = overview.kpis;
  const activeDs = datasets[selectedDataset] || datasets.bitbrains;

  const modelOverviewBars = [
    ...bitbrains_models.map((m) => ({
      name: `BB: ${m.Model}`,
      R2: Number(m.R2.toFixed(4)),
    })),
    ...pm100_models.map((m) => ({
      name: `PM: ${m.Model.replace(' configuration baseline', '').replace(' XGBoost', ' XGB')}`,
      R2: Number(m.R2.toFixed(4)),
    })),
  ];

  return (
    <div className="space-y-6">
      <NoticeBanner title="Analytics Preview (Not Live)" tone="warning">
        Live data-center instrumentation is not connected in this preview. All metrics, forecasts, and telemetry
        trends below are computed from the verified Bitbrains, PM100, and M100 ExaData research datasets.
      </NoticeBanner>

      {/* Primary KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
        <KpiCard
          title="Total VMs"
          value={kpis.total_vms.toLocaleString()}
          subtitle="Bitbrains cluster"
          accent="teal"
          icon={Server}
        />
        <KpiCard
          title="Bitbrains Records"
          value={kpis.bitbrains_records.toLocaleString()}
          subtitle={`XGBoost R² ${kpis.bitbrains_xgb_r2}`}
          accent="blue"
          icon={Cpu}
        />
        <KpiCard
          title="PM100 Jobs"
          value={kpis.pm100_jobs.toLocaleString()}
          subtitle={`Alloc-XGB R² ${kpis.pm100_xgb_r2}`}
          accent="emerald"
          icon={Zap}
        />
        <KpiCard
          title="M100 Rack Nodes"
          value={kpis.m100_rack_nodes}
          subtitle="15-min rack_0 telemetry"
          accent="slate"
          icon={HardDrive}
        />
        <KpiCard
          title="Forecast Horizons"
          value={kpis.forecast_horizons}
          subtitle="Multi-horizon power eval"
          accent="teal"
          icon={Clock}
        />
      </div>

      {/* Charts Row 1 */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title="Workload Utilization Trend (Bitbrains)"
          subtitle="Mean CPU & Memory utilization (%) across 100 VMs over time"
          exportName="overview-workload-trend.png"
          rightSlot={
            <button
              type="button"
              onClick={() => onNavigate('workload')}
              className="text-xs font-medium text-teal-700 hover:text-teal-900"
            >
              Details →
            </button>
          }
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={bitbrains_trend}>
                <defs>
                  <linearGradient id="ovCpu" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#0d9488" stopOpacity={0.28} />
                    <stop offset="95%" stopColor="#0d9488" stopOpacity={0} />
                  </linearGradient>
                  <linearGradient id="ovMem" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#2563eb" stopOpacity={0.2} />
                    <stop offset="95%" stopColor="#2563eb" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="timestamp"
                  tickFormatter={(v) => String(v).slice(5, 10)}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  minTickGap={24}
                />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} unit="%" />
                <Tooltip
                  contentStyle={{ fontSize: 12, borderRadius: 8 }}
                  labelFormatter={(v) => `Timestamp: ${v}`}
                />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Area
                  type="monotone"
                  dataKey="cpu_mean"
                  name="Mean CPU (%)"
                  stroke="#0d9488"
                  fill="url(#ovCpu)"
                  strokeWidth={2}
                />
                <Area
                  type="monotone"
                  dataKey="mem_mean"
                  name="Mean Memory (%)"
                  stroke="#2563eb"
                  fill="url(#ovMem)"
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard
          title="Power Prediction Performance (PM100 V3)"
          subtitle="MAE & RMSE (W) on 26,331 chronological test jobs (target: node_power_mean)"
          exportName="overview-power-performance.png"
          rightSlot={
            <button
              type="button"
              onClick={() => onNavigate('power')}
              className="text-xs font-medium text-teal-700 hover:text-teal-900"
            >
              Details →
            </button>
          }
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={pm100_models} layout="vertical" margin={{ left: 20 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis type="number" tick={{ fontSize: 11, fill: '#64748b' }} unit=" W" />
                <YAxis
                  type="category"
                  dataKey="Model"
                  width={150}
                  tick={{ fontSize: 11, fill: '#334155' }}
                />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="MAE_W" name="MAE (W)" fill="#0d9488" radius={[0, 4, 4, 0]} />
                <Bar dataKey="RMSE_W" name="RMSE (W)" fill="#2563eb" radius={[0, 4, 4, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>

      {/* Charts Row 2 */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
        <ChartCard
          title="Model Performance Comparison (R²)"
          subtitle="Verified R² across Bitbrains & PM100 experiments"
          exportName="overview-model-r2.png"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={modelOverviewBars}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="name"
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  interval={0}
                  angle={-22}
                  textAnchor="end"
                  height={62}
                />
                <YAxis domain={[0.8, 1]} tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Bar dataKey="R2" name="R² Score" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard
          title="Temperature & Fan Telemetry Trend (M100)"
          subtitle="16-node daily mean GPU core temp (°C) & fan speed (RPM)"
          exportName="overview-m100-telemetry.png"
          rightSlot={
            <button
              type="button"
              onClick={() => onNavigate('telemetry')}
              className="text-xs font-medium text-teal-700 hover:text-teal-900"
            >
              Details →
            </button>
          }
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={m100_trend}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="day"
                  tickFormatter={(v) => String(v).slice(2, 7)}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  minTickGap={24}
                />
                <YAxis yAxisId="temp" tick={{ fontSize: 11, fill: '#64748b' }} unit="°C" />
                <YAxis
                  yAxisId="fan"
                  orientation="right"
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  unit=" RPM"
                />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line
                  yAxisId="temp"
                  type="monotone"
                  dataKey="gpu_temp_avg"
                  name="GPU Temp (°C)"
                  stroke="#ef4444"
                  dot={false}
                  strokeWidth={2}
                />
                <Line
                  yAxisId="temp"
                  type="monotone"
                  dataKey="ambient_avg"
                  name="Ambient (°C)"
                  stroke="#0d9488"
                  dot={false}
                  strokeWidth={1.8}
                />
                <Line
                  yAxisId="fan"
                  type="monotone"
                  dataKey="fan_rpm_avg"
                  name="Fan (RPM)"
                  stroke="#2563eb"
                  dot={false}
                  strokeWidth={1.5}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard
          title="Dataset Distribution"
          subtitle="Total telemetry & job records indexed per source"
          exportName="overview-dataset-distribution.png"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={overview.dataset_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="dataset"
                  tickFormatter={(v) => v.split(' ')[0]}
                  tick={{ fontSize: 11, fill: '#334155' }}
                />
                <YAxis
                  tickFormatter={(v) => (v >= 1000000 ? `${(v / 1e6).toFixed(1)}M` : `${Math.round(v / 1000)}k`)}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                />
                <Tooltip
                  formatter={(v) => [Number(v).toLocaleString(), 'Records']}
                  contentStyle={{ fontSize: 12, borderRadius: 8 }}
                />
                <Bar dataKey="records" name="Records" radius={[6, 6, 0, 0]}>
                  {overview.dataset_distribution.map((_, idx) => (
                    <Cell key={idx} fill={COLORS[idx % COLORS.length]} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>

      {/* Additional Metadata & Dataset Health Panel */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5">
        <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-100 pb-4 mb-4">
          <div className="flex items-center gap-2.5">
            <Database className="w-5 h-5 text-teal-600" />
            <div>
              <h3 className="text-sm font-semibold text-slate-900">
                Dataset Provenance, Evaluation Status & Data Quality Warnings
              </h3>
              <p className="text-xs text-slate-500">
                Inspect source files, import timestamps, and quality caveats per dataset
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            <label htmlFor="overview-ds-select" className="text-xs font-medium text-slate-600">
              Selected Dataset:
            </label>
            <select
              id="overview-ds-select"
              value={selectedDataset}
              onChange={(e) => setSelectedDataset(e.target.value)}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800 focus:outline-none focus:ring-2 focus:ring-teal-500"
            >
              <option value="bitbrains">Bitbrains (100 VMs)</option>
              <option value="pm100">PM100 (HPC Jobs)</option>
              <option value="m100">M100 ExaData (16 Rack Nodes)</option>
            </select>
          </div>
        </div>

        <div className="grid grid-cols-1 md:grid-cols-4 gap-4 mb-4">
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-3">
            <div className="text-[11px] font-semibold uppercase text-slate-500">Selected Dataset</div>
            <div className="text-sm font-bold text-slate-900 mt-1">{activeDs.name}</div>
            <div className="text-xs text-slate-500 font-mono mt-0.5 truncate">{activeDs.source_file}</div>
          </div>
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-3">
            <div className="text-[11px] font-semibold uppercase text-slate-500">Last Data Import / Modified</div>
            <div className="text-sm font-bold text-slate-900 mt-1 font-mono">
              {activeDs.last_modified.slice(0, 19).replace('T', ' ')} UTC
            </div>
            <div className="text-xs text-slate-500 mt-0.5">{activeDs.rows.toLocaleString()} total records</div>
          </div>
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-3">
            <div className="text-[11px] font-semibold uppercase text-slate-500">Model Evaluation Status</div>
            <div className="text-sm font-bold text-emerald-700 mt-1 flex items-center gap-1.5">
              <Activity className="w-4 h-4" />
              Verified Offline Artifacts
            </div>
            <div className="text-xs text-slate-500 mt-0.5">{overview.model_evaluation_status}</div>
          </div>
          <div className="rounded-lg bg-slate-50 border border-slate-200 p-3">
            <div className="text-[11px] font-semibold uppercase text-slate-500">M100 Forecast Snapshots</div>
            <div className="text-xs text-slate-700 mt-1 space-y-0.5 font-mono">
              {m100_rolling
                .filter((r) => r.method === 'Persistence')
                .map((r) => (
                  <div key={r.horizon}>
                    {r.horizon}: MAE {r.MAE.toFixed(4)}
                  </div>
                ))}
            </div>
          </div>
        </div>

        <div className="rounded-lg bg-amber-50/70 border border-amber-200 p-3.5">
          <div className="flex items-center gap-2 text-xs font-semibold text-amber-900 mb-1.5">
            <ShieldAlert className="w-4 h-4 text-amber-600" />
            Data Quality Warnings ({activeDs.name})
          </div>
          <ul className="list-disc pl-5 space-y-1 text-xs text-amber-900">
            {(activeDs.quality_warnings || []).map((w, i) => (
              <li key={i}>{w}</li>
            ))}
          </ul>
        </div>
      </div>
    </div>
  );
}
