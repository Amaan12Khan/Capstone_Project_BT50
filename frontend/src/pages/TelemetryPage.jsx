import React, { useEffect, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { apiGet } from '../api';
import { ChartCard, ErrorState, LoadingState, NoticeBanner } from '../components/UI';

export default function TelemetryPage() {
  const [nodeId, setNodeId] = useState('all');
  const [granularity, setGranularity] = useState('daily');
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = (n = nodeId, g = granularity) => {
    setLoading(true);
    setError('');
    apiGet(`/api/telemetry?node_id=${encodeURIComponent(n)}&granularity=${encodeURIComponent(g)}`)
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load('all', 'daily');
  }, []);

  if (loading && !data) return <LoadingState label="Loading M100 rack_0 telemetry..." />;
  if (error) return <ErrorState message={error} onRetry={() => load()} />;

  return (
    <div className="space-y-6">
      <NoticeBanner title="Cooling-Aware Telemetry Boundary" tone="warning">
        {data.disclaimer} Power values are reported in <strong>{data.power_unit_label}</strong> across 16 rack_0
        nodes sampled at 15-minute intervals.
      </NoticeBanner>

      {/* Controls */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4 flex flex-wrap items-center justify-between gap-4">
        <div className="flex flex-wrap items-center gap-4">
          <div>
            <label className="block text-xs font-semibold text-slate-600 mb-1">Rack Node (M100 rack_0)</label>
            <select
              value={nodeId}
              onChange={(e) => {
                setNodeId(e.target.value);
                load(e.target.value, granularity);
              }}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800"
            >
              <option value="all">All 16 Rack Nodes (Mean)</option>
              {data.nodes.map((n) => (
                <option key={n} value={n}>
                  Node {n}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label className="block text-xs font-semibold text-slate-600 mb-1">Time Resolution</label>
            <select
              value={granularity}
              onChange={(e) => {
                setGranularity(e.target.value);
                load(nodeId, e.target.value);
              }}
              className="rounded-lg border border-slate-300 bg-white px-3 py-1.5 text-xs font-medium text-slate-800"
            >
              <option value="daily">Full Multi-Year Daily Trend</option>
              <option value="recent_15min">Recent 14-Day 15-Min Window</option>
            </select>
          </div>
        </div>

        <div className="text-xs text-slate-500">
          Sampling interval: <span className="font-semibold text-slate-700">15 minutes</span> · Active nodes:{' '}
          <span className="font-semibold text-slate-700">16</span>
        </div>
      </div>

      {/* Temperature Trends & Fan Readings */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title="GPU & Ambient Temperature Trends"
          subtitle={`Mean GPU0/1/3/4 core temperature and ambient intake temperature (°C) · ${nodeId === 'all' ? '16-Node Mean' : `Node ${nodeId}`}`}
          exportName="m100-temperature-trends.png"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.series}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="time"
                  tickFormatter={(v) => String(v).slice(0, 10)}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  minTickGap={28}
                />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} unit="°C" />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="gpu_temp_avg" name="GPU Core Temp (°C)" stroke="#ef4444" dot={false} strokeWidth={2} />
                <Line type="monotone" dataKey="ambient_avg" name="Ambient Temp (°C)" stroke="#0d9488" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard
          title="Fan Telemetry Readings Over Time"
          subtitle="Mean rack node fan speed across fan0_0..fan3_0 (RPM)"
          exportName="m100-fan-telemetry.png"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.series}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="time"
                  tickFormatter={(v) => String(v).slice(0, 10)}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  minTickGap={28}
                />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} unit=" RPM" />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line type="monotone" dataKey="fan_rpm_avg" name="Fan Speed (RPM)" stroke="#2563eb" dot={false} strokeWidth={2} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>

      {/* Power vs Temp & Power vs Fan */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title="Power and Temperature Trend Comparison"
          subtitle={`Total power (${data.power_unit_label}) vs GPU core temperature (°C)`}
          exportName="m100-power-vs-temp.png"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.series}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="time"
                  tickFormatter={(v) => String(v).slice(0, 10)}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  minTickGap={28}
                />
                <YAxis yAxisId="p" tick={{ fontSize: 11, fill: '#64748b' }} />
                <YAxis yAxisId="t" orientation="right" tick={{ fontSize: 11, fill: '#64748b' }} unit="°C" />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line yAxisId="p" type="monotone" dataKey="power_avg" name="Power (units)" stroke="#0f172a" dot={false} strokeWidth={2} />
                <Line yAxisId="t" type="monotone" dataKey="gpu_temp_avg" name="GPU Temp (°C)" stroke="#ef4444" dot={false} strokeWidth={1.8} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard
          title="Power and Fan Trend Comparison"
          subtitle={`Total power (${data.power_unit_label}) vs mean fan speed (RPM)`}
          exportName="m100-power-vs-fan.png"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.series}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="time"
                  tickFormatter={(v) => String(v).slice(0, 10)}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  minTickGap={28}
                />
                <YAxis yAxisId="p" tick={{ fontSize: 11, fill: '#64748b' }} />
                <YAxis yAxisId="f" orientation="right" tick={{ fontSize: 11, fill: '#64748b' }} unit=" RPM" />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Line yAxisId="p" type="monotone" dataKey="power_avg" name="Power (units)" stroke="#0f172a" dot={false} strokeWidth={2} />
                <Line yAxisId="f" type="monotone" dataKey="fan_rpm_avg" name="Fan (RPM)" stroke="#2563eb" dot={false} strokeWidth={1.8} />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>

      {/* Node Comparison across 16 Rack Nodes */}
      <ChartCard
        title="Node-Wise Telemetry Comparison (16 M100 Rack Nodes)"
        subtitle="Mean total_power_avg (dataset power units) & GPU core temp (°C) per node"
        exportName="m100-node-comparison.png"
      >
        <div className="h-64">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={data.node_stats}>
              <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
              <XAxis dataKey="node_id" tickFormatter={(v) => `N${v}`} tick={{ fontSize: 11, fill: '#334155' }} />
              <YAxis yAxisId="p" tick={{ fontSize: 11, fill: '#64748b' }} />
              <YAxis yAxisId="t" orientation="right" tick={{ fontSize: 11, fill: '#64748b' }} unit="°C" />
              <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
              <Legend wrapperStyle={{ fontSize: 12 }} />
              <Bar yAxisId="p" dataKey="power_mean" name="Mean Power (units)" fill="#0d9488" radius={[3, 3, 0, 0]} />
              <Bar yAxisId="t" dataKey="gpu_temp_mean" name="Mean GPU Temp (°C)" fill="#f59e0b" radius={[3, 3, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </ChartCard>

      {/* Telemetry Correlation & Data Availability Widgets */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5">
          <h3 className="text-sm font-semibold text-slate-900">Telemetry Correlation with Power</h3>
          <p className="text-xs text-slate-500 mt-0.5 mb-3">
            Mean Pearson & Spearman correlation across 16 nodes (<span className="font-mono">sensor_correlation_summary.csv</span>)
          </p>
          <div className="overflow-x-auto max-h-72">
            <table className="w-full text-xs text-left border-collapse">
              <thead className="sticky top-0 bg-white">
                <tr className="border-b border-slate-200 text-slate-500 uppercase text-[11px]">
                  <th className="py-2 px-2">Sensor</th>
                  <th className="py-2 px-2 text-right">Pearson</th>
                  <th className="py-2 px-2 text-right">Spearman</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.sensor_correlations.map((s) => (
                  <tr key={s.sensor} className="hover:bg-slate-50">
                    <td className="py-2 px-2 font-mono text-slate-800">{s.sensor}</td>
                    <td className="py-2 px-2 text-right font-mono">{s.mean_pearson.toFixed(4)}</td>
                    <td className="py-2 px-2 text-right font-mono">{s.mean_spearman.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5">
          <h3 className="text-sm font-semibold text-slate-900">Data Availability & Missing Interval Audit</h3>
          <p className="text-xs text-slate-500 mt-0.5 mb-3">
            15-minute cadence regularity & largest logging gap per node (<span className="font-mono">temporal_quality.csv</span>)
          </p>
          <div className="overflow-x-auto max-h-72">
            <table className="w-full text-xs text-left border-collapse">
              <thead className="sticky top-0 bg-white">
                <tr className="border-b border-slate-200 text-slate-500 uppercase text-[11px]">
                  <th className="py-2 px-2">Node</th>
                  <th className="py-2 px-2 text-right">Rows</th>
                  <th className="py-2 px-2 text-right">15m Cadence %</th>
                  <th className="py-2 px-2 text-right">Gaps &gt;15m</th>
                  <th className="py-2 px-2 text-right">Max Gap (h)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.temporal_quality.map((t) => (
                  <tr key={t.node} className="hover:bg-slate-50">
                    <td className="py-2 px-2 font-semibold text-slate-800">Node {t.node}</td>
                    <td className="py-2 px-2 text-right font-mono">{t.rows.toLocaleString()}</td>
                    <td className="py-2 px-2 text-right font-mono text-teal-700">
                      {t.interval_15min_pct.toFixed(3)}%
                    </td>
                    <td className="py-2 px-2 text-right font-mono">{t.interval_over_15min}</td>
                    <td className="py-2 px-2 text-right font-mono text-amber-700">{t.largest_gap_hours}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    </div>
  );
}
