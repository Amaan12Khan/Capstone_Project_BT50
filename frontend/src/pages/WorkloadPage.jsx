import React, { useEffect, useState } from 'react';
import {
  Area,
  AreaChart,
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
import { Filter, RefreshCw } from 'lucide-react';
import { apiGet } from '../api';
import { ChartCard, ErrorState, LoadingState, NoticeBanner } from '../components/UI';

export default function WorkloadPage() {
  const [vm, setVm] = useState('all');
  const [startDate, setStartDate] = useState('');
  const [endDate, setEndDate] = useState('');
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = (targetVm = vm, sDate = startDate, eDate = endDate) => {
    setLoading(true);
    setError('');
    const params = new URLSearchParams({ vm: targetVm });
    if (sDate) params.set('start_date', sDate);
    if (eDate) params.set('end_date', eDate);
    apiGet(`/api/workload?${params.toString()}`)
      .then((res) => {
        setData(res);
        if (!sDate && res.date_min) setStartDate(res.date_min.slice(0, 10));
        if (!eDate && res.date_max) setEndDate(res.date_max.slice(0, 10));
      })
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load('all', '', '');
  }, []);

  if (loading && !data) return <LoadingState label="Loading Bitbrains workload analytics..." />;
  if (error) return <ErrorState message={error} onRetry={() => load()} />;

  return (
    <div className="space-y-6">
      <NoticeBanner title="Bitbrains Dataset (100 Virtual Machines · 186,594 Records)" tone="teal">
        15-minute VM workload traces evaluated chronologically with 4 verified forecasting models.{' '}
        {data.mem_outliers_count} Memory usage [%] record exceeds 0–100% and is preserved without silent clipping.
      </NoticeBanner>

      {/* Filter Bar */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4 flex flex-wrap items-end gap-4">
        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Virtual Machine</label>
          <select
            value={vm}
            onChange={(e) => {
              const nextVm = e.target.value;
              setVm(nextVm);
              load(nextVm, startDate, endDate);
            }}
            className="rounded-lg border border-slate-300 bg-white px-3 py-2 text-xs font-medium text-slate-800 focus:ring-2 focus:ring-teal-500"
          >
            <option value="all">All 100 VMs (Cluster Mean)</option>
            {data.vms.map((id) => (
              <option key={id} value={id}>
                {id}
              </option>
            ))}
          </select>
        </div>

        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">Start Date</label>
          <input
            type="date"
            value={startDate}
            min={data.date_min.slice(0, 10)}
            max={data.date_max.slice(0, 10)}
            onChange={(e) => setStartDate(e.target.value)}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs text-slate-800"
          />
        </div>

        <div>
          <label className="block text-xs font-semibold text-slate-600 mb-1">End Date</label>
          <input
            type="date"
            value={endDate}
            min={data.date_min.slice(0, 10)}
            max={data.date_max.slice(0, 10)}
            onChange={(e) => setEndDate(e.target.value)}
            className="rounded-lg border border-slate-300 px-3 py-1.5 text-xs text-slate-800"
          />
        </div>

        <button
          type="button"
          onClick={() => load(vm, startDate, endDate)}
          className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-teal-600 hover:bg-teal-700 text-white text-xs font-medium transition-colors"
        >
          <Filter className="w-3.5 h-3.5" />
          Apply Filter
        </button>

        <button
          type="button"
          onClick={() => {
            const minD = data.date_min.slice(0, 10);
            const maxD = data.date_max.slice(0, 10);
            setVm('all');
            setStartDate(minD);
            setEndDate(maxD);
            load('all', minD, maxD);
          }}
          className="inline-flex items-center gap-1.5 px-3 py-2 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-slate-700 text-xs font-medium transition-colors"
        >
          <RefreshCw className="w-3.5 h-3.5" />
          Reset
        </button>
      </div>

      {/* CPU & Memory Trends */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title={`CPU Utilization Over Time (${vm === 'all' ? 'Cluster Mean' : vm})`}
          subtitle="15-minute sampled CPU usage [%]"
          exportName="bitbrains-cpu-utilization.png"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data.utilization_series}>
                <defs>
                  <linearGradient id="bbCpuGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#0d9488" stopOpacity={0.3} />
                    <stop offset="95%" stopColor="#0d9488" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="timestamp"
                  tickFormatter={(v) => String(v).slice(5, 16)}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  minTickGap={28}
                />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} unit="%" />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Area
                  type="monotone"
                  dataKey="cpu_mean"
                  name="CPU Usage (%)"
                  stroke="#0d9488"
                  fill="url(#bbCpuGrad)"
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard
          title={`Memory Utilization Over Time (${vm === 'all' ? 'Cluster Mean' : vm})`}
          subtitle="15-minute sampled Memory usage [%]"
          exportName="bitbrains-memory-utilization.png"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <AreaChart data={data.utilization_series}>
                <defs>
                  <linearGradient id="bbMemGrad" x1="0" y1="0" x2="0" y2="1">
                    <stop offset="5%" stopColor="#2563eb" stopOpacity={0.28} />
                    <stop offset="95%" stopColor="#2563eb" stopOpacity={0} />
                  </linearGradient>
                </defs>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="timestamp"
                  tickFormatter={(v) => String(v).slice(5, 16)}
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  minTickGap={28}
                />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} unit="%" />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Area
                  type="monotone"
                  dataKey="mem_mean"
                  name="Memory Usage (%)"
                  stroke="#2563eb"
                  fill="url(#bbMemGrad)"
                  strokeWidth={2}
                />
              </AreaChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>

      {/* Historical vs Predicted & VM-wise */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title={`Historical vs Predicted CPU Utilization (${vm === 'all' ? 'Cluster Mean' : vm})`}
          subtitle={`Held-out chronological test split (${data.test_start.slice(0, 10)} to ${data.test_end.slice(0, 10)})`}
          exportName="bitbrains-actual-vs-predicted.png"
        >
          <div className="h-72">
            {data.prediction_series.length === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                No held-out test predictions inside the selected date window (test split starts {data.test_start.slice(0, 10)}).
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <LineChart data={data.prediction_series}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                  <XAxis
                    dataKey="timestamp"
                    tickFormatter={(v) => String(v).slice(5, 16)}
                    tick={{ fontSize: 10, fill: '#64748b' }}
                    minTickGap={26}
                  />
                  <YAxis tick={{ fontSize: 11, fill: '#64748b' }} unit="%" />
                  <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                  <Legend wrapperStyle={{ fontSize: 11 }} />
                  <Line type="monotone" dataKey="actual" name="Actual CPU" stroke="#0f172a" dot={false} strokeWidth={2.2} />
                  <Line type="monotone" dataKey="xgboost" name="XGBoost" stroke="#0d9488" dot={false} strokeWidth={1.8} />
                  <Line
                    type="monotone"
                    dataKey="persistence"
                    name="Persistence"
                    stroke="#94a3b8"
                    strokeDasharray="4 4"
                    dot={false}
                    strokeWidth={1.5}
                  />
                </LineChart>
              </ResponsiveContainer>
            )}
          </div>
        </ChartCard>

        <ChartCard
          title="VM-Wise Utilization Comparison (Top 25 VMs by Mean CPU)"
          subtitle="Mean CPU (%) and Mean Memory (%) per virtual machine"
          exportName="bitbrains-vm-comparison.png"
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.vm_comparison}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="node_id"
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  angle={-35}
                  textAnchor="end"
                  height={50}
                />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} unit="%" />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="cpu_mean" name="Mean CPU (%)" fill="#0d9488" radius={[3, 3, 0, 0]} />
                <Bar dataKey="mem_mean" name="Mean Memory (%)" fill="#2563eb" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>

      {/* Model Comparison Chart + Verified Table */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title="Bitbrains Model Error Comparison"
          subtitle="MAE and RMSE across 37,180 chronological test samples"
          exportName="bitbrains-model-comparison.png"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.models}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="Model" tick={{ fontSize: 11, fill: '#334155' }} />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="MAE" name="MAE" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="RMSE" name="RMSE" fill="#2563eb" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5">
          <h3 className="text-sm font-semibold text-slate-900">Verified Model Comparison Table</h3>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">
            Reported results from <span className="font-mono">reports/benchmark_results.csv</span>
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 uppercase text-[11px]">
                  <th className="py-2.5 px-3">Model</th>
                  <th className="py-2.5 px-3 text-right">MAE</th>
                  <th className="py-2.5 px-3 text-right">RMSE</th>
                  <th className="py-2.5 px-3 text-right">R²</th>
                  <th className="py-2.5 px-3 text-right">High-Load RMSE</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.models.map((row) => (
                  <tr
                    key={row.Model}
                    className={row.Model === 'XGBoost' ? 'bg-teal-50/60 font-semibold' : 'hover:bg-slate-50'}
                  >
                    <td className="py-2.5 px-3 text-slate-900">{row.Model}</td>
                    <td className="py-2.5 px-3 text-right font-mono">{row.MAE.toFixed(4)}</td>
                    <td className="py-2.5 px-3 text-right font-mono">{row.RMSE.toFixed(4)}</td>
                    <td className="py-2.5 px-3 text-right font-mono text-teal-700">{row.R2.toFixed(4)}</td>
                    <td className="py-2.5 px-3 text-right font-mono">{row.High_load_RMSE.toFixed(4)}</td>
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
