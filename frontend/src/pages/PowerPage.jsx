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
import { CheckCircle2, Database, Layers, TestTube2 } from 'lucide-react';
import { apiGet } from '../api';
import { ChartCard, ErrorState, KpiCard, LoadingState, NoticeBanner } from '../components/UI';

export default function PowerPage() {
  const [nodeGroup, setNodeGroup] = useState('all');
  const [data, setData] = useState(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState('');

  const load = (ng = nodeGroup) => {
    setLoading(true);
    setError('');
    apiGet(`/api/power?node_group=${encodeURIComponent(ng)}`)
      .then(setData)
      .catch((e) => setError(e.message))
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    load('all');
  }, []);

  if (loading && !data) return <LoadingState label="Loading PM100 power prediction results..." />;
  if (error) return <ErrorState message={error} onRetry={() => load()} />;

  // Job-size group chart: Allocation-only XGBoost vs Scheduling-aware vs Historical MAE
  const groupNames = ['1 node', '2-8 nodes', '9-16 nodes', '17-32 nodes', '33-64 nodes', '65-128 nodes'];
  const nodeGroupChart = groupNames.map((g) => {
    const entry = { group: g };
    data.node_group_errors
      .filter((r) => r.Node_Group === g)
      .forEach((r) => {
        if (r.Model.includes('Allocation')) entry.alloc_mae = r.MAE_W;
        else if (r.Model.includes('Scheduling')) entry.sched_mae = r.MAE_W;
        else entry.hist_mae = r.MAE_W;
      });
    return entry;
  });

  return (
    <div className="space-y-6">
      <NoticeBanner title="Target Semantics Note (node_power_mean)" tone="info">
        {data.target_note} Evaluation reflects predicted power comparison only on chronological 80/20 split (May–Oct 2020) and does not measure counterfactual energy or cooling savings.
      </NoticeBanner>

      {/* KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <KpiCard
          title="Total Job Records"
          value={data.total_jobs.toLocaleString()}
          subtitle="PM100 job feature table"
          accent="slate"
          icon={Database}
        />
        <KpiCard
          title="Eligible Experimental Jobs"
          value={data.eligible_jobs.toLocaleString()}
          subtitle="Filtered energy-eligible jobs"
          accent="teal"
          icon={CheckCircle2}
        />
        <KpiCard
          title="Training Jobs"
          value={data.training_jobs.toLocaleString()}
          subtitle="Chronological 80% split"
          accent="blue"
          icon={Layers}
        />
        <KpiCard
          title="Testing Jobs"
          value={data.testing_jobs.toLocaleString()}
          subtitle="Chronological 20% held-out"
          accent="emerald"
          icon={TestTube2}
        />
      </div>

      {/* Actual vs Predicted & Error Distribution */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title="Actual vs Predicted Power Target (node_power_mean)"
          subtitle="Sorted held-out sample jobs comparing actual Watts against V3 predictions"
          exportName="pm100-actual-vs-predicted.png"
          rightSlot={
            <select
              value={nodeGroup}
              onChange={(e) => {
                setNodeGroup(e.target.value);
                load(e.target.value);
              }}
              className="rounded-lg border border-slate-300 bg-white px-2.5 py-1 text-xs font-medium text-slate-700"
            >
              <option value="all">All Node Groups</option>
              <option value="1 node">1 node</option>
              <option value="2-8 nodes">2-8 nodes</option>
              <option value="9-16 nodes">9-16 nodes</option>
              <option value="17-32 nodes">17-32 nodes</option>
              <option value="33-64 nodes">33-64 nodes</option>
              <option value="65-128 nodes">65-128 nodes</option>
            </select>
          }
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={data.scatter_sample}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="job_id"
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  minTickGap={30}
                />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} unit=" W" />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Line
                  type="monotone"
                  dataKey="actual_power_w"
                  name="Actual (W)"
                  stroke="#0f172a"
                  dot={false}
                  strokeWidth={2.2}
                />
                <Line
                  type="monotone"
                  dataKey="allocation_only_xgboost_prediction_w"
                  name="Allocation-only XGBoost"
                  stroke="#0d9488"
                  dot={false}
                  strokeWidth={1.8}
                />
                <Line
                  type="monotone"
                  dataKey="scheduling_aware_xgboost_prediction_w"
                  name="Scheduling-aware XGBoost"
                  stroke="#2563eb"
                  dot={false}
                  strokeWidth={1.5}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard
          title="Prediction Error Distribution (Predicted - Actual, W)"
          subtitle="Histogram of signed prediction residuals across 26,331 held-out jobs"
          exportName="pm100-error-distribution.png"
        >
          <div className="h-72">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.error_distribution}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis
                  dataKey="bin"
                  tick={{ fontSize: 10, fill: '#64748b' }}
                  angle={-25}
                  textAnchor="end"
                  height={50}
                />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="allocation_only" name="Allocation-only XGB" fill="#0d9488" />
                <Bar dataKey="scheduling_aware" name="Scheduling-aware XGB" fill="#2563eb" />
                <Bar dataKey="historical_baseline" name="Historical Baseline" fill="#94a3b8" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>

      {/* Allocation Analysis & Model Comparison */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title="Job Resource Allocation Analysis (All 231,238 Jobs)"
          subtitle="Mean node_power_mean (W) and mean allocated cores by node count bucket"
          exportName="pm100-allocation-analysis.png"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.allocation_analysis}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="node_group" tick={{ fontSize: 11, fill: '#334155' }} />
                <YAxis yAxisId="pw" tick={{ fontSize: 11, fill: '#64748b' }} unit=" W" />
                <YAxis yAxisId="cnt" orientation="right" tick={{ fontSize: 11, fill: '#64748b' }} />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar yAxisId="pw" dataKey="mean_power" name="Mean Power (W)" fill="#0d9488" radius={[4, 4, 0, 0]} />
                <Bar yAxisId="cnt" dataKey="mean_cores" name="Mean Cores Alloc" fill="#2563eb" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <ChartCard
          title="Power-Target Prediction by Model"
          subtitle="Verified V3 comparison on 26,331 testing jobs"
          exportName="pm100-model-comparison.png"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={data.models}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="Model" tick={{ fontSize: 10, fill: '#334155' }} />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} unit=" W" />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 12 }} />
                <Bar dataKey="MAE_W" name="MAE (W)" fill="#10b981" radius={[4, 4, 0, 0]} />
                <Bar dataKey="RMSE_W" name="RMSE (W)" fill="#2563eb" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>
      </div>

      {/* Job-Size Group Comparison + Results Table */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <ChartCard
          title="Job-Size Group Comparison (MAE in W)"
          subtitle="Error escalation on multi-node jobs (especially 65-128 nodes)"
          exportName="pm100-job-size-groups.png"
        >
          <div className="h-64">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={nodeGroupChart}>
                <CartesianGrid strokeDasharray="3 3" stroke="#e2e8f0" />
                <XAxis dataKey="group" tick={{ fontSize: 11, fill: '#334155' }} />
                <YAxis tick={{ fontSize: 11, fill: '#64748b' }} unit=" W" />
                <Tooltip contentStyle={{ fontSize: 12, borderRadius: 8 }} />
                <Legend wrapperStyle={{ fontSize: 11 }} />
                <Bar dataKey="alloc_mae" name="Allocation-only XGB" fill="#0d9488" />
                <Bar dataKey="sched_mae" name="Scheduling-aware XGB" fill="#2563eb" />
                <Bar dataKey="hist_mae" name="Historical Baseline" fill="#94a3b8" />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </ChartCard>

        <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5">
          <h3 className="text-sm font-semibold text-slate-900">Verified PM100 Model Results</h3>
          <p className="text-xs text-slate-500 mt-0.5 mb-4">
            Source: <span className="font-mono">reports/power_model_comparison_v3/model_comparison_metrics.csv</span>
          </p>
          <div className="overflow-x-auto">
            <table className="w-full text-xs text-left border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-slate-500 uppercase text-[11px]">
                  <th className="py-2.5 px-3">Model</th>
                  <th className="py-2.5 px-3 text-right">MAE (W)</th>
                  <th className="py-2.5 px-3 text-right">RMSE (W)</th>
                  <th className="py-2.5 px-3 text-right">R²</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                {data.models.map((m) => (
                  <tr
                    key={m.Model}
                    className={m.Model.includes('Allocation') ? 'bg-teal-50/60 font-semibold' : 'hover:bg-slate-50'}
                  >
                    <td className="py-2.5 px-3 text-slate-900">{m.Model}</td>
                    <td className="py-2.5 px-3 text-right font-mono">{m.MAE_W.toFixed(2)}</td>
                    <td className="py-2.5 px-3 text-right font-mono">{m.RMSE_W.toFixed(2)}</td>
                    <td className="py-2.5 px-3 text-right font-mono text-teal-700">{m.R2.toFixed(4)}</td>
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
