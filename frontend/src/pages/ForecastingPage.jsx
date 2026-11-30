import React, { useState, useEffect, useCallback } from 'react';
import {
  LineChart, Line, BarChart, Bar, XAxis, YAxis, CartesianGrid,
  Tooltip, Legend, ResponsiveContainer,
} from 'recharts';
import { ChartCard, NoticeBanner, LoadingState, ErrorState } from '../components/UI';
import { apiGet } from '../api';

const DATASETS = [
  { id: 'bitbrains', label: 'Bitbrains (VM Workload)' },
  { id: 'pm100',    label: 'PM100 (Job Power)' },
  { id: 'm100',     label: 'M100 (Rack Telemetry)' },
];

const MODELS_BY_DATASET = {
  bitbrains: [
    { value: 'Persistence', label: 'Persistence' },
    { value: 'Random Forest', label: 'Random Forest' },
    { value: 'HistGradientBoosting', label: 'HistGradientBoosting' },
    { value: 'XGBoost', label: 'XGBoost' },
  ],
  pm100: [
    { value: 'Allocation-only XGBoost', label: 'Allocation-only XGBoost' },
    { value: 'Scheduling-aware XGBoost', label: 'Scheduling-aware XGBoost' },
    { value: 'Historical configuration baseline', label: 'Historical configuration baseline' },
  ],
  m100: [
    { value: 'Persistence', label: 'Persistence' },
    { value: 'Power_only', label: 'Power-only' },
    { value: 'Power_Temperature_Fan', label: 'Power + Temp + Fan' },
    { value: 'Rolling_Mean_2', label: 'Rolling Mean 2' },
    { value: 'Rolling_Mean_4', label: 'Rolling Mean 4' },
  ],
};

const HORIZONS = ['15min', '30min', '60min'];

const UNIT_LABELS = {
  bitbrains: 'CPU Utilisation (%)',
  pm100:     'Power Target (W)',
  m100:      'Power (dataset units)',
};

const COLORS = ['#14b8a6', '#3b82f6', '#f59e0b', '#8b5cf6', '#10b981'];

const fmtNum = (n, dp = 4) =>
  n == null ? '—' : Number(n).toFixed(dp);

export default function ForecastingPage() {
  const [dataset, setDataset]   = useState('m100');
  const [model,   setModel]     = useState('Persistence');
  const [horizon, setHorizon]   = useState('15min');
  const [data,    setData]      = useState(null);
  const [loading, setLoading]   = useState(false);
  const [error,   setError]     = useState(null);

  const fetchData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({ dataset, model, horizon });
      const d = await apiGet(`/api/forecasting?${params}`);
      setData(d);
    } catch (e) {
      setError(e.message || 'Failed to load forecasting data');
    } finally {
      setLoading(false);
    }
  }, [dataset, model, horizon]);

  useEffect(() => { fetchData(); }, [fetchData]);

  // reset model when dataset changes
  useEffect(() => {
    setModel(MODELS_BY_DATASET[dataset]?.[0]?.value ?? 'Persistence');
  }, [dataset]);

  /* ----- metric summary for the selected combo ----- */
  const selectedMetrics = (() => {
    if (!data) return null;
    if (data.metrics && (data.metrics.MAE != null || data.metrics.RMSE != null || data.metrics.R2 != null)) {
      return {
        mae: data.metrics.MAE,
        rmse: data.metrics.RMSE,
        r2: data.metrics.R2,
        samples: data.metrics.samples,
        source: data.metrics.source,
        model: data.model ?? model,
      };
    }
    if (dataset === 'm100') {
      const tbl = data.tables?.m100_selected_rolling ?? [];
      const row =
        tbl.find(r => (r.method ?? r.model) === model && r.horizon === horizon) ||
        tbl.find(r => (r.method ?? r.model) === model) ||
        tbl[0];
      return row ? { mae: row.MAE ?? row.mae, rmse: row.RMSE ?? row.rmse, r2: row.R2 ?? row.r2, model: row.method ?? row.model } : null;
    }
    if (dataset === 'bitbrains') {
      const tbl = data.tables?.bitbrains ?? [];
      const row = tbl.find(r => (r.Model ?? r.model) === model) || tbl[0];
      return row ? { mae: row.MAE ?? row.mae, rmse: row.RMSE ?? row.rmse, r2: row.R2 ?? row.r2, model: row.Model ?? row.model } : null;
    }
    if (dataset === 'pm100') {
      const tbl = data.tables?.pm100 ?? [];
      const row = tbl.find(r => (r.Model ?? r.model) === model) || tbl[0];
      return row ? { mae: row.MAE_W ?? row.MAE ?? row.mae, rmse: row.RMSE_W ?? row.RMSE ?? row.rmse, r2: row.R2 ?? row.r2, model: row.Model ?? row.model } : null;
    }
    return null;
  })();

  /* ----- error distribution for bar chart ----- */
  const errorDist = data?.error_distribution ?? [];
  const seriesData = data?.series ?? [];

  /* ----- all-models table data ----- */
  const allBitbrainsRows = data?.tables?.bitbrains ?? [];
  const allPm100Rows     = data?.tables?.pm100 ?? [];
  const m100Rolling      = data?.tables?.m100_selected_rolling ?? [];
  const m100All          = data?.tables?.m100_rolling_all ?? [];
  const m100Multi        = data?.tables?.m100_multi_horizon ?? [];

  return (
    <div className="p-6 space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-800">Forecasting &amp; Model Comparison</h1>
        <p className="text-slate-500 mt-1 text-sm">
          Actual vs predicted values, error distribution and cross-model performance tables.
        </p>
      </div>

      <NoticeBanner type="info">
        Persistence baseline is most competitive at the 15-min horizon for M100 rack power.
        Rolling Mean variants reduce RMSE at longer (30 / 60-min) horizons.
        All Bitbrains models achieve R² &gt; 0.98. PM100 Allocation-only XGBoost R² = 0.9548.
      </NoticeBanner>

      {/* ---- Controls ---- */}
      <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 flex flex-wrap gap-6 items-end">
        <div>
          <label className="block text-xs font-semibold text-slate-500 mb-1">Dataset</label>
          <select
            value={dataset}
            onChange={e => setDataset(e.target.value)}
            className="border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-teal-400"
          >
            {DATASETS.map(d => (
              <option key={d.id} value={d.id}>{d.label}</option>
            ))}
          </select>
        </div>
        <div>
          <label className="block text-xs font-semibold text-slate-500 mb-1">Model</label>
          <select
            value={model}
            onChange={e => setModel(e.target.value)}
            className="border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-teal-400"
          >
            {(MODELS_BY_DATASET[dataset] ?? []).map(m => (
              <option key={m.value} value={m.value}>{m.label}</option>
            ))}
          </select>
        </div>
        {dataset === 'm100' && (
          <div>
            <label className="block text-xs font-semibold text-slate-500 mb-1">Horizon</label>
            <select
              value={horizon}
              onChange={e => setHorizon(e.target.value)}
              className="border border-slate-300 rounded-lg px-3 py-2 text-sm focus:outline-none focus:ring-2 focus:ring-teal-400"
            >
              {HORIZONS.map(h => (
                <option key={h} value={h}>{h}</option>
              ))}
            </select>
          </div>
        )}
        <button
          onClick={fetchData}
          className="ml-auto px-5 py-2 bg-teal-500 hover:bg-teal-600 text-white rounded-lg text-sm font-semibold transition"
        >
          Refresh
        </button>
      </div>

      {/* ---- Metric cards ---- */}
      {selectedMetrics && (
        <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
          {[
            { label: 'MAE',     value: fmtNum(selectedMetrics.mae)  },
            { label: 'RMSE',    value: fmtNum(selectedMetrics.rmse) },
            { label: 'R²',      value: fmtNum(selectedMetrics.r2, 4) },
            { label: 'Model',   value: selectedMetrics.model ?? model },
          ].map(c => (
            <div key={c.label} className="bg-white rounded-xl border border-slate-200 shadow-sm p-4">
              <p className="text-xs text-slate-500 font-medium mb-1">{c.label}</p>
              <p className="text-xl font-bold text-slate-800 truncate">{c.value}</p>
              {c.label === 'MAE' && (
                <p className="text-xs text-slate-400 mt-1">{UNIT_LABELS[dataset]}</p>
              )}
            </div>
          ))}
        </div>
      )}

      {loading && <LoadingState message="Loading forecasting data…" />}
      {error   && !loading && <ErrorState message={error} onRetry={fetchData} />}

      {!loading && !error && data && (
        <>
          {/* ---- Actual vs Predicted ---- */}
          <ChartCard id="chart-forecast-series" title={`Actual vs Predicted — ${model} (${dataset === 'm100' ? horizon : 'full test set'})`}>
            {seriesData.length === 0 ? (
              <p className="text-slate-400 text-sm">No series data available for this selection.</p>
            ) : (
              <ResponsiveContainer width="100%" height={320}>
                <LineChart data={seriesData} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis dataKey="label" tick={{ fontSize: 11 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Legend />
                  <Line type="monotone" dataKey="actual"    stroke="#3b82f6" dot={false} strokeWidth={2} name="Actual" />
                  <Line type="monotone" dataKey="predicted" stroke="#14b8a6" dot={false} strokeWidth={2} name="Predicted" strokeDasharray="4 2" />
                </LineChart>
              </ResponsiveContainer>
            )}
          </ChartCard>

          {/* ---- Error Distribution ---- */}
          <ChartCard id="chart-forecast-errdist" title="Prediction Error Distribution">
            {errorDist.length === 0 ? (
              <p className="text-slate-400 text-sm">No error distribution data available.</p>
            ) : (
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={errorDist} margin={{ top: 10, right: 20, left: 0, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#f1f5f9" />
                  <XAxis dataKey="bin" tick={{ fontSize: 10 }} />
                  <YAxis tick={{ fontSize: 11 }} />
                  <Tooltip />
                  <Bar dataKey="count" fill="#3b82f6" radius={[4, 4, 0, 0]} name="Frequency" />
                </BarChart>
              </ResponsiveContainer>
            )}
          </ChartCard>

          {/* ---- Tables ---- */}
          {dataset === 'bitbrains' && allBitbrainsRows.length > 0 && (
            <ModelTable title="Bitbrains — All Models" rows={allBitbrainsRows} cols={['Model','MAE','RMSE','R2']} />
          )}
          {dataset === 'pm100' && allPm100Rows.length > 0 && (
            <ModelTable title="PM100 — Model Comparison" rows={allPm100Rows} cols={['Model','MAE_W','RMSE_W','R2']} />
          )}
          {dataset === 'm100' && (
            <>
              {m100Rolling.length > 0 && (
                <ModelTable title="M100 — Selected Rolling-Window Results" rows={m100Rolling} cols={['method','horizon','MAE','RMSE','R2']} />
              )}
              {m100All.length > 0 && (
                <ModelTable title="M100 — All Rolling-Window Models" rows={m100All} cols={['method','horizon','MAE','RMSE','R2']} />
              )}
              {m100Multi.length > 0 && (
                <ModelTable title="M100 — Multi-Horizon Feature-Rich Models" rows={m100Multi} cols={['experiment','horizon','MAE','RMSE','R2']} />
              )}
            </>
          )}
        </>
      )}

      {/* ---- Scientific notes ---- */}
      <NoticeBanner type="warning">
        M100 power values are recorded in dataset-native units (not independently calibrated watts).
        Bitbrains metrics reflect CPU utilisation (%). PM100 metrics reflect node_power_mean (W) —
        exact aggregation semantics require verification against sensor documentation.
      </NoticeBanner>
    </div>
  );
}

function ModelTable({ title, rows, cols }) {
  const HEADER_LABELS = {
    model: 'Model', Model: 'Model', method: 'Model', experiment: 'Experiment',
    mae: 'MAE', MAE: 'MAE', MAE_W: 'MAE (W)',
    rmse: 'RMSE', RMSE: 'RMSE', RMSE_W: 'RMSE (W)',
    r2: 'R²', R2: 'R²',
    horizon: 'Horizon',
  };
  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
      <div className="px-5 py-4 border-b border-slate-100">
        <h3 className="text-sm font-semibold text-slate-700">{title}</h3>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="bg-slate-50">
            <tr>
              {cols.map(c => (
                <th key={c} className="px-5 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide">
                  {HEADER_LABELS[c] ?? c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {rows.map((row, i) => (
              <tr key={i} className="hover:bg-slate-50 transition">
                {cols.map(c => (
                  <td key={c} className="px-5 py-3 text-slate-700">
                    {typeof row[c] === 'number' ? row[c].toFixed(4) : (row[c] ?? '—')}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </div>
  );
}
