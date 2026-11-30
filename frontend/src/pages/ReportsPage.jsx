import React, { useState, useEffect, useCallback } from 'react';
import { apiGet } from '../api';
import { LoadingState, ErrorState, NoticeBanner } from '../components/UI';
import { Download, FileText, BarChart2, Cpu, Radio, Activity } from 'lucide-react';

const SECTIONS = [
  { id: 'all',        label: 'All Sections',   icon: <FileText   size={15} /> },
  { id: 'datasets',   label: 'Datasets',        icon: <Cpu        size={15} /> },
  { id: 'models',     label: 'Models',          icon: <BarChart2  size={15} /> },
  { id: 'forecasting',label: 'Forecasting',     icon: <Activity   size={15} /> },
  { id: 'telemetry',  label: 'Telemetry',       icon: <Radio      size={15} /> },
];

function downloadFromUrl(url) {
  const a = document.createElement('a');
  a.href = url;
  a.download = '';
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
}

function SummaryTable({ title, rows, cols, headers }) {
  if (!rows || rows.length === 0) return null;
  return (
    <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
      <div className="px-5 py-4 border-b border-slate-100 flex items-center gap-2">
        <span className="text-sm font-semibold text-slate-700">{title}</span>
      </div>
      <div className="overflow-x-auto">
        <table className="w-full text-sm">
          <thead className="bg-slate-50">
            <tr>
              {cols.map((c, i) => (
                <th key={c} className="px-5 py-3 text-left text-xs font-semibold text-slate-500 uppercase tracking-wide whitespace-nowrap">
                  {headers?.[i] ?? c}
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-100">
            {rows.map((row, ri) => (
              <tr key={ri} className="hover:bg-slate-50 transition">
                {cols.map(c => (
                  <td key={c} className="px-5 py-3 text-slate-700 whitespace-nowrap">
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

export default function ReportsPage() {
  const [section, setSection] = useState('all');
  const [data,    setData]    = useState(null);
  const [loading, setLoading] = useState(true);
  const [error,   setError]   = useState(null);
  const [exporting, setExporting] = useState(false);

  const fetchData = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const d = await apiGet(`/api/reports/summary?section=${section}`);
      setData(d);
    } catch (e) {
      setError(e.message || 'Failed to load report data');
    } finally {
      setLoading(false);
    }
  }, [section]);

  useEffect(() => { fetchData(); }, [fetchData]);

  const handleExport = (format) => {
    setExporting(true);
    downloadFromUrl(`/api/reports/export/${format}?section=${section}`);
    setTimeout(() => setExporting(false), 2000);
  };

  /* ---- data shorthands ---- */
  const r = data ?? {};
  const bitbrainsModels = r.bitbrains_models        ?? [];
  const pm100Models     = r.pm100_models            ?? [];
  const m100Rolling     = r.m100_selected_rolling   ?? [];
  const m100TempQuality = r.m100_temporal_quality   ?? [];
  const m100NodeStats   = r.m100_node_stats         ?? [];
  const datasetSummary  = r.datasets                ?? r.dataset_summary ?? {};
  const generatedAt     = r.generated_at            ?? '';

  const show = id => section === 'all' || section === id;

  return (
    <div className="p-6 space-y-6">
      {/* header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-2xl font-bold text-slate-800">Reports</h1>
          <p className="text-slate-500 mt-1 text-sm">
            Summarised model performance, dataset metrics and telemetry reports.
            {generatedAt && (
              <span className="ml-2 text-xs text-slate-400">Generated: {generatedAt}</span>
            )}
          </p>
        </div>
        <div className="flex gap-2 flex-wrap">
          <button
            onClick={() => handleExport('csv')}
            disabled={exporting}
            className="flex items-center gap-2 px-4 py-2 bg-teal-500 hover:bg-teal-600 text-white rounded-lg text-sm font-semibold transition disabled:opacity-60"
          >
            <Download size={14} />
            Export CSV
          </button>
          <button
            onClick={() => handleExport('pdf')}
            disabled={exporting}
            className="flex items-center gap-2 px-4 py-2 bg-blue-500 hover:bg-blue-600 text-white rounded-lg text-sm font-semibold transition disabled:opacity-60"
          >
            <Download size={14} />
            Export PDF
          </button>
        </div>
      </div>

      {/* section selector */}
      <div className="flex flex-wrap gap-2">
        {SECTIONS.map(s => (
          <button
            key={s.id}
            onClick={() => setSection(s.id)}
            className={`flex items-center gap-2 px-4 py-2 rounded-full border text-sm font-semibold transition ${
              section === s.id
                ? 'bg-teal-500 text-white border-teal-500 shadow'
                : 'bg-white text-slate-600 border-slate-200 hover:border-teal-400'
            }`}
          >
            {s.icon}
            {s.label}
          </button>
        ))}
      </div>

      {loading && <LoadingState message="Loading report…" />}
      {error   && !loading && <ErrorState message={error} onRetry={fetchData} />}

      {!loading && !error && (
        <div className="space-y-6">
          {/* ---- Dataset summary ---- */}
          {show('datasets') && Object.keys(datasetSummary).length > 0 && (
            <section>
              <h2 className="text-sm font-semibold text-slate-600 uppercase tracking-wider mb-3">Dataset Summary</h2>
              <div className="grid grid-cols-1 md:grid-cols-3 gap-4">
                {Object.entries(datasetSummary).map(([key, ds]) => {
                  const rowCount = ds.rows ?? ds.total_rows ?? 0;
                  const colCount = Array.isArray(ds.columns) ? ds.columns.length : (ds.columns ?? 0);
                  const dateRange = ds.date_range ?? (ds.start_time && ds.end_time ? `${ds.start_time} to ${ds.end_time}` : null);
                  const missingDict = ds.missing_values ?? {};
                  const missingTotal = Object.values(missingDict).reduce((a, b) => a + Number(b || 0), 0);
                  const missingPct = rowCount * colCount > 0 ? (100 * missingTotal) / (rowCount * colCount) : 0;
                  const note = ds.notes ?? (ds.quality_warnings?.[0] || null);
                  return (
                    <div key={key} className="bg-white rounded-xl border border-slate-200 shadow-sm p-5 space-y-2">
                      <p className="text-xs font-semibold text-teal-600 uppercase tracking-wide">{ds.name ?? key}</p>
                      <p className="text-xl font-bold text-slate-800">
                        {Number(rowCount).toLocaleString()}
                        <span className="text-sm font-normal text-slate-400 ml-1">rows</span>
                      </p>
                      <div className="text-xs text-slate-500 space-y-1">
                        {colCount > 0 && <div><span className="font-medium">Columns:</span> {colCount}</div>}
                        {dateRange && <div><span className="font-medium">Range:</span> {dateRange}</div>}
                        <div><span className="font-medium">Missing:</span> {missingPct.toFixed(2)}%</div>
                        {note && <div className="text-amber-600 italic">{note}</div>}
                      </div>
                    </div>
                  );
                })}
              </div>
            </section>
          )}

          {/* ---- Model performance: Bitbrains ---- */}
          {show('models') && (
            <section>
              <h2 className="text-sm font-semibold text-slate-600 uppercase tracking-wider mb-3">Model Performance</h2>
              <div className="space-y-4">
                <SummaryTable
                  title="Bitbrains — VM Workload Forecasting"
                  rows={bitbrainsModels}
                  cols={['Model', 'MAE', 'RMSE', 'R2']}
                  headers={['Model', 'MAE (CPU %)', 'RMSE (CPU %)', 'R²']}
                />
                <SummaryTable
                  title="PM100 — Job Power Prediction"
                  rows={pm100Models}
                  cols={['Model', 'MAE_W', 'RMSE_W', 'R2']}
                  headers={['Model', 'MAE (W)', 'RMSE (W)', 'R²']}
                />
                <NoticeBanner type="info">
                  PM100 target field is <code className="font-mono text-xs">node_power_mean</code>. 
                  Exact aggregation semantics require verification against sensor documentation.
                </NoticeBanner>
              </div>
            </section>
          )}

          {/* ---- Forecasting ---- */}
          {show('forecasting') && m100Rolling.length > 0 && (
            <section>
              <h2 className="text-sm font-semibold text-slate-600 uppercase tracking-wider mb-3">M100 Forecasting — Rolling Window</h2>
              <SummaryTable
                title="Selected Rolling-Window Results (all horizons)"
                rows={m100Rolling}
                cols={['method', 'horizon', 'MAE', 'RMSE', 'R2']}
                headers={['Model', 'Horizon', 'MAE', 'RMSE', 'R²']}
              />
            </section>
          )}

          {/* ---- Telemetry quality ---- */}
          {show('telemetry') && (
            <section>
              <h2 className="text-sm font-semibold text-slate-600 uppercase tracking-wider mb-3">M100 Telemetry Analysis</h2>
              <div className="space-y-4">
                {m100TempQuality.length > 0 && (
                  <SummaryTable
                    title="Temporal Coverage Quality"
                    rows={m100TempQuality}
                    cols={['node', 'rows', 'interval_15min_pct', 'start', 'end']}
                    headers={['Node ID', 'Records', '15-min %', 'Start', 'End']}
                  />
                )}
                {m100NodeStats.length > 0 && (
                  <SummaryTable
                    title="Node Power Statistics"
                    rows={m100NodeStats}
                    cols={['node_id', 'power_mean', 'power_max', 'gpu_temp_mean', 'fan_rpm_mean']}
                    headers={['Node ID', 'Mean Power', 'Max Power', 'Mean GPU Temp (°C)', 'Mean Fan (RPM)']}
                  />
                )}
                <NoticeBanner type="warning">
                  M100 power values are recorded in dataset-native units.
                  Temperature and fan readings are infrastructure telemetry indicators —
                  they do not directly represent cooling electricity consumption.
                </NoticeBanner>
              </div>
            </section>
          )}

          {/* Export reminder */}
          <div className="bg-slate-50 border border-slate-200 rounded-xl p-5 flex items-center justify-between flex-wrap gap-4">
            <div>
              <p className="text-sm font-semibold text-slate-700">Export this report</p>
              <p className="text-xs text-slate-500 mt-0.5">Download a CSV spreadsheet or PDF document of the section selected above.</p>
            </div>
            <div className="flex gap-3">
              <button
                onClick={() => handleExport('csv')}
                disabled={exporting}
                className="flex items-center gap-2 px-5 py-2 bg-teal-500 hover:bg-teal-600 text-white rounded-lg text-sm font-semibold transition disabled:opacity-60"
              >
                <Download size={14} /> CSV
              </button>
              <button
                onClick={() => handleExport('pdf')}
                disabled={exporting}
                className="flex items-center gap-2 px-5 py-2 bg-blue-500 hover:bg-blue-600 text-white rounded-lg text-sm font-semibold transition disabled:opacity-60"
              >
                <Download size={14} /> PDF
              </button>
            </div>
          </div>
        </div>
      )}
    </div>
  );
}
