import React, { useState, useEffect, useCallback, useRef } from 'react';
import { apiGet, apiUpload } from '../api';
import { LoadingState, ErrorState, NoticeBanner } from '../components/UI';
import { Upload, Download, Search, Database, AlertCircle } from 'lucide-react';

const DATASETS = [
  { id: 'bitbrains', label: 'Bitbrains', desc: 'VM workload — CPU & memory utilisation' },
  { id: 'pm100',    label: 'PM100',     desc: 'Job records — resource allocation & power' },
  { id: 'm100',     label: 'M100',      desc: 'Rack telemetry — power, temperature, fans' },
];

const PAGE_SIZE = 25;

export default function ExplorerPage() {
  const [dataset, setDataset]       = useState('bitbrains');
  const [source,  setSource]        = useState('verified');
  const [summary, setSummary]       = useState(null);
  const [preview, setPreview]       = useState(null);
  const [page,    setPage]          = useState(1);
  const [search,  setSearch]        = useState('');
  const [column,  setColumn]        = useState('all');
  const [loading, setLoading]       = useState(false);
  const [error,   setError]         = useState(null);
  const [uploading, setUploading]   = useState(false);
  const [uploadMsg, setUploadMsg]   = useState('');
  const fileRef = useRef(null);

  /* ----- fetch summary once per dataset/source ----- */
  const fetchSummary = useCallback(async () => {
    try {
      const d = await apiGet(`/api/datasets/${dataset}/summary?source=${source}`);
      setSummary(d);
    } catch { setSummary(null); }
  }, [dataset, source]);

  /* ----- fetch preview (paginated) ----- */
  const fetchPreview = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const params = new URLSearchParams({
        page, page_size: PAGE_SIZE, search, column, source,
      });
      const d = await apiGet(`/api/datasets/${dataset}/preview?${params}`);
      setPreview(d);
    } catch (e) {
      setError(e.message || 'Failed to load preview');
    } finally {
      setLoading(false);
    }
  }, [dataset, source, page, search, column]);

  useEffect(() => { fetchSummary(); }, [fetchSummary]);
  useEffect(() => { fetchPreview(); }, [fetchPreview]);

  /* reset page on dataset/source/search/column change */
  useEffect(() => { setPage(1); }, [dataset, source, search, column]);

  /* ----- upload handler ----- */
  const handleUpload = async (e) => {
    const file = e.target.files?.[0];
    if (!file) return;
    setUploading(true);
    setUploadMsg('');
    try {
      const form = new FormData();
      form.append('file', file);
      const r = await apiUpload(`/api/datasets/${dataset}/upload`, form);
      setUploadMsg(`✅ Uploaded: ${r.rows_imported ?? '?'} rows imported.`);
      setSource('uploaded');
      fetchSummary();
      fetchPreview();
    } catch (err) {
      setUploadMsg(`❌ Upload failed: ${err.message}`);
    } finally {
      setUploading(false);
      e.target.value = '';
    }
  };

  /* ----- download handler ----- */
  const handleDownload = () => {
    const params = new URLSearchParams({ source, search, column });
    window.location.href = `/api/datasets/${dataset}/download?${params}`;
  };

  const columns = preview?.columns ?? [];
  const rows    = preview?.rows    ?? [];
  const total   = preview?.total   ?? 0;
  const totalPages = Math.max(1, Math.ceil(total / PAGE_SIZE));

  return (
    <div className="p-6 space-y-6">
      <div>
        <h1 className="text-2xl font-bold text-slate-800">Dataset Explorer</h1>
        <p className="text-slate-500 mt-1 text-sm">
          Preview, search, filter, upload and download verified datasets.
        </p>
      </div>

      {/* ---- Dataset tabs ---- */}
      <div className="flex gap-2 flex-wrap">
        {DATASETS.map(d => (
          <button
            key={d.id}
            onClick={() => { setDataset(d.id); setSearch(''); setColumn('all'); setSource('verified'); }}
            className={`px-5 py-2 rounded-full text-sm font-semibold border transition ${
              dataset === d.id
                ? 'bg-teal-500 text-white border-teal-500 shadow'
                : 'bg-white text-slate-600 border-slate-200 hover:border-teal-400'
            }`}
          >
            {d.label}
          </button>
        ))}
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-4 gap-6">
        {/* ---- Left: summary + schema ---- */}
        <div className="space-y-4">
          {summary ? (
            <>
              <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4 space-y-3">
                <div className="flex items-center gap-2 mb-2">
                  <Database size={16} className="text-teal-500" />
                  <span className="text-sm font-semibold text-slate-700">{summary.dataset_label ?? summary.name ?? dataset}</span>
                </div>
                {[
                  { label: 'Rows',          value: Number(summary.total_rows ?? summary.rows ?? 0).toLocaleString() },
                  { label: 'Columns',       value: summary.total_columns ?? (Array.isArray(summary.columns) ? summary.columns.length : 0) },
                  { label: 'Missing cells', value: Number(summary.missing_values_total ?? 0).toLocaleString() },
                  { label: 'Missing %',     value: `${Number(summary.missing_pct ?? 0).toFixed(2)}%` },
                  { label: 'Source',        value: summary.source ?? source },
                ].map(r => (
                  <div key={r.label} className="flex justify-between text-sm">
                    <span className="text-slate-500">{r.label}</span>
                    <span className="font-semibold text-slate-700">{r.value}</span>
                  </div>
                ))}
              </div>

              {/* quality warnings */}
              {((summary.warnings ?? summary.quality_warnings ?? []).length > 0) && (
                <div className="bg-amber-50 border border-amber-200 rounded-xl p-4 space-y-2">
                  <div className="flex items-center gap-2 mb-1">
                    <AlertCircle size={14} className="text-amber-500" />
                    <span className="text-xs font-semibold text-amber-700">Data Quality Warnings</span>
                  </div>
                  {(summary.warnings ?? summary.quality_warnings ?? []).map((w, i) => (
                    <p key={i} className="text-xs text-amber-700">{w}</p>
                  ))}
                </div>
              )}

              {/* schema */}
              {(summary.schema ?? []).length > 0 && (
                <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
                  <div className="px-4 py-3 border-b border-slate-100">
                    <span className="text-xs font-semibold text-slate-600">Schema</span>
                  </div>
                  <div className="max-h-72 overflow-y-auto">
                    <table className="w-full text-xs">
                      <thead className="bg-slate-50 sticky top-0">
                        <tr>
                          <th className="px-3 py-2 text-left text-slate-500 font-semibold">Column</th>
                          <th className="px-3 py-2 text-left text-slate-500 font-semibold">Type</th>
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-50">
                        {summary.schema.map(s => (
                          <tr key={s.column} className="hover:bg-slate-50">
                            <td className="px-3 py-1.5 font-mono text-teal-700">{s.column}</td>
                            <td className="px-3 py-1.5 text-slate-500">{s.dtype}</td>
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  </div>
                </div>
              )}
            </>
          ) : (
            <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4 text-sm text-slate-400">
              Loading summary…
            </div>
          )}
        </div>

        {/* ---- Right: preview table ---- */}
        <div className="lg:col-span-3 space-y-4">
          {/* toolbar */}
          <div className="bg-white rounded-xl border border-slate-200 shadow-sm p-4 flex flex-wrap items-center gap-3">
            {/* source toggle */}
            <div className="flex rounded-lg border border-slate-200 overflow-hidden text-xs font-semibold">
              {['verified', 'uploaded'].map(s => (
                <button
                  key={s}
                  onClick={() => setSource(s)}
                  className={`px-3 py-1.5 capitalize transition ${
                    source === s ? 'bg-teal-500 text-white' : 'bg-white text-slate-500 hover:bg-slate-50'
                  }`}
                >
                  {s}
                </button>
              ))}
            </div>

            {/* search */}
            <div className="flex items-center border border-slate-300 rounded-lg px-3 py-1.5 gap-2 flex-1 min-w-48">
              <Search size={14} className="text-slate-400" />
              <input
                type="text"
                placeholder="Search…"
                value={search}
                onChange={e => setSearch(e.target.value)}
                className="flex-1 text-sm outline-none bg-transparent"
              />
            </div>

            {/* column filter */}
            {columns.length > 0 && (
              <select
                value={column}
                onChange={e => setColumn(e.target.value)}
                className="border border-slate-300 rounded-lg px-3 py-1.5 text-sm focus:outline-none focus:ring-2 focus:ring-teal-400"
              >
                <option value="all">All columns</option>
                {columns.map(c => <option key={c} value={c}>{c}</option>)}
              </select>
            )}

            {/* upload */}
            <button
              onClick={() => fileRef.current?.click()}
              disabled={uploading}
              className="flex items-center gap-1.5 px-4 py-1.5 bg-blue-500 hover:bg-blue-600 text-white rounded-lg text-sm font-semibold transition disabled:opacity-60"
            >
              <Upload size={14} />
              {uploading ? 'Uploading…' : 'Upload CSV'}
            </button>
            <input ref={fileRef} type="file" accept=".csv" onChange={handleUpload} className="hidden" />

            {/* download */}
            <button
              onClick={handleDownload}
              className="flex items-center gap-1.5 px-4 py-1.5 bg-slate-700 hover:bg-slate-800 text-white rounded-lg text-sm font-semibold transition"
            >
              <Download size={14} />
              Download CSV
            </button>
          </div>

          {uploadMsg && (
            <NoticeBanner type={uploadMsg.startsWith('✅') ? 'success' : 'warning'}>
              {uploadMsg}
            </NoticeBanner>
          )}

          {loading && <LoadingState message="Loading preview…" />}
          {error   && !loading && <ErrorState message={error} onRetry={fetchPreview} />}

          {!loading && !error && (
            <>
              <div className="bg-white rounded-xl border border-slate-200 shadow-sm overflow-hidden">
                <div className="px-5 py-3 border-b border-slate-100 flex items-center justify-between">
                  <span className="text-sm font-semibold text-slate-700">
                    {total.toLocaleString()} rows — page {page} / {totalPages}
                  </span>
                  <span className="text-xs text-slate-400">{dataset} · {source}</span>
                </div>
                <div className="overflow-x-auto max-h-[60vh] overflow-y-auto">
                  {rows.length === 0 ? (
                    <p className="p-6 text-slate-400 text-sm">No records found.</p>
                  ) : (
                    <table className="w-full text-xs">
                      <thead className="bg-slate-50 sticky top-0">
                        <tr>
                          {columns.map(c => (
                            <th key={c} className="px-4 py-2.5 text-left text-slate-500 font-semibold whitespace-nowrap">
                              {c}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody className="divide-y divide-slate-50">
                        {rows.map((row, ri) => (
                          <tr key={ri} className="hover:bg-slate-50 transition">
                            {columns.map(c => (
                              <td key={c} className="px-4 py-2 text-slate-700 font-mono whitespace-nowrap max-w-[200px] truncate">
                                {row[c] == null ? <span className="text-slate-300">—</span> : String(row[c])}
                              </td>
                            ))}
                          </tr>
                        ))}
                      </tbody>
                    </table>
                  )}
                </div>
              </div>

              {/* pagination */}
              <div className="flex items-center gap-2 justify-end">
                <button
                  onClick={() => setPage(p => Math.max(1, p - 1))}
                  disabled={page <= 1}
                  className="px-3 py-1.5 rounded-lg border border-slate-200 text-sm disabled:opacity-40 hover:bg-slate-50 transition"
                >
                  Previous
                </button>
                <span className="text-sm text-slate-500">
                  {page} / {totalPages}
                </span>
                <button
                  onClick={() => setPage(p => Math.min(totalPages, p + 1))}
                  disabled={page >= totalPages}
                  className="px-3 py-1.5 rounded-lg border border-slate-200 text-sm disabled:opacity-40 hover:bg-slate-50 transition"
                >
                  Next
                </button>
              </div>
            </>
          )}
        </div>
      </div>
    </div>
  );
}
