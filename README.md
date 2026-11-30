# GREENPULSE – Data Center Intelligence Platform

**Capstone Project · Predictive Cooling and Resource Optimization for Green Data Centers**

---

## Project Structure

```
green-data-center/
├── .venv/                      # Python virtual environment
├── backend/
│   ├── app.py                  # Flask API server  (run this to start)
│   ├── build_cache.py          # One-time cache builder (run once after setup)
│   ├── cache/
│   │   ├── greenpulse.db       # SQLite — pre-processed dataset cache
│   │   └── dashboard_summary.json
│   └── uploads/                # CSV files uploaded via Dataset Explorer
├── frontend/
│   ├── src/
│   │   ├── pages/              # 8 dashboard pages
│   │   ├── components/         # Layout, UI primitives
│   │   ├── api.js              # Fetch helpers
│   │   ├── App.jsx
│   │   └── main.jsx
│   ├── dist/                   # Production build output (auto-generated)
│   ├── package.json
│   ├── vite.config.js
│   └── tailwind.config.js
├── data/                       # Raw CSV / Parquet source data
│   ├── Bitbrains/
│   ├── PM100/
│   └── M100 ExaData/
├── src/                        # ML experiment notebooks / scripts
├── models/                     # Trained model artefacts (.pkl / .json)
└── reports/                    # Experiment result CSVs (benchmark_results, test_predictions …)
```

---

## Prerequisites

| Tool | Minimum version |
|------|----------------|
| Python | 3.11 |
| Node.js | 18 |
| npm | 9 |

---

## One-time Setup

### 1 — Install Python dependencies

```powershell
# From the green-data-center/ root:
.venv\Scripts\python.exe -m pip install flask flask-cors reportlab
```

> All other packages (numpy, pandas, scikit-learn, xgboost, joblib …) are already in .venv.

### 2 — Install Node dependencies

```powershell
npm --prefix frontend install
```

### 3 — Build the data cache (approx. 2-3 min)

```powershell
Set-Location backend
..\\.venv\Scripts\python.exe build_cache.py
```

Expected output:
```
[1/4] Building Bitbrains cache …
[2/4] Building PM100 cache …
[3/4] Building M100 cache …
[4/4] Writing summary JSON …
Cache built successfully → backend/cache/greenpulse.db
```

Re-run this step only if your source datasets change.

### 4 — Build the React frontend (approx. 5 s)

```powershell
npm --prefix frontend run build
```

This creates `frontend/dist/`.

---

## Running the Dashboard

### Option A — Production (Flask serves the built frontend)

Open **one** PowerShell terminal:

```powershell
Set-Location "c:\Users\AMAAN KHAN\OneDrive\Desktop\Capstone Project\green-data-center\backend"
..\\.venv\Scripts\python.exe app.py
```

Then open http://127.0.0.1:5000 in your browser.

---

### Option B — Development (hot-reload Vite + Flask API proxy)

**Terminal 1 — Flask API:**
```powershell
Set-Location "...\green-data-center\backend"
..\\.venv\Scripts\python.exe app.py
```

**Terminal 2 — Vite dev server:**
```powershell
Set-Location "...\green-data-center\frontend"
npm run dev
```

Then open http://localhost:5173. API calls are proxied to Flask on port 5000.

---

## Dashboard Pages

| # | Page | Dataset | Key features |
|---|------|---------|--------------|
| 1 | Overview Dashboard | All | KPI cards, 5 summary charts, data quality panel |
| 2 | Workload Analytics | Bitbrains | VM selector, CPU/memory trends, model comparison (XGBoost R2 0.9905) |
| 3 | Power Prediction | PM100 | 231k job records, actual vs predicted, job-size analysis |
| 4 | Cooling & Telemetry | M100 | GPU/ambient temp, fan readings, 16-node comparison |
| 5 | Forecasting & Models | All | Horizon selector, actual vs predicted, full metric tables |
| 6 | Dataset Explorer | All | Paginated table, search/filter, CSV upload & download |
| 7 | Optimization Insights | All | Measured findings, audit flags, sensor correlations |
| 8 | Reports | All | Section filter, Export CSV & PDF |

---

## API Endpoints (Flask — port 5000)

```
GET  /api/health
GET  /api/overview
GET  /api/workload?vm_id=&start=&end=
GET  /api/power
GET  /api/telemetry?node_id=&granularity=daily|recent
GET  /api/forecasting?dataset=&model=&horizon=
GET  /api/insights
GET  /api/reports/summary?section=all|datasets|models|forecasting|telemetry
GET  /api/reports/export/csv?section=
GET  /api/reports/export/pdf?section=
GET  /api/datasets/<name>/summary?source=verified|uploaded
GET  /api/datasets/<name>/preview?page=&page_size=&search=&column=&source=
POST /api/datasets/<name>/upload   (multipart/form-data, field: file)
GET  /api/datasets/<name>/download?source=&search=&column=
```

---

## Scientific Disclaimers

> **This dashboard presents offline predictive analytics only.**
> It does not control physical cooling equipment, claim measured cooling electricity savings,
> or serve live sensor readings.

- M100 `total_power_avg` values are in dataset-native units (not independently calibrated watts).
- PM100 target field `node_power_mean` — exact aggregation semantics require verification.
- No counterfactual power data is available; PUE or cooling-energy comparisons are not shown.

---

## Verified Model Results

### Bitbrains (VM CPU Utilisation Forecasting)

| Model | MAE | RMSE | R2 |
|-------|-----|------|-----|
| Persistence | 0.2705 | 2.4777 | 0.9878 |
| Random Forest | 0.2773 | 2.4698 | 0.9879 |
| HistGradientBoosting | 0.3470 | 2.3213 | 0.9893 |
| XGBoost (best) | 0.2856 | 2.1853 | 0.9905 |

### PM100 (Job Power Target Prediction)

| Model | MAE (W) | RMSE (W) | R2 |
|-------|---------|---------|-----|
| Allocation-only XGBoost (best) | 278.75 | 1366.60 | 0.9548 |
| Scheduling-aware XGBoost | 306.73 | 1965.24 | 0.9064 |
| Historical Baseline | 353.27 | 2344.93 | 0.8668 |

### M100 Rolling-Window (Best per horizon)

| Horizon | Best model | MAE | RMSE |
|---------|-----------|-----|------|
| 15 min | Persistence | 3.5453 | — |
| 30 min | Rolling Mean 2 | — | 30.4300 |
| 60 min | Rolling Mean 4 | — | 34.8334 |

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| ModuleNotFoundError: flask | Run pip install flask flask-cors reportlab inside .venv |
| Cache not found on startup | Run python build_cache.py from backend/ |
| Blank page at port 5000 | Run npm run build in frontend/ first |
| CORS error in dev mode | Ensure Flask is running on port 5000 before starting Vite |
| Port 5000 already in use | Kill existing Python process or change PORT in app.py |
