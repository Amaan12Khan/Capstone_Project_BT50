"""
GREENPULSE â€“ Data Center Intelligence Platform (Flask Backend)
Serves verified experimental results, cached dataset queries, CSV upload/explorer,
and CSV/PDF report exports without auto-retraining expensive models on startup.
"""
from __future__ import annotations

import io
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from flask import Flask, Response, jsonify, request, send_from_directory
from flask_cors import CORS
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from build_cache import CACHE_DIR, DB_PATH, SUMMARY_JSON, build_cache

ROOT = Path(__file__).resolve().parent.parent
UPLOAD_DIR = ROOT / "backend" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
FRONTEND_DIST = ROOT / "frontend" / "dist"

app = Flask(
    __name__,
    static_folder=str(FRONTEND_DIST) if FRONTEND_DIST.exists() else None,
    static_url_path="/",
)
CORS(app)

# Uploaded custom CSVs per dataset tab (kept isolated from verified experiments)
UPLOADED_DATASETS: dict[str, dict] = {}


def _nan_to_none_hook(d):
    """json object_hook: replace any float NaN/Inf that survived as strings."""
    return {k: (None if isinstance(v, float) and (v != v or v == float('inf') or v == float('-inf')) else v)
            for k, v in d.items()}


def ensure_cache() -> dict:
    if not DB_PATH.exists() or not SUMMARY_JSON.exists():
        return build_cache()
    raw = SUMMARY_JSON.read_text(encoding="utf-8")
    return json.loads(raw)


SUMMARY = ensure_cache()


def get_db() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _sanitize(obj):
    """Recursively replace NaN/Inf floats with None so JSON stays valid."""
    if isinstance(obj, float):
        if obj != obj or obj == float("inf") or obj == float("-inf"):  # NaN or Â±Inf
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    # numpy scalar types
    try:
        import math
        f = float(obj)
        if math.isnan(f) or math.isinf(f):
            return None
        # keep int-like numpy types as int
        if hasattr(obj, "__index__"):
            return int(obj)
        return f
    except (TypeError, ValueError):
        pass
    return obj


def safe_jsonify(data):
    """jsonify after sanitizing NaN/Inf â†’ null."""
    cleaned = _sanitize(data)
    return Response(
        json.dumps(cleaned, allow_nan=False),
        status=200,
        mimetype="application/json",
    )


def get_table_for_dataset(name: str) -> tuple[str, list[str]]:
    mapping = {
        "bitbrains": ("bitbrains_telemetry", ["node_id", "timestamp", "cpu_usage", "memory_usage"]),
        "pm100": (
            "pm100_jobs",
            [
                "job_id",
                "job_state",
                "start_time",
                "run_time",
                "num_nodes_alloc",
                "num_cores_alloc",
                "num_gpus_alloc",
                "mem_alloc",
                "node_power_mean",
                "node_power_max",
                "node_power_count",
                "cpu_power_mean",
                "mem_power_mean",
            ],
        ),
        "m100": (
            "m100_recent_telemetry",
            [
                "node_id",
                "timestamp",
                "total_power_avg",
                "gpu_temp_avg",
                "ambient_avg",
                "fan_rpm_avg",
                "value",
            ],
        ),
    }
    if name not in mapping:
        raise KeyError(f"Unknown dataset '{name}'")
    return mapping[name]


@app.route("/api/health", methods=["GET"])
def health():
    return safe_jsonify(
        {
            "status": "ok",
            "platform": "GREENPULSE â€“ Data Center Intelligence Platform",
            "live_connection": False,
            "cache_generated_at": SUMMARY.get("generated_at"),
            "db_ready": DB_PATH.exists(),
        }
    )


@app.route("/api/overview", methods=["GET"])
def overview():
    return safe_jsonify(
        {
            "overview": SUMMARY["overview"],
            "datasets": SUMMARY["datasets"],
            "bitbrains_trend": SUMMARY["bitbrains"]["cluster_trend"][-120:],
            "bitbrains_models": SUMMARY["bitbrains"]["models"],
            "pm100_models": SUMMARY["pm100"]["models"],
            "m100_trend": SUMMARY["m100"]["cluster_daily_trend"][-120:],
            "m100_rolling": SUMMARY["m100"]["selected_rolling_metrics"],
        }
    )


@app.route("/api/workload", methods=["GET"])
def workload():
    vm = request.args.get("vm", "all")
    start_date = request.args.get("start_date", "").strip()
    end_date = request.args.get("end_date", "").strip()

    bb = SUMMARY["bitbrains"]
    conn = get_db()
    try:
        # 1. Utilization over time (CPU & Memory)
        where_clauses = []
        params: list = []
        if start_date:
            where_clauses.append("timestamp >= ?")
            params.append(start_date)
        if end_date:
            where_clauses.append("timestamp <= ?")
            params.append(end_date + " 23:59:59" if len(end_date) == 10 else end_date)

        if vm != "all":
            where_clauses.append("node_id = ?")
            params.append(vm)
            where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
            rows = conn.execute(
                f"SELECT timestamp, cpu_usage AS cpu_mean, memory_usage AS mem_mean "
                f"FROM bitbrains_telemetry {where_sql} ORDER BY timestamp",
                params,
            ).fetchall()
            series = [dict(r) for r in rows]
        else:
            where_sql = ("WHERE " + " AND ".join(where_clauses)) if where_clauses else ""
            rows = conn.execute(
                f"SELECT timestamp, ROUND(AVG(cpu_usage), 4) AS cpu_mean, "
                f"ROUND(AVG(memory_usage), 4) AS mem_mean, "
                f"ROUND(MAX(cpu_usage), 4) AS cpu_max "
                f"FROM bitbrains_telemetry {where_sql} GROUP BY timestamp ORDER BY timestamp",
                params,
            ).fetchall()
            series = [dict(r) for r in rows]

        # Downsample if huge
        if len(series) > 260:
            step = max(1, len(series) // 260)
            series = series[::step]

        # 2. Historical vs Predicted CPU (test split)
        pred_where = []
        pred_params: list = []
        if start_date:
            pred_where.append("timestamp >= ?")
            pred_params.append(start_date)
        if end_date:
            pred_where.append("timestamp <= ?")
            pred_params.append(end_date + " 23:59:59" if len(end_date) == 10 else end_date)

        if vm != "all":
            pred_where.append("node_id = ?")
            pred_params.append(vm)
            p_sql = ("WHERE " + " AND ".join(pred_where)) if pred_where else ""
            prows = conn.execute(
                f"SELECT timestamp, ROUND(actual_CPU, 4) AS actual, "
                f"ROUND(persistence_prediction, 4) AS persistence, "
                f"ROUND(random_forest_prediction, 4) AS random_forest, "
                f"ROUND(hist_gradient_boosting_prediction, 4) AS hist_gb, "
                f"ROUND(xgboost_prediction, 4) AS xgboost "
                f"FROM bitbrains_predictions {p_sql} ORDER BY timestamp",
                pred_params,
            ).fetchall()
        else:
            p_sql = ("WHERE " + " AND ".join(pred_where)) if pred_where else ""
            prows = conn.execute(
                f"SELECT timestamp, ROUND(AVG(actual_CPU), 4) AS actual, "
                f"ROUND(AVG(persistence_prediction), 4) AS persistence, "
                f"ROUND(AVG(random_forest_prediction), 4) AS random_forest, "
                f"ROUND(AVG(hist_gradient_boosting_prediction), 4) AS hist_gb, "
                f"ROUND(AVG(xgboost_prediction), 4) AS xgboost "
                f"FROM bitbrains_predictions {p_sql} GROUP BY timestamp ORDER BY timestamp",
                pred_params,
            ).fetchall()

        pred_series = [dict(r) for r in prows]
        if len(pred_series) > 240:
            step = max(1, len(pred_series) // 240)
            pred_series = pred_series[::step]
    finally:
        conn.close()

    return safe_jsonify(
        {
            "selected_vm": vm,
            "vms": bb["vms"],
            "date_min": bb["date_min"],
            "date_max": bb["date_max"],
            "test_start": bb["test_start"],
            "test_end": bb["test_end"],
            "utilization_series": series,
            "prediction_series": pred_series,
            "vm_comparison": bb["vm_summary"][:25],
            "models": bb["models"],
            "segments": bb["segments"],
            "mem_outliers_count": bb["mem_outliers_count"],
        }
    )


@app.route("/api/power", methods=["GET"])
def power():
    node_group = request.args.get("node_group", "all")
    pm = SUMMARY["pm100"]

    scatter = pm["scatter_sample"]
    if node_group != "all":
        conn = get_db()
        try:
            if node_group == "1 node":
                cond = "num_nodes_alloc = 1"
            elif node_group == "2-8 nodes":
                cond = "num_nodes_alloc BETWEEN 2 AND 8"
            elif node_group == "9-16 nodes":
                cond = "num_nodes_alloc BETWEEN 9 AND 16"
            elif node_group == "17-32 nodes":
                cond = "num_nodes_alloc BETWEEN 17 AND 32"
            elif node_group == "33-64 nodes":
                cond = "num_nodes_alloc BETWEEN 33 AND 64"
            else:
                cond = "num_nodes_alloc >= 65"
            rows = conn.execute(
                f"SELECT job_id, num_nodes_alloc, num_cores_alloc, num_gpus_alloc, "
                f"ROUND(actual_power_w, 2) AS actual_power_w, "
                f"ROUND(allocation_only_xgboost_prediction_w, 2) AS allocation_only_xgboost_prediction_w, "
                f"ROUND(scheduling_aware_xgboost_prediction_w, 2) AS scheduling_aware_xgboost_prediction_w, "
                f"ROUND(historical_configuration_baseline_prediction_w, 2) AS historical_configuration_baseline_prediction_w "
                f"FROM pm100_predictions WHERE {cond} ORDER BY actual_power_w"
            ).fetchall()
            filtered = [dict(r) for r in rows]
            if len(filtered) > 250:
                step = max(1, len(filtered) // 250)
                filtered = filtered[::step]
            scatter = filtered
        finally:
            conn.close()

    return safe_jsonify(
        {
            "total_jobs": pm["total_jobs"],
            "eligible_jobs": pm["eligible_jobs"],
            "training_jobs": pm["training_jobs"],
            "testing_jobs": pm["testing_jobs"],
            "experiment_summary": pm["experiment_summary"],
            "models": pm["models"],
            "node_group_errors": pm["node_group_errors"],
            "scatter_sample": scatter,
            "error_distribution": pm["error_distribution"],
            "allocation_analysis": pm["allocation_analysis"],
            "job_state_distribution": pm["job_state_distribution"],
            "target_note": (
                "node_power_mean is the prepared target field in pm100_job_features.csv. "
                "Its precise aggregation semantics (total job power vs per-node average) require verification."
            ),
        }
    )


@app.route("/api/telemetry", methods=["GET"])
def telemetry():
    node_id = request.args.get("node_id", "all")
    granularity = request.args.get("granularity", "daily")
    m100 = SUMMARY["m100"]

    conn = get_db()
    try:
        if granularity == "recent_15min":
            if node_id != "all":
                rows = conn.execute(
                    "SELECT timestamp AS time, ROUND(total_power_avg, 2) AS power_avg, "
                    "ROUND(gpu_temp_avg, 2) AS gpu_temp_avg, "
                    "ROUND(ambient_avg, 2) AS ambient_avg, "
                    "ROUND(fan_rpm_avg, 1) AS fan_rpm_avg "
                    "FROM m100_recent_telemetry WHERE node_id = ? ORDER BY timestamp",
                    (node_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT timestamp AS time, ROUND(AVG(total_power_avg), 2) AS power_avg, "
                    "ROUND(AVG(gpu_temp_avg), 2) AS gpu_temp_avg, "
                    "ROUND(AVG(ambient_avg), 2) AS ambient_avg, "
                    "ROUND(AVG(fan_rpm_avg), 1) AS fan_rpm_avg "
                    "FROM m100_recent_telemetry GROUP BY timestamp ORDER BY timestamp"
                ).fetchall()
            series = [dict(r) for r in rows]
            if len(series) > 280:
                step = max(1, len(series) // 280)
                series = series[::step]
        else:
            if node_id != "all":
                rows = conn.execute(
                    "SELECT day AS time, ROUND(power_avg, 2) AS power_avg, "
                    "ROUND(gpu_temp_avg, 2) AS gpu_temp_avg, "
                    "ROUND(ambient_avg, 2) AS ambient_avg, "
                    "ROUND(fan_rpm_avg, 1) AS fan_rpm_avg "
                    "FROM m100_daily_telemetry WHERE node_id = ? ORDER BY day",
                    (node_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT day AS time, ROUND(AVG(power_avg), 2) AS power_avg, "
                    "ROUND(AVG(gpu_temp_avg), 2) AS gpu_temp_avg, "
                    "ROUND(AVG(ambient_avg), 2) AS ambient_avg, "
                    "ROUND(AVG(fan_rpm_avg), 1) AS fan_rpm_avg "
                    "FROM m100_daily_telemetry GROUP BY day ORDER BY day"
                ).fetchall()
            series = [dict(r) for r in rows]
            if len(series) > 220:
                step = max(1, len(series) // 220)
                series = series[::step]
    finally:
        conn.close()

    return safe_jsonify(
        {
            "selected_node": node_id,
            "granularity": granularity,
            "nodes": m100["nodes"],
            "node_stats": m100["node_stats"],
            "series": series,
            "temporal_quality": m100["temporal_quality"],
            "sensor_correlations": m100["sensor_correlations"],
            "disclaimer": (
                "Temperature and fan readings are infrastructure telemetry indicators. "
                "They do not directly represent cooling electricity consumption."
            ),
            "power_unit_label": "dataset power units",
        }
    )


@app.route("/api/forecasting", methods=["GET"])
def forecasting():
    dataset = request.args.get("dataset", "m100")
    horizon = request.args.get("horizon", "15min")
    model = request.args.get("model", "Persistence")

    m100 = SUMMARY["m100"]
    bb = SUMMARY["bitbrains"]
    pm = SUMMARY["pm100"]

    conn = get_db()
    series = []
    error_hist = []
    metrics = {}
    unit_label = "dataset power units"

    try:
        if dataset == "m100":
            valid_models = [
                "Persistence",
                "Power_only",
                "Power_Temperature_Fan",
                "Rolling_Mean_2",
                "Rolling_Mean_4",
            ]
            if model not in valid_models:
                model = "Persistence"
            if horizon not in ["15min", "30min", "60min"]:
                horizon = "15min"

            rows = conn.execute(
                "SELECT timestamp, actual, predicted FROM m100_forecast_samples "
                "WHERE horizon = ? AND model = ? ORDER BY timestamp",
                (horizon, model),
            ).fetchall()
            series = [
                {
                    "label": r["timestamp"][:16].replace("T", " "),
                    "actual": r["actual"],
                    "predicted": r["predicted"],
                    "error": round(r["predicted"] - r["actual"], 3),
                }
                for r in rows
            ]
            error_hist = m100["error_histograms"].get(f"{horizon}|{model}", [])

            # Pick verified metrics from rolling_window or multi_horizon
            if model in ["Rolling_Mean_2", "Rolling_Mean_4"]:
                match = [
                    r
                    for r in m100["rolling_window_metrics"]
                    if r["horizon"] == horizon and r["method"] == model
                ]
                if match:
                    metrics = {
                        "MAE": match[0]["MAE"],
                        "RMSE": match[0]["RMSE"],
                        "R2": match[0]["R2"],
                        "samples": match[0]["samples"],
                        "source": "m100_rolling_window_optimization_v2 (test split)",
                    }
            elif model == "Persistence":
                # Surface both rolling-window selected test metrics & multi-horizon v2 persistence
                match_rw = [
                    r
                    for r in m100["selected_rolling_metrics"]
                    if r["horizon"] == horizon and r["method"] == "Persistence"
                ]
                if match_rw:
                    metrics = {
                        "MAE": match_rw[0]["MAE"],
                        "RMSE": match_rw[0]["RMSE"],
                        "R2": match_rw[0]["R2"],
                        "samples": match_rw[0]["samples"],
                        "source": "selected_test_metrics.csv (verified M100 rolling-window benchmark)",
                    }
            if not metrics:
                match_mh = [
                    r
                    for r in m100["multi_horizon_metrics"]
                    if r["horizon"] == horizon and r["experiment"] == model
                ]
                if match_mh:
                    metrics = {
                        "MAE": match_mh[0]["MAE"],
                        "RMSE": match_mh[0]["RMSE"],
                        "R2": match_mh[0]["R2"],
                        "samples": match_mh[0]["samples"],
                        "source": "pooled_multi_horizon_metrics.csv (M100 multi-horizon v2)",
                    }

        elif dataset == "bitbrains":
            unit_label = "CPU %"
            col_map = {
                "Persistence": "persistence_prediction",
                "Random Forest": "random_forest_prediction",
                "HistGradientBoosting": "hist_gradient_boosting_prediction",
                "XGBoost": "xgboost_prediction",
            }
            if model not in col_map:
                model = "XGBoost"
            pred_col = col_map[model]
            rows = conn.execute(
                f"SELECT timestamp, ROUND(AVG(actual_CPU), 4) AS actual, "
                f"ROUND(AVG({pred_col}), 4) AS predicted "
                f"FROM bitbrains_predictions GROUP BY timestamp ORDER BY timestamp"
            ).fetchall()
            all_rows = [dict(r) for r in rows]
            step = max(1, len(all_rows) // 200)
            series = [
                {
                    "label": r["timestamp"][:16],
                    "actual": r["actual"],
                    "predicted": r["predicted"],
                    "error": round(r["predicted"] - r["actual"], 4),
                }
                for r in all_rows[::step]
            ]
            # Error histogram from test_predictions
            err_df = pd.read_sql_query(
                f"SELECT ({pred_col} - actual_CPU) AS err FROM bitbrains_predictions", conn
            )
            bins = [-100, -10, -5, -2, -0.5, 0.5, 2, 5, 10, 100]
            lbls = ["<-10", "-10..-5", "-5..-2", "-2..-0.5", "-0.5..0.5", "0.5..2", "2..5", "5..10", ">10"]
            cnts = pd.cut(err_df["err"], bins=bins, labels=lbls).value_counts().reindex(lbls, fill_value=0)
            error_hist = [{"bin": l, "count": int(cnts[l])} for l in lbls]
            m_row = [r for r in bb["models"] if r["Model"] == model]
            if m_row:
                metrics = {
                    "MAE": m_row[0]["MAE"],
                    "RMSE": m_row[0]["RMSE"],
                    "R2": m_row[0]["R2"],
                    "samples": 37180,
                    "source": "benchmark_results.csv (15-min ahead Bitbrains test split)",
                }

        elif dataset == "pm100":
            unit_label = "Watts (node_power_mean)"
            col_map = {
                "Allocation-only XGBoost": "allocation_only_xgboost_prediction_w",
                "Scheduling-aware XGBoost": "scheduling_aware_xgboost_prediction_w",
                "Historical configuration baseline": "historical_configuration_baseline_prediction_w",
            }
            if model not in col_map:
                model = "Allocation-only XGBoost"
            pred_col = col_map[model]
            rows = conn.execute(
                f"SELECT job_id, ROUND(actual_power_w, 2) AS actual, "
                f"ROUND({pred_col}, 2) AS predicted "
                f"FROM pm100_predictions ORDER BY actual_power_w"
            ).fetchall()
            all_rows = [dict(r) for r in rows]
            step = max(1, len(all_rows) // 200)
            series = [
                {
                    "label": f"Job {r['job_id']}",
                    "actual": r["actual"],
                    "predicted": r["predicted"],
                    "error": round(r["predicted"] - r["actual"], 2),
                }
                for r in all_rows[::step]
            ]
            err_df = pd.read_sql_query(
                f"SELECT ({pred_col} - actual_power_w) AS err FROM pm100_predictions", conn
            )
            bins = [-50000, -1000, -500, -250, -50, 50, 250, 500, 1000, 50000]
            lbls = ["<-1000", "-1000..-500", "-500..-250", "-250..-50", "-50..50", "50..250", "250..500", "500..1000", ">1000"]
            cnts = pd.cut(err_df["err"], bins=bins, labels=lbls).value_counts().reindex(lbls, fill_value=0)
            error_hist = [{"bin": l, "count": int(cnts[l])} for l in lbls]
            m_row = [r for r in pm["models"] if r["Model"] == model]
            if m_row:
                metrics = {
                    "MAE": m_row[0]["MAE_W"],
                    "RMSE": m_row[0]["RMSE_W"],
                    "R2": m_row[0]["R2"],
                    "samples": pm["testing_jobs"],
                    "source": "power_model_comparison_v3/model_comparison_metrics.csv",
                }
    finally:
        conn.close()

    return safe_jsonify(
        {
            "dataset": dataset,
            "horizon": horizon,
            "model": model,
            "unit_label": unit_label,
            "metrics": metrics,
            "series": series,
            "error_distribution": error_hist,
            "tables": {
                "m100_selected_rolling": m100["selected_rolling_metrics"],
                "m100_rolling_all": m100["rolling_window_metrics"],
                "m100_multi_horizon": m100["multi_horizon_metrics"],
                "bitbrains": bb["models"],
                "pm100": pm["models"],
            },
        }
    )


@app.route("/api/datasets/<name>/summary", methods=["GET"])
def dataset_summary(name: str):
    source_mode = request.args.get("source", "verified")
    if source_mode == "uploaded" and name in UPLOADED_DATASETS:
        up = UPLOADED_DATASETS[name]
        return safe_jsonify(up["summary"])

    if name not in SUMMARY["datasets"]:
        return safe_jsonify({"error": f"Dataset '{name}' not found."}), 404

    table, cols = get_table_for_dataset(name)
    conn = get_db()
    try:
        pragma = conn.execute(f"PRAGMA table_info({table})").fetchall()
        schema = [{"column": r["name"], "dtype": r["type"] or "TEXT"} for r in pragma if r["name"] in cols]
        missing = {}
        for col in cols:
            cnt = conn.execute(f"SELECT COUNT(*) FROM {table} WHERE {col} IS NULL").fetchone()[0]
            missing[col] = int(cnt)
        total_rows = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
    finally:
        conn.close()

    meta = dict(SUMMARY["datasets"][name])
    col_list = meta.get("columns", [])
    total_meta_rows = int(meta.get("rows", total_rows))
    total_cols = len(col_list) if col_list else len(cols)
    mv_dict = meta.get("missing_values") or missing
    missing_total = int(sum(mv_dict.values()))
    total_cells = total_meta_rows * total_cols
    missing_pct = round(100.0 * missing_total / total_cells, 4) if total_cells > 0 else 0.0

    meta["dataset_label"] = meta.get("name", name)
    meta["total_rows"] = total_meta_rows
    meta["total_columns"] = total_cols
    meta["missing_values_total"] = missing_total
    meta["missing_pct"] = missing_pct
    meta["warnings"] = meta.get("quality_warnings", [])
    meta["source"] = "verified"
    meta["preview_table_rows"] = total_rows
    meta["schema"] = schema
    meta["column_missing_counts"] = missing
    meta["has_uploaded_override"] = name in UPLOADED_DATASETS
    return safe_jsonify(meta)


@app.route("/api/datasets/<name>/preview", methods=["GET"])
def dataset_preview(name: str):
    source_mode = request.args.get("source", "verified")
    search = request.args.get("search", "").strip()
    filter_col = request.args.get("column", "all").strip()
    page = max(1, int(request.args.get("page", 1)))
    page_size = min(100, max(10, int(request.args.get("page_size", 25))))

    if source_mode == "uploaded" and name in UPLOADED_DATASETS:
        df = UPLOADED_DATASETS[name]["df"]
        if search:
            if filter_col != "all" and filter_col in df.columns:
                mask = df[filter_col].astype(str).str.contains(search, case=False, na=False)
            else:
                mask = df.apply(lambda col: col.astype(str).str.contains(search, case=False, na=False)).any(axis=1)
            df = df[mask]
        total = int(len(df))
        offset = (page - 1) * page_size
        page_df = df.iloc[offset : offset + page_size].replace({np.nan: None})
        return safe_jsonify(
            {
                "dataset": name,
                "source": "uploaded",
                "columns": list(df.columns),
                "rows": page_df.to_dict(orient="records"),
                "total": total,
                "page": page,
                "page_size": page_size,
            }
        )

    if name not in ["bitbrains", "pm100", "m100"]:
        return safe_jsonify({"error": f"Unknown dataset '{name}'"}), 404

    table, cols = get_table_for_dataset(name)
    conn = get_db()
    try:
        where_sql = ""
        params: list = []
        if search:
            like = f"%{search}%"
            if filter_col != "all" and filter_col in cols:
                where_sql = f"WHERE CAST({filter_col} AS TEXT) LIKE ?"
                params = [like]
            else:
                conds = [f"CAST({c} AS TEXT) LIKE ?" for c in cols]
                where_sql = "WHERE " + " OR ".join(conds)
                params = [like] * len(cols)

        total = int(
            conn.execute(f"SELECT COUNT(*) FROM {table} {where_sql}", params).fetchone()[0]
        )
        offset = (page - 1) * page_size
        select_cols = ", ".join(cols)
        rows = conn.execute(
            f"SELECT {select_cols} FROM {table} {where_sql} LIMIT ? OFFSET ?",
            [*params, page_size, offset],
        ).fetchall()
        records = [dict(r) for r in rows]
    finally:
        conn.close()

    return safe_jsonify(
        {
            "dataset": name,
            "source": "verified",
            "columns": cols,
            "rows": records,
            "total": total,
            "page": page,
            "page_size": page_size,
        }
    )


@app.route("/api/datasets/<name>/upload", methods=["POST"])
def dataset_upload(name: str):
    if name not in ["bitbrains", "pm100", "m100"]:
        return safe_jsonify({"error": f"Unknown dataset tab '{name}'."}), 400
    if "file" not in request.files:
        return safe_jsonify({"error": "No file field provided in upload request."}), 400
    file = request.files["file"]
    if not file.filename:
        return safe_jsonify({"error": "Selected file has an empty filename."}), 400
    if not file.filename.lower().endswith(".csv"):
        return safe_jsonify({"error": "Invalid file type. Only .csv files are accepted."}), 400

    try:
        raw_bytes = file.read()
        if not raw_bytes.strip():
            return safe_jsonify({"error": "Uploaded CSV file is empty."}), 400
        df = pd.read_csv(io.BytesIO(raw_bytes))
    except Exception as exc:
        return safe_jsonify({"error": f"Failed to parse CSV: {exc}"}), 400

    if df.empty or len(df.columns) == 0:
        return safe_jsonify({"error": "CSV parsed successfully but contains zero rows or columns."}), 400

    save_path = UPLOAD_DIR / f"{name}_uploaded.csv"
    df.to_csv(save_path, index=False)

    missing_counts = {str(c): int(df[c].isna().sum()) for c in df.columns}
    missing_total = int(sum(missing_counts.values()))
    total_cells = int(len(df)) * int(len(df.columns))
    missing_pct = round(100.0 * missing_total / total_cells, 4) if total_cells > 0 else 0.0
    schema = [{"column": str(c), "dtype": str(df[c].dtype)} for c in df.columns]
    up_summary = {
        "name": f"{name.upper()} (Uploaded CSV)",
        "dataset_label": f"{name.upper()} (Uploaded CSV)",
        "source": "uploaded",
        "source_file": file.filename,
        "last_modified": datetime.now(timezone.utc).isoformat(),
        "rows": int(len(df)),
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "missing_values_total": missing_total,
        "missing_pct": missing_pct,
        "preview_table_rows": int(len(df)),
        "columns": [str(c) for c in df.columns],
        "schema": schema,
        "column_missing_counts": missing_counts,
        "warnings": [
            "User-uploaded CSV active in Dataset Explorer preview. Core benchmark metrics remain locked to verified experimental runs."
        ],
        "quality_warnings": [
            "User-uploaded CSV active in Dataset Explorer preview. Core benchmark metrics remain locked to verified experimental runs."
        ],
    }
    UPLOADED_DATASETS[name] = {"df": df, "summary": up_summary, "path": save_path}
    return safe_jsonify({"message": "CSV uploaded successfully.", "summary": up_summary})


@app.route("/api/datasets/<name>/download", methods=["GET"])
def dataset_download(name: str):
    source_mode = request.args.get("source", "verified")
    search = request.args.get("search", "").strip()
    filter_col = request.args.get("column", "all").strip()

    if source_mode == "uploaded" and name in UPLOADED_DATASETS:
        df = UPLOADED_DATASETS[name]["df"]
        if search:
            if filter_col != "all" and filter_col in df.columns:
                df = df[df[filter_col].astype(str).str.contains(search, case=False, na=False)]
            else:
                df = df[df.apply(lambda c: c.astype(str).str.contains(search, case=False, na=False)).any(axis=1)]
        csv_text = df.to_csv(index=False)
        return Response(
            csv_text,
            mimetype="text/csv",
            headers={"Content-Disposition": f"attachment; filename={name}_uploaded_processed.csv"},
        )

    if name not in ["bitbrains", "pm100", "m100"]:
        return safe_jsonify({"error": f"Unknown dataset '{name}'"}), 404

    table, cols = get_table_for_dataset(name)
    conn = get_db()
    try:
        where_sql = ""
        params: list = []
        if search:
            like = f"%{search}%"
            if filter_col != "all" and filter_col in cols:
                where_sql = f"WHERE CAST({filter_col} AS TEXT) LIKE ?"
                params = [like]
            else:
                where_sql = "WHERE " + " OR ".join([f"CAST({c} AS TEXT) LIKE ?" for c in cols])
                params = [like] * len(cols)
        select_cols = ", ".join(cols)
        df = pd.read_sql_query(
            f"SELECT {select_cols} FROM {table} {where_sql} LIMIT 25000",
            conn,
            params=params,
        )
    finally:
        conn.close()

    csv_text = df.to_csv(index=False)
    return Response(
        csv_text,
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename={name}_processed_export.csv"},
    )


@app.route("/api/insights", methods=["GET"])
def insights():
    bb_models = SUMMARY["bitbrains"]["models"]
    pm_models = SUMMARY["pm100"]["models"]
    m100_sel = SUMMARY["m100"]["selected_rolling_metrics"]
    m100_corr = SUMMARY["m100"]["sensor_correlations"]
    bb_vm_top = sorted(
        SUMMARY["bitbrains"]["vm_summary"],
        key=lambda x: float(x.get("cpu_mean", 0.0)),
        reverse=True,
    )[:5]

    measured = [
        {
            "id": "workload-xgb",
            "category": "Workload Forecasting (Bitbrains)",
            "badge": "Measured Result",
            "title": "XGBoost achieved the lowest RMSE (2.1853) and highest RÂ² (0.9905) on Bitbrains",
            "detail": (
                "Across 37,180 chronological test samples (100 VMs), XGBoost reduced RMSE from 2.4777 (Persistence) "
                "to 2.1853, while Persistence retained the lowest overall MAE (0.2705) due to low-utilization stability."
            ),
            "metric": "RMSE 2.1853 Â· RÂ² 0.9905",
        },
        {
            "id": "power-alloc-xgb",
            "category": "Power Prediction (PM100)",
            "badge": "Measured Result",
            "title": "Allocation-only XGBoost outperformed scheduling-aware and baseline models",
            "detail": (
                "On 26,331 chronological test jobs (from 131,654 eligible jobs), Allocation-only XGBoost achieved "
                "MAE 278.75 W, RMSE 1366.60 W, and RÂ² 0.9548 on node_power_mean, compared to 306.73 W / 0.9064 RÂ² "
                "for Scheduling-aware XGBoost and 353.27 W / 0.8668 RÂ² for the historical baseline."
            ),
            "metric": "MAE 278.75 W Â· RÂ² 0.9548",
        },
        {
            "id": "m100-persistence",
            "category": "Multi-Horizon Power Forecasting (M100)",
            "badge": "Measured Result",
            "title": "Persistence achieved the lowest MAE in the M100 rolling-window comparison",
            "detail": (
                "On 265k+ test samples across 16 rack nodes, Persistence achieved MAE 3.5453 (15 min), 4.7917 (30 min), "
                "and 5.8749 (60 min) in dataset power units, while Rolling Mean 2 (30 min RMSE 30.4300) and "
                "Rolling Mean 4 (60 min RMSE 34.8334) lowered RMSE at longer horizons."
            ),
            "metric": "15m MAE 3.5453 Â· 60m RMSE 34.8334",
        },
        {
            "id": "m100-telemetry-corr",
            "category": "Thermal & Fan Telemetry (M100)",
            "badge": "Measured Result",
            "title": "GPU core temperature changes strongly track power transitions, while fan readings reflect cooling response",
            "detail": (
                "Across 16 nodes, GPU core temperature levels show strong positive Pearson correlation with power "
                "(0.79-0.86), and 15-min temperature deltas correlate at 0.95-0.96. Missing telemetry (~8.0%-9.2%) "
                "and multi-day logging gaps require gap-aware windowing."
            ),
            "metric": "r = 0.79-0.86 (GPU Temp vs Power)",
        },
    ]

    opportunities = [
        {
            "id": "opp-high-load",
            "category": "Workload Spike Readiness",
            "badge": "Planning Recommendation",
            "title": "Target high-utilization VMs and Extreme (>=30% CPU) transition regimes",
            "detail": (
                "Top VMs exhibit concentrated mean/p95 CPU demand while Extreme workload segments drive the largest "
                "forecast RMSE (4.7852 for XGBoost vs 0.8083 in Low load). Investigating proactive VM placement "
                "and burst-aware capacity buffers may reduce thermal ramping."
            ),
        },
        {
            "id": "opp-pm100-scale",
            "category": "Large-Job Power Calibration",
            "badge": "Planning Recommendation",
            "title": "Investigate multi-node PM100 jobs (65-128 nodes) where error variance concentrates",
            "detail": (
                "While 1-node jobs (24,433 test jobs) achieve MAE 164.25 W, 65-128 node jobs (65 jobs) exhibit "
                "MAE 23,336.93 W under Allocation-only XGBoost. Verifying node_power_mean aggregation semantics "
                "and per-node normalization is recommended before scheduling deployment."
            ),
        },
        {
            "id": "opp-cooling-proxy",
            "category": "Cooling-Aware Monitoring Boundary",
            "badge": "Boundary & Audit Note",
            "title": "Pair predicted IT load with facility cooling meters in future deployment",
            "detail": (
                "Current models predict IT workload, node_power_mean, and rack power units, and observe GPU/ambient "
                "temperatures and fan RPMs. Because physical chiller/CRAC electricity is not metered in these datasets, "
                "measured cooling-energy savings are explicitly False (unavailable)."
            ),
        },
    ]

    return safe_jsonify(
        {
            "measured_findings": measured,
            "planning_opportunities": opportunities,
            "top_vms": bb_vm_top,
            "bitbrains_models": bb_models,
            "pm100_models": pm_models,
            "m100_selected": m100_sel,
            "sensor_correlations": m100_corr[:8],
            "audit_flags": {
                "measured_energy_savings_available": False,
                "measured_cooling_savings_available": False,
                "automated_cooling_control_enabled": False,
            },
        }
    )


@app.route("/api/reports/summary", methods=["GET"])
def reports_summary():
    return safe_jsonify(
        {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "datasets": SUMMARY["datasets"],
            "bitbrains_models": SUMMARY["bitbrains"]["models"],
            "pm100_models": SUMMARY["pm100"]["models"],
            "m100_selected_rolling": SUMMARY["m100"]["selected_rolling_metrics"],
            "m100_multi_horizon": SUMMARY["m100"]["multi_horizon_metrics"],
            "m100_node_stats": SUMMARY["m100"]["node_stats"],
            "m100_temporal_quality": SUMMARY["m100"]["temporal_quality"],
        }
    )


@app.route("/api/reports/export/csv", methods=["GET"])
def export_report_csv():
    section = request.args.get("section", "all")
    buf = io.StringIO()

    if section in ("all", "datasets"):
        buf.write("=== DATASET SUMMARY ===\n")
        ds_rows = []
        for k, v in SUMMARY["datasets"].items():
            ds_rows.append(
                {
                    "Dataset": v["name"],
                    "Source": v["source_file"],
                    "Rows": v["rows"],
                    "Columns": len(v["columns"]),
                    "Last_Modified": v["last_modified"],
                    "Warnings": " | ".join(v.get("quality_warnings", [])),
                }
            )
        pd.DataFrame(ds_rows).to_csv(buf, index=False)
        buf.write("\n")

    if section in ("all", "models"):
        buf.write("=== BITBRAINS WORKLOAD MODEL PERFORMANCE ===\n")
        pd.DataFrame(SUMMARY["bitbrains"]["models"]).to_csv(buf, index=False)
        buf.write("\n=== PM100 POWER PREDICTION MODEL PERFORMANCE (node_power_mean) ===\n")
        pd.DataFrame(SUMMARY["pm100"]["models"]).to_csv(buf, index=False)
        buf.write("\n")

    if section in ("all", "forecasting"):
        buf.write("=== M100 SELECTED ROLLING-WINDOW FORECASTING (dataset power units) ===\n")
        pd.DataFrame(SUMMARY["m100"]["selected_rolling_metrics"]).to_csv(buf, index=False)
        buf.write("\n=== M100 MULTI-HORIZON SENSOR ABLATION (dataset power units) ===\n")
        pd.DataFrame(SUMMARY["m100"]["multi_horizon_metrics"]).to_csv(buf, index=False)
        buf.write("\n")

    if section in ("all", "telemetry"):
        buf.write("=== M100 16-NODE TELEMETRY ANALYSIS ===\n")
        pd.DataFrame(SUMMARY["m100"]["node_stats"]).to_csv(buf, index=False)
        buf.write("\n")

    return Response(
        buf.getvalue(),
        mimetype="text/csv",
        headers={"Content-Disposition": f"attachment; filename=greenpulse_{section}_report.csv"},
    )


@app.route("/api/reports/export/pdf", methods=["GET"])
def export_report_pdf():
    section = request.args.get("section", "all")
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=letter, topMargin=0.6 * inch, bottomMargin=0.6 * inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "GPTitle", parent=styles["Title"], fontSize=18, textColor=colors.HexColor("#0F172A"), spaceAfter=6
    )
    h2_style = ParagraphStyle(
        "GPH2", parent=styles["Heading2"], fontSize=12, textColor=colors.HexColor("#0F766E"), spaceBefore=12, spaceAfter=6
    )
    note_style = ParagraphStyle(
        "GPNote", parent=styles["BodyText"], fontSize=8.5, textColor=colors.HexColor("#475569"), spaceAfter=8
    )

    elements = [
        Paragraph("GREENPULSE â€“ Data Center Intelligence Platform", title_style),
        Paragraph(
            f"Capstone Predictive Analytics Report ({section.upper()}) Â· Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
            note_style,
        ),
        Paragraph(
            "Scope Note: Offline predictive analytics evaluation only. Temperature and fan readings are telemetry indicators; "
            "no live cooling equipment control or measured cooling-energy savings are claimed.",
            note_style,
        ),
        Spacer(1, 6),
    ]

    def make_table(data_rows: list[list[str]]):
        t = Table(data_rows, repeatRows=1)
        t.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#0F172A")),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTSIZE", (0, 0), (-1, -1), 8),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#CBD5E1")),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F8FAFC")]),
                    ("PADDING", (0, 0), (-1, -1), 4),
                ]
            )
        )
        return t

    if section in ("all", "datasets"):
        elements.append(Paragraph("1. Dataset Summary", h2_style))
        rows = [["Dataset", "Rows", "Entities / Scope", "Source"]]
        for k, v in SUMMARY["datasets"].items():
            ent = f"{v.get('vm_count', '')} VMs" if k == "bitbrains" else ("131,654 Eligible Jobs" if k == "pm100" else f"{v.get('node_count', 16)} Rack Nodes")
            rows.append([v["name"], f"{v['rows']:,}", ent, v["source_file"]])
        elements.append(make_table(rows))

    if section in ("all", "models"):
        elements.append(Paragraph("2. Model Performance Summary", h2_style))
        bb_rows = [["Bitbrains Model", "MAE", "RMSE", "RÂ²", "High-Load RMSE"]]
        for m in SUMMARY["bitbrains"]["models"]:
            bb_rows.append([m["Model"], f"{m['MAE']:.4f}", f"{m['RMSE']:.4f}", f"{m['R2']:.4f}", f"{m['High_load_RMSE']:.4f}"])
        elements.append(make_table(bb_rows))
        elements.append(Spacer(1, 8))

        pm_rows = [["PM100 Model (node_power_mean)", "MAE (W)", "RMSE (W)", "RÂ²"]]
        for m in SUMMARY["pm100"]["models"]:
            pm_rows.append([m["Model"], f"{m['MAE_W']:.2f}", f"{m['RMSE_W']:.2f}", f"{m['R2']:.4f}"])
        elements.append(make_table(pm_rows))

    if section in ("all", "forecasting"):
        elements.append(Paragraph("3. M100 Forecasting Comparison (dataset power units)", h2_style))
        fc_rows = [["Horizon", "Method", "MAE", "RMSE", "RÂ²", "Samples"]]
        for m in SUMMARY["m100"]["selected_rolling_metrics"]:
            fc_rows.append([m["horizon"], m["method"], f"{m['MAE']:.4f}", f"{m['RMSE']:.4f}", f"{m['R2']:.4f}", f"{m['samples']:,}"])
        elements.append(make_table(fc_rows))

    if section in ("all", "telemetry"):
        elements.append(Paragraph("4. M100 16-Node Infrastructure Telemetry Summary", h2_style))
        t_rows = [["Node", "Rows", "Power Mean", "GPU Temp (Â°C)", "Ambient (Â°C)", "Fan Mean (RPM)"]]
        for n in SUMMARY["m100"]["node_stats"]:
            t_rows.append([f"Node {n['node_id']}", f"{n['rows']:,}", f"{n['power_mean']:.1f}", f"{n['gpu_temp_mean']:.2f}", f"{n['ambient_mean']:.2f}", f"{n['fan_rpm_mean']:.0f}"])
        elements.append(make_table(t_rows))

    doc.build(elements)
    return Response(
        buf.getvalue(),
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=greenpulse_{section}_report.pdf"},
    )


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def serve_frontend(path: str):
    if FRONTEND_DIST.exists():
        target = FRONTEND_DIST / path
        if path and target.exists() and target.is_file():
            return send_from_directory(FRONTEND_DIST, path)
        return send_from_directory(FRONTEND_DIST, "index.html")
    return safe_jsonify({"message": "GREENPULSE Flask API running. Build frontend or run Vite dev server."})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)

