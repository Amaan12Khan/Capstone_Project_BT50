"""
Pre-builds SQLite tables and aggregated JSON summaries from the verified
Bitbrains, PM100, and M100 datasets and experimental report files.
Runs once (or when cache is missing) so the Flask API responds in milliseconds
without training models or scanning huge CSVs on every request.
"""
from __future__ import annotations

import glob
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
REPORTS_DIR = ROOT / "reports"
PAPER_DIR = ROOT / "paper_results"
CACHE_DIR = ROOT / "backend" / "cache"
DB_PATH = CACHE_DIR / "greenpulse.db"
SUMMARY_JSON = CACHE_DIR / "dashboard_summary.json"


def build_cache() -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if DB_PATH.exists():
        DB_PATH.unlink()

    conn = sqlite3.connect(DB_PATH)
    summary: dict = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "datasets": {},
        "overview": {},
        "bitbrains": {},
        "pm100": {},
        "m100": {},
        "insights": [],
    }

    # ------------------------------------------------------------------
    # 1. BITBRAINS
    # ------------------------------------------------------------------
    print("[1/4] Processing Bitbrains dataset & benchmark results...")
    bb_path = DATA_DIR / "cleaned_workload.csv"
    bb_df = pd.read_csv(bb_path)
    bb_df["Timestamp_dt"] = pd.to_datetime(bb_df["Timestamp"], errors="coerce")
    bb_df_clean = bb_df.rename(
        columns={
            "Node-ID": "node_id",
            "Timestamp": "timestamp",
            "CPU usage [%]": "cpu_usage",
            "Memory usage [%]": "memory_usage",
        }
    )[["node_id", "timestamp", "cpu_usage", "memory_usage"]]
    bb_df_clean.to_sql("bitbrains_telemetry", conn, index=False, if_exists="replace")
    conn.execute(
        "CREATE INDEX idx_bb_node_ts ON bitbrains_telemetry(node_id, timestamp)"
    )

    # Bitbrains predictions
    pred_path = REPORTS_DIR / "test_predictions.csv"
    bb_pred = pd.read_csv(pred_path).rename(
        columns={"Node-ID": "node_id", "Timestamp": "timestamp"}
    )
    bb_pred.to_sql("bitbrains_predictions", conn, index=False, if_exists="replace")
    conn.execute(
        "CREATE INDEX idx_bb_pred_node_ts ON bitbrains_predictions(node_id, timestamp)"
    )

    # Aggregate cluster-wide Bitbrains trend (by timestamp)
    bb_trend_df = (
        bb_df_clean.groupby("timestamp", as_index=False)
        .agg(
            cpu_mean=("cpu_usage", "mean"),
            cpu_max=("cpu_usage", "max"),
            mem_mean=("memory_usage", "mean"),
            mem_max=("memory_usage", "max"),
            active_vms=("node_id", "count"),
        )
        .sort_values("timestamp")
    )
    # Downsample cluster trend to ~240 points for crisp Overview/Workload charts
    step = max(1, len(bb_trend_df) // 240)
    bb_trend_sampled = bb_trend_df.iloc[::step].round(4).to_dict(orient="records")

    # Per-VM summary
    vm_summary_df = (
        bb_df_clean.groupby("node_id", as_index=False)
        .agg(
            records=("cpu_usage", "count"),
            cpu_mean=("cpu_usage", "mean"),
            cpu_max=("cpu_usage", "max"),
            cpu_p95=("cpu_usage", lambda s: float(np.percentile(s.dropna(), 95))),
            mem_mean=("memory_usage", "mean"),
            mem_max=("memory_usage", "max"),
        )
        .sort_values("cpu_mean", ascending=False)
    )
    vm_list = sorted(bb_df_clean["node_id"].unique().tolist(), key=lambda x: (len(x), x))

    # Benchmark metrics
    bb_bench = pd.read_csv(REPORTS_DIR / "benchmark_results.csv").round(4).to_dict(orient="records")
    bb_segments = pd.read_csv(REPORTS_DIR / "workload_segment_results.csv").round(4).to_dict(orient="records")

    bb_mem_outliers = int((~bb_df_clean["memory_usage"].between(0, 100)).sum())
    summary["datasets"]["bitbrains"] = {
        "name": "Bitbrains",
        "source_file": "data/cleaned_workload.csv",
        "last_modified": datetime.fromtimestamp(bb_path.stat().st_mtime, tz=timezone.utc).isoformat(),
        "rows": int(len(bb_df_clean)),
        "columns": ["Node-ID", "Timestamp", "CPU usage [%]", "Memory usage [%]"],
        "vm_count": int(len(vm_list)),
        "start_time": str(bb_df_clean["timestamp"].min()),
        "end_time": str(bb_df_clean["timestamp"].max()),
        "missing_values": {col: int(bb_df_clean[col].isna().sum()) for col in bb_df_clean.columns},
        "quality_warnings": [
            f"{bb_mem_outliers} Memory usage [%] records fall outside 0-100% (preserved without silent clipping per benchmark_models.py)."
            if bb_mem_outliers > 0
            else "No range anomalies detected in CPU/Memory usage."
        ],
    }
    summary["bitbrains"] = {
        "vms": vm_list,
        "date_min": str(bb_df_clean["timestamp"].min()),
        "date_max": str(bb_df_clean["timestamp"].max()),
        "test_start": str(bb_pred["timestamp"].min()),
        "test_end": str(bb_pred["timestamp"].max()),
        "cluster_trend": bb_trend_sampled,
        "vm_summary": vm_summary_df.round(4).to_dict(orient="records"),
        "models": bb_bench,
        "segments": bb_segments,
        "mem_outliers_count": bb_mem_outliers,
    }

    # ------------------------------------------------------------------
    # 2. PM100
    # ------------------------------------------------------------------
    print("[2/4] Processing PM100 dataset & V3 power models...")
    pm_feat_path = DATA_DIR / "pm100" / "pm100_job_features.csv"
    pm_df = pd.read_csv(pm_feat_path)
    pm_df.to_sql("pm100_jobs", conn, index=False, if_exists="replace")
    conn.execute("CREATE INDEX idx_pm_job_id ON pm100_jobs(job_id)")
    conn.execute("CREATE INDEX idx_pm_nodes ON pm100_jobs(num_nodes_alloc)")

    pm_exp_summary = json.loads((REPORTS_DIR / "power_model_comparison_v3" / "experiment_summary.json").read_text())
    pm_metrics = pd.read_csv(REPORTS_DIR / "power_model_comparison_v3" / "model_comparison_metrics.csv").round(4).to_dict(orient="records")
    pm_node_groups = pd.read_csv(REPORTS_DIR / "power_model_comparison_v3" / "node_group_error_analysis.csv").round(4).to_dict(orient="records")

    pm_heldout_path = REPORTS_DIR / "power_model_comparison_v3" / "heldout_predictions.csv"
    pm_heldout = pd.read_csv(pm_heldout_path)
    pm_heldout.to_sql("pm100_predictions", conn, index=False, if_exists="replace")
    conn.execute("CREATE INDEX idx_pm_pred_nodes ON pm100_predictions(num_nodes_alloc)")

    # Sample actual vs predicted for chart (stratified sample of 300 points ordered by actual_power_w)
    pm_sorted = pm_heldout.sort_values("actual_power_w").reset_index(drop=True)
    pm_step = max(1, len(pm_sorted) // 250)
    pm_scatter_sample = (
        pm_sorted.iloc[::pm_step][
            [
                "job_id",
                "num_nodes_alloc",
                "num_cores_alloc",
                "num_gpus_alloc",
                "actual_power_w",
                "allocation_only_xgboost_prediction_w",
                "scheduling_aware_xgboost_prediction_w",
                "historical_configuration_baseline_prediction_w",
            ]
        ]
        .round(2)
        .to_dict(orient="records")
    )

    # Error distribution histogram (signed error: predicted - actual)
    err_bins = [-10000, -1000, -500, -250, -100, -25, 25, 100, 250, 500, 1000, 10000]
    err_labels = [
        "<-1000", "-1000..-500", "-500..-250", "-250..-100", "-100..-25",
        "-25..25", "25..100", "100..250", "250..500", "500..1000", ">1000",
    ]
    e_alloc = pm_heldout["allocation_only_xgboost_prediction_w"] - pm_heldout["actual_power_w"]
    e_sched = pm_heldout["scheduling_aware_xgboost_prediction_w"] - pm_heldout["actual_power_w"]
    e_hist = pm_heldout["historical_configuration_baseline_prediction_w"] - pm_heldout["actual_power_w"]
    c_alloc = pd.cut(e_alloc, bins=err_bins, labels=err_labels).value_counts().reindex(err_labels, fill_value=0)
    c_sched = pd.cut(e_sched, bins=err_bins, labels=err_labels).value_counts().reindex(err_labels, fill_value=0)
    c_hist = pd.cut(e_hist, bins=err_bins, labels=err_labels).value_counts().reindex(err_labels, fill_value=0)
    pm_error_dist = [
        {
            "bin": lbl,
            "allocation_only": int(c_alloc[lbl]),
            "scheduling_aware": int(c_sched[lbl]),
            "historical_baseline": int(c_hist[lbl]),
        }
        for lbl in err_labels
    ]

    # Allocation resource analysis across all 231,238 jobs
    def node_bucket(n):
        if n <= 1:
            return "1 node"
        if n <= 8:
            return "2-8 nodes"
        if n <= 16:
            return "9-16 nodes"
        if n <= 32:
            return "17-32 nodes"
        if n <= 64:
            return "33-64 nodes"
        return "65+ nodes"

    pm_df["node_group"] = pm_df["num_nodes_alloc"].apply(node_bucket)
    alloc_order = ["1 node", "2-8 nodes", "9-16 nodes", "17-32 nodes", "33-64 nodes", "65+ nodes"]
    alloc_summary = (
        pm_df.groupby("node_group", as_index=False)
        .agg(
            job_count=("job_id", "count"),
            mean_power=("node_power_mean", "mean"),
            median_power=("node_power_mean", "median"),
            mean_cores=("num_cores_alloc", "mean"),
            mean_gpus=("num_gpus_alloc", "mean"),
            mean_mem=("mem_alloc", "mean"),
        )
    )
    alloc_summary["order"] = alloc_summary["node_group"].apply(lambda g: alloc_order.index(g))
    alloc_summary = alloc_summary.sort_values("order").drop(columns=["order"]).round(2).to_dict(orient="records")

    job_state_dist = (
        pm_df["job_state"].fillna("UNKNOWN").value_counts().reset_index()
    )
    job_state_dist.columns = ["state", "count"]

    pm_missing_power = int(pm_df["node_power_mean"].isna().sum())
    summary["datasets"]["pm100"] = {
        "name": "PM100",
        "source_file": "data/pm100/pm100_job_features.csv",
        "last_modified": datetime.fromtimestamp(pm_feat_path.stat().st_mtime, tz=timezone.utc).isoformat(),
        "rows": int(len(pm_df)),
        "columns": list(pm_df.columns[:-1]),
        "missing_values": {col: int(pm_df[col].isna().sum()) for col in pm_df.columns[:-1]},
        "quality_warnings": [
            f"Prepared target field is node_power_mean ({pm_missing_power:,} missing in raw 231,238 jobs; 131,654 energy-eligible jobs used in V3 modeling). Precise aggregation semantics require verification.",
        ],
    }
    summary["pm100"] = {
        "experiment_summary": pm_exp_summary,
        "total_jobs": int(len(pm_df)),
        "eligible_jobs": int(pm_exp_summary["total_eligible_jobs"]),
        "training_jobs": int(pm_exp_summary["training_jobs"]),
        "testing_jobs": int(pm_exp_summary["testing_jobs"]),
        "models": pm_metrics,
        "node_group_errors": pm_node_groups,
        "scatter_sample": pm_scatter_sample,
        "error_distribution": pm_error_dist,
        "allocation_analysis": alloc_summary,
        "job_state_distribution": job_state_dist.to_dict(orient="records"),
    }

    # ------------------------------------------------------------------
    # 3. M100 EXADATA TELEMETRY
    # ------------------------------------------------------------------
    print("[3/4] Processing M100 rack_0 16-node telemetry...")
    m100_files = sorted(glob.glob(str(DATA_DIR / "m100_sample" / "rack_0" / "*.parquet")), key=lambda p: int(Path(p).stem))
    req_cols = [
        "timestamp",
        "total_power_avg",
        "ambient_avg",
        "gpu0_core_temp_avg",
        "gpu1_core_temp_avg",
        "gpu3_core_temp_avg",
        "gpu4_core_temp_avg",
        "fan0_0_avg",
        "fan1_0_avg",
        "fan2_0_avg",
        "fan3_0_avg",
        "value",
    ]
    node_stats = []
    m100_daily_frames = []
    m100_recent_frames = []
    total_m100_rows = 0
    latest_m100_mtime = 0.0

    for fp in m100_files:
        p = Path(fp)
        node_id = p.stem
        latest_m100_mtime = max(latest_m100_mtime, p.stat().st_mtime)
        df_n = pd.read_parquet(p, columns=req_cols)
        total_m100_rows += len(df_n)
        df_n["timestamp"] = pd.to_datetime(df_n["timestamp"], utc=True, errors="coerce")
        df_n["gpu_temp_avg"] = df_n[
            ["gpu0_core_temp_avg", "gpu1_core_temp_avg", "gpu3_core_temp_avg", "gpu4_core_temp_avg"]
        ].mean(axis=1)
        df_n["fan_rpm_avg"] = df_n[
            ["fan0_0_avg", "fan1_0_avg", "fan2_0_avg", "fan3_0_avg"]
        ].mean(axis=1)
        df_n["node_id"] = node_id

        node_stats.append(
            {
                "node_id": node_id,
                "rows": int(len(df_n)),
                "power_mean": round(float(df_n["total_power_avg"].mean()), 2),
                "power_max": round(float(df_n["total_power_avg"].max()), 2),
                "gpu_temp_mean": round(float(df_n["gpu_temp_avg"].mean()), 2),
                "gpu_temp_max": round(float(df_n["gpu_temp_avg"].max()), 2),
                "ambient_mean": round(float(df_n["ambient_avg"].mean()), 2),
                "fan_rpm_mean": round(float(df_n["fan_rpm_avg"].mean()), 1),
                "missing_power_pct": round(float(df_n["total_power_avg"].isna().mean() * 100), 2),
                "missing_temp_pct": round(float(df_n["gpu_temp_avg"].isna().mean() * 100), 2),
                "missing_fan_pct": round(float(df_n["fan_rpm_avg"].isna().mean() * 100), 2),
            }
        )

        # Daily aggregation per node for multi-year trend
        df_n["day"] = df_n["timestamp"].dt.strftime("%Y-%m-%d")
        daily = (
            df_n.groupby(["node_id", "day"], as_index=False)
            .agg(
                power_avg=("total_power_avg", "mean"),
                gpu_temp_avg=("gpu_temp_avg", "mean"),
                ambient_avg=("ambient_avg", "mean"),
                fan_rpm_avg=("fan_rpm_avg", "mean"),
            )
        )
        m100_daily_frames.append(daily)

        # Store last 14 days of raw 15-min telemetry per node for fine-grained Dataset Explorer & Telemetry view
        cutoff_recent = df_n["timestamp"].max() - pd.Timedelta(days=14)
        rec = df_n[df_n["timestamp"] >= cutoff_recent][
            ["node_id", "timestamp", "total_power_avg", "gpu_temp_avg", "ambient_avg", "fan_rpm_avg", "value"]
        ].copy()
        rec["timestamp"] = rec["timestamp"].dt.strftime("%Y-%m-%d %H:%M:%S+00:00")
        m100_recent_frames.append(rec)

    m100_daily_all = pd.concat(m100_daily_frames, ignore_index=True)
    m100_daily_all.to_sql("m100_daily_telemetry", conn, index=False, if_exists="replace")
    conn.execute("CREATE INDEX idx_m100_daily ON m100_daily_telemetry(node_id, day)")

    m100_recent_all = pd.concat(m100_recent_frames, ignore_index=True)
    m100_recent_all.to_sql("m100_recent_telemetry", conn, index=False, if_exists="replace")
    conn.execute("CREATE INDEX idx_m100_recent ON m100_recent_telemetry(node_id, timestamp)")

    # Cluster-wide daily trend (sampled to ~220 points)
    m100_cluster_daily = (
        m100_daily_all.groupby("day", as_index=False)
        .agg(
            power_avg=("power_avg", "mean"),
            gpu_temp_avg=("gpu_temp_avg", "mean"),
            ambient_avg=("ambient_avg", "mean"),
            fan_rpm_avg=("fan_rpm_avg", "mean"),
        )
        .sort_values("day")
    )
    m_step = max(1, len(m100_cluster_daily) // 220)
    m100_cluster_trend = m100_cluster_daily.iloc[::m_step].round(2).to_dict(orient="records")

    temporal_quality = pd.read_csv(REPORTS_DIR / "m100_temporal_quality" / "temporal_quality.csv").round(4).to_dict(orient="records")
    sensor_corr = pd.read_csv(REPORTS_DIR / "m100_power_temporal_v1" / "sensor_correlation_summary.csv").round(4).to_dict(orient="records")

    summary["datasets"]["m100"] = {
        "name": "M100 ExaData",
        "source_file": "data/m100_sample/rack_0/*.parquet (16 nodes)",
        "last_modified": datetime.fromtimestamp(latest_m100_mtime, tz=timezone.utc).isoformat(),
        "rows": int(total_m100_rows),
        "recent_sample_rows": int(len(m100_recent_all)),
        "columns": ["node_id", "timestamp", "total_power_avg", "gpu_temp_avg", "ambient_avg", "fan_rpm_avg", "value"],
        "node_count": len(m100_files),
        "sampling_interval": "15 minutes",
        "missing_values": {
            "total_power_avg_pct": round(float(np.mean([n["missing_power_pct"] for n in node_stats])), 2),
            "gpu_temp_avg_pct": round(float(np.mean([n["missing_temp_pct"] for n in node_stats])), 2),
            "fan_rpm_avg_pct": round(float(np.mean([n["missing_fan_pct"] for n in node_stats])), 2),
        },
        "quality_warnings": [
            "~8.0%-9.2% missing telemetry across 15-min intervals; multi-day logging gaps exist (largest gap 681.25h-1,663.25h across nodes).",
            "M100 power metric is reported in dataset power units until physical unit calibration is confirmed.",
            "Temperature and fan readings are infrastructure telemetry indicators; they do not directly represent cooling electricity consumption.",
        ],
    }
    summary["m100"] = {
        "nodes": [n["node_id"] for n in node_stats],
        "node_stats": node_stats,
        "cluster_daily_trend": m100_cluster_trend,
        "temporal_quality": temporal_quality,
        "sensor_correlations": sensor_corr,
    }

    # ------------------------------------------------------------------
    # 4. M100 MULTI-HORIZON & ROLLING-WINDOW FORECASTING RESULTS
    # ------------------------------------------------------------------
    print("[4/4] Processing M100 forecasting metrics & prediction samples...")
    rw_metrics = pd.read_csv(REPORTS_DIR / "m100_rolling_window_optimization_v2" / "all_test_candidate_metrics.csv")
    rw_selected = pd.read_csv(PAPER_DIR / "selected_test_metrics.csv")
    mh_metrics = pd.read_csv(PAPER_DIR / "pooled_multi_horizon_metrics.csv")
    mh_node_metrics = pd.read_csv(REPORTS_DIR / "m100_multi_horizon_v2" / "node_multi_horizon_metrics.csv")

    # Build unified M100 forecast sample table (node 10 & pooled samples for 15/30/60 min)
    mh_pred_path = REPORTS_DIR / "m100_multi_horizon_v2" / "test_predictions.csv"
    rw_pred_path = REPORTS_DIR / "m100_rolling_window_optimization_v2" / "all_predictions.csv"

    # Extract node 10 test window (~300 evenly spaced points per horizon/model) + error histograms
    mh_samples = []
    mh_err_hist = {}
    err_bins_m = [-500, -100, -50, -25, -10, -2, 2, 10, 25, 50, 100, 500]
    err_labels_m = ["<-100", "-100..-50", "-50..-25", "-25..-10", "-10..-2", "-2..2", "2..10", "10..25", "25..50", "50..100", ">100"]

    mh_chunks = pd.read_csv(mh_pred_path, chunksize=250000)
    mh_acc_err = {}
    mh_node10_parts = []
    for chunk in mh_chunks:
        chunk["err"] = chunk["prediction"] - chunk["actual"]
        for (hz, exp), grp in chunk.groupby(["horizon", "experiment"]):
            counts = pd.cut(grp["err"], bins=err_bins_m, labels=err_labels_m).value_counts().reindex(err_labels_m, fill_value=0)
            key = f"{hz}|{exp}"
            if key not in mh_acc_err:
                mh_acc_err[key] = counts.astype(int)
            else:
                mh_acc_err[key] += counts.astype(int)
        n10 = chunk[chunk["node_id"].astype(str) == "10"]
        if not n10.empty:
            mh_node10_parts.append(n10)

    mh_node10 = pd.concat(mh_node10_parts, ignore_index=True)
    for (hz, exp), grp in mh_node10.groupby(["horizon", "experiment"]):
        grp_s = grp.sort_values("target_time")
        # Take a rich recent window of 240 points where power fluctuates nicely (around index len//2)
        mid = len(grp_s) // 2
        win = grp_s.iloc[max(0, mid - 120):min(len(grp_s), mid + 120)]
        for _, r in win.iterrows():
            mh_samples.append(
                {
                    "horizon": hz,
                    "model": exp,
                    "timestamp": r["target_time"],
                    "actual": round(float(r["actual"]), 2),
                    "predicted": round(float(r["prediction"]), 2),
                }
            )

    for key, counts in mh_acc_err.items():
        hz, exp = key.split("|")
        mh_err_hist[key] = [{"bin": lbl, "count": int(counts[lbl])} for lbl in err_labels_m]

    # Also extract Rolling_Mean_2 and Rolling_Mean_4 from all_predictions.csv (test period only)
    rw_chunks = pd.read_csv(
        rw_pred_path,
        usecols=["node_id", "target_timestamp", "horizon", "actual", "Persistence", "Rolling_Mean_2", "Rolling_Mean_4", "period"],
        chunksize=300000,
    )
    rw_acc_err = {}
    rw_node10_parts = []
    for chunk in rw_chunks:
        tchunk = chunk[chunk["period"] == "test"]
        if tchunk.empty:
            continue
        for hz, grp in tchunk.groupby("horizon"):
            for mcol in ["Rolling_Mean_2", "Rolling_Mean_4"]:
                err = grp[mcol] - grp["actual"]
                counts = pd.cut(err, bins=err_bins_m, labels=err_labels_m).value_counts().reindex(err_labels_m, fill_value=0)
                key = f"{hz}|{mcol}"
                if key not in rw_acc_err:
                    rw_acc_err[key] = counts.astype(int)
                else:
                    rw_acc_err[key] += counts.astype(int)
        n10 = tchunk[tchunk["node_id"].astype(str) == "10"]
        if not n10.empty:
            rw_node10_parts.append(n10)

    rw_node10 = pd.concat(rw_node10_parts, ignore_index=True)
    for hz, grp in rw_node10.groupby("horizon"):
        grp_s = grp.sort_values("target_timestamp")
        mid = len(grp_s) // 2
        win = grp_s.iloc[max(0, mid - 120):min(len(grp_s), mid + 120)]
        for mcol in ["Rolling_Mean_2", "Rolling_Mean_4"]:
            for _, r in win.iterrows():
                mh_samples.append(
                    {
                        "horizon": hz,
                        "model": mcol,
                        "timestamp": r["target_timestamp"],
                        "actual": round(float(r["actual"]), 2),
                        "predicted": round(float(r[mcol]), 2),
                    }
                )
    for key, counts in rw_acc_err.items():
        mh_err_hist[key] = [{"bin": lbl, "count": int(counts[lbl])} for lbl in err_labels_m]

    pd.DataFrame(mh_samples).to_sql("m100_forecast_samples", conn, index=False, if_exists="replace")
    conn.execute("CREATE INDEX idx_m100_fc ON m100_forecast_samples(horizon, model)")

    summary["m100"]["rolling_window_metrics"] = rw_metrics.round(4).to_dict(orient="records")
    summary["m100"]["selected_rolling_metrics"] = rw_selected.round(4).to_dict(orient="records")
    summary["m100"]["multi_horizon_metrics"] = mh_metrics.round(4).to_dict(orient="records")
    summary["m100"]["node_multi_horizon_metrics"] = mh_node_metrics.round(4).to_dict(orient="records")
    summary["m100"]["error_histograms"] = mh_err_hist

    # ------------------------------------------------------------------
    # OVERVIEW & INSIGHTS SUMMARY
    # ------------------------------------------------------------------
    summary["overview"] = {
        "kpis": {
            "total_vms": 100,
            "bitbrains_records": int(len(bb_df_clean)),
            "pm100_jobs": int(len(pm_df)),
            "m100_rack_nodes": 16,
            "forecast_horizons": "15 / 30 / 60 min",
            "bitbrains_xgb_r2": 0.9905,
            "pm100_xgb_r2": 0.9548,
            "m100_horizons_count": 3,
        },
        "dataset_distribution": [
            {"dataset": "Bitbrains (VM Telemetry)", "records": int(len(bb_df_clean)), "entities": "100 VMs"},
            {"dataset": "PM100 (HPC Jobs)", "records": int(len(pm_df)), "entities": "131,654 Eligible"},
            {"dataset": "M100 ExaData (16 Rack Nodes)", "records": int(total_m100_rows), "entities": "16 Nodes"},
        ],
        "model_evaluation_status": "Verified offline evaluation artifacts loaded (no auto-retraining on startup)",
        "live_connection": False,
    }

    # Commit & save JSON summary
    conn.commit()
    conn.close()

    # Sanitize NaN/Inf → None before writing (Python's default allow_nan=True
    # emits the non-standard token "NaN" which browsers reject).
    import math

    def _clean(obj):
        if isinstance(obj, float):
            return None if (math.isnan(obj) or math.isinf(obj)) else obj
        if isinstance(obj, dict):
            return {k: _clean(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [_clean(v) for v in obj]
        return obj

    SUMMARY_JSON.write_text(json.dumps(_clean(summary), indent=2, allow_nan=False), encoding="utf-8")
    print(f"Cache built successfully: {DB_PATH} & {SUMMARY_JSON}")
    return summary


if __name__ == "__main__":
    build_cache()
