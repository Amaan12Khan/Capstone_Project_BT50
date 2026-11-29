
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

PARQUET_FILE = ROOT / "data" / "pm100" / "job_table.parquet"
VALIDATION_FILE = ROOT / "reports" / "pm100_power_anomaly_raw_validation.csv"

OUTPUT_DIR = ROOT / "reports"
OUTPUT_DIR.mkdir(exist_ok=True)

SAMPLE_INTERVAL_SECONDS = 20

print("=" * 70)
print("PM100 TEMPORAL POWER-SPIKE DETECTION")
print("=" * 70)


# --------------------------------------------------
# LOAD SELECTED JOBS
# --------------------------------------------------

selected = pd.read_csv(VALIDATION_FILE)

selected["job_id"] = selected["job_id"].astype("int64")

if selected["job_id"].duplicated().any():
    raise ValueError("Duplicate job IDs found.")

selected_ids = set(selected["job_id"])


# --------------------------------------------------
# LONGEST CONSECUTIVE SPIKE RUN
# --------------------------------------------------

def longest_consecutive_run(flags):
    longest = 0
    current = 0

    for flag in flags:
        if flag:
            current += 1
            longest = max(longest, current)
        else:
            current = 0

    return longest


# --------------------------------------------------
# ANALYZE POWER ARRAY
# --------------------------------------------------

def analyze_power_array(values):

    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]

    if len(arr) < 2:
        return None

    median_power = float(np.median(arr))

    q1 = float(np.percentile(arr, 25))
    q3 = float(np.percentile(arr, 75))

    iqr = q3 - q1

    mad = float(
        np.median(np.abs(arr - median_power))
    )

    scaled_mad = 1.4826 * mad

    if scaled_mad > 0:
        threshold = median_power + 3 * scaled_mad

    elif iqr > 0:
        threshold = q3 + 1.5 * iqr

    else:
        threshold = float("inf")

    spike_flags = arr > threshold

    spike_count = int(spike_flags.sum())
    longest_run = longest_consecutive_run(spike_flags)

    mean_power = float(np.mean(arr))
    max_power = float(np.max(arr))

    return {
        "temporal_sample_count": len(arr),
        "temporal_mean_w": mean_power,
        "temporal_median_w": median_power,
        "temporal_max_w": max_power,
        "temporal_std_w": float(np.std(arr)),
        "temporal_q1_w": q1,
        "temporal_q3_w": q3,
        "spike_threshold_w": threshold,
        "spike_count": spike_count,
        "spike_percentage": spike_count / len(arr) * 100,
        "longest_consecutive_spikes": longest_run,
        "estimated_spike_sample_time_seconds":
            spike_count * SAMPLE_INTERVAL_SECONDS,
        "longest_spike_sample_time_seconds":
            longest_run * SAMPLE_INTERVAL_SECONDS,
        "max_to_median_ratio": (
            max_power / median_power
            if median_power > 0 else np.nan
        )
    }


# --------------------------------------------------
# EXTRACT ORIGINAL POWER ARRAYS
# --------------------------------------------------

print("\nSelected jobs:", len(selected_ids))
print("\nReading original Parquet power arrays...")

parquet = pq.ParquetFile(PARQUET_FILE)

records = []

for batch in parquet.iter_batches(
    batch_size=5000,
    columns=["job_id", "node_power_consumption"]
):

    job_ids = batch.column(0).to_pylist()
    arrays = batch.column(1).to_pylist()

    for job_id, values in zip(job_ids, arrays):

        job_id = int(job_id)

        if job_id not in selected_ids:
            continue

        if values is None:
            continue

        result = analyze_power_array(values)

        if result is not None:
            records.append({
                "job_id": job_id,
                **result
            })

    if len(records) == len(selected_ids):
        break

measurements = pd.DataFrame(records)

print("Power arrays analyzed:", len(measurements))

if measurements.empty:
    raise ValueError("No usable power arrays found.")

if measurements["job_id"].duplicated().any():
    raise ValueError("Duplicate extracted job IDs.")


# --------------------------------------------------
# MERGE WITHOUT COLUMN COLLISIONS
# --------------------------------------------------

results = selected.merge(
    measurements,
    on="job_id",
    how="left",
    validate="one_to_one"
)

results.to_csv(
    OUTPUT_DIR / "pm100_temporal_spike_results.csv",
    index=False
)


# --------------------------------------------------
# GROUP COMPARISON
# --------------------------------------------------

print("\n" + "=" * 70)
print("TEMPORAL POWER-SPIKE COMPARISON")
print("=" * 70)

metrics = [
    "temporal_sample_count",
    "temporal_mean_w",
    "temporal_max_w",
    "spike_threshold_w",
    "spike_count",
    "spike_percentage",
    "longest_consecutive_spikes",
    "estimated_spike_sample_time_seconds",
    "longest_spike_sample_time_seconds",
    "max_to_median_ratio"
]

summary = results.groupby(
    "validation_group"
)[metrics].agg(["mean", "median"])

print(summary.to_string())

summary.to_csv(
    OUTPUT_DIR / "pm100_temporal_spike_group_summary.csv"
)


# --------------------------------------------------
# TOP JOBS BY SPIKE PERCENTAGE
# --------------------------------------------------

print("\nTOP JOBS BY SPIKE PERCENTAGE")

print(
    results.sort_values(
        "spike_percentage",
        ascending=False
    )[
        [
            "job_id",
            "validation_group",
            "temporal_sample_count",
            "temporal_median_w",
            "temporal_max_w",
            "spike_threshold_w",
            "spike_count",
            "spike_percentage",
            "longest_consecutive_spikes"
        ]
    ].head(20).to_string(index=False)
)


# --------------------------------------------------
# TOP JOBS BY CONSECUTIVE SPIKES
# --------------------------------------------------

print("\nTOP JOBS BY LONGEST CONSECUTIVE SPIKE RUN")

print(
    results.sort_values(
        "longest_consecutive_spikes",
        ascending=False
    )[
        [
            "job_id",
            "validation_group",
            "spike_count",
            "spike_percentage",
            "longest_consecutive_spikes",
            "longest_spike_sample_time_seconds"
        ]
    ].head(20).to_string(index=False)
)


# --------------------------------------------------
# SAVE SEPARATE GROUPS
# --------------------------------------------------

results[
    results["validation_group"] == "Power Anomaly"
].to_csv(
    OUTPUT_DIR / "pm100_temporal_anomaly_jobs.csv",
    index=False
)

results[
    results["validation_group"] == "Matched Normal"
].to_csv(
    OUTPUT_DIR / "pm100_temporal_normal_jobs.csv",
    index=False
)


# --------------------------------------------------
# COMPLETE
# --------------------------------------------------

print("\nFILES SAVED")
print("- reports/pm100_temporal_spike_results.csv")
print("- reports/pm100_temporal_spike_group_summary.csv")
print("- reports/pm100_temporal_anomaly_jobs.csv")
print("- reports/pm100_temporal_normal_jobs.csv")

print("\nTEMPORAL POWER-SPIKE DETECTION COMPLETE")
print("=" * 70)
