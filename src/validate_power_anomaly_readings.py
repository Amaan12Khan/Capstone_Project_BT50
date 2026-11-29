
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

PARQUET_FILE = ROOT / "data" / "pm100" / "job_table.parquet"
RESULTS_FILE = ROOT / "reports" / "pm100_power_anomaly_results.csv"
FEATURES_FILE = ROOT / "data" / "pm100" / "pm100_job_features.csv"

OUTPUT_DIR = ROOT / "reports"
OUTPUT_DIR.mkdir(exist_ok=True)

print("=" * 70)
print("VALIDATING ORIGINAL PM100 POWER MEASUREMENTS")
print("=" * 70)


# --------------------------------------------------
# LOAD FILES
# --------------------------------------------------

df = pd.read_csv(RESULTS_FILE)
features = pd.read_csv(FEATURES_FILE)

print("\nAnomaly result columns:")
print(df.columns.tolist())

print("\nFeature dataset columns:")
print(features.columns.tolist())


# --------------------------------------------------
# NORMALIZE RUNTIME COLUMN
# --------------------------------------------------

# The feature dataset uses run_time.
if "run_time" not in features.columns:
    raise ValueError(
        "run_time not found in pm100_job_features.csv"
    )

features = features[
    ["job_id", "run_time"]
].rename(
    columns={"run_time": "run_time_seconds"}
)

df["job_id"] = df["job_id"].astype("int64")
features["job_id"] = features["job_id"].astype("int64")

df = df.merge(
    features,
    on="job_id",
    how="left",
    validate="one_to_one"
)

if df["run_time_seconds"].isna().any():
    raise ValueError("Runtime missing for some anomaly records.")

if df["job_id"].duplicated().any():
    raise ValueError("Duplicate job IDs found.")


# --------------------------------------------------
# SELECT ANOMALIES AND MATCHED CONTROLS
# --------------------------------------------------

anomalies = (
    df[df["power_anomaly_label"] == -1]
    .nlargest(20, "power_anomaly_score")
    .copy()
)

normal = df[df["power_anomaly_label"] == 1].copy()

control_rows = []

for _, anomaly in anomalies.iterrows():

    candidates = normal[
        normal["num_nodes_alloc"] == anomaly["num_nodes_alloc"]
    ].copy()

    if candidates.empty:
        continue

    candidates["runtime_difference"] = (
        candidates["run_time_seconds"] -
        anomaly["run_time_seconds"]
    ).abs()

    control = candidates.sort_values(
        "runtime_difference"
    ).iloc[0]

    control_rows.append(control.drop(labels=["runtime_difference"]))

controls = pd.DataFrame(control_rows)

anomalies["validation_group"] = "Power Anomaly"
controls["validation_group"] = "Matched Normal"

selected = pd.concat(
    [anomalies, controls],
    ignore_index=True
).drop_duplicates(subset="job_id")

selected_ids = set(selected["job_id"].astype(int))

print("\nSelected anomalies:", len(anomalies))
print("Matched controls:", len(controls))
print("Unique jobs:", len(selected_ids))


# --------------------------------------------------
# EXTRACT ORIGINAL POWER ARRAYS
# --------------------------------------------------

print("\nReading original Parquet power arrays...")

parquet = pq.ParquetFile(PARQUET_FILE)

records = []

for batch in parquet.iter_batches(
    batch_size=5000,
    columns=["job_id", "node_power_consumption"]
):

    job_ids = batch.column("job_id").to_pylist()
    arrays = batch.column("node_power_consumption").to_pylist()

    for job_id, values in zip(job_ids, arrays):

        job_id = int(job_id)

        if job_id not in selected_ids:
            continue

        if values is None or len(values) == 0:
            continue

        arr = np.asarray(values, dtype=float)
        mean_value = float(np.mean(arr))

        records.append({
            "job_id": job_id,
            "raw_sample_count": len(arr),
            "raw_mean_w": mean_value,
            "raw_min_w": float(np.min(arr)),
            "raw_max_w": float(np.max(arr)),
            "raw_std_w": float(np.std(arr)),
            "raw_p95_w": float(np.percentile(arr, 95)),
            "raw_p99_w": float(np.percentile(arr, 99)),
            "raw_peak_to_mean": (
                float(np.max(arr) / mean_value)
                if mean_value > 0 else np.nan
            ),
            "raw_coefficient_variation": (
                float(np.std(arr) / mean_value)
                if mean_value > 0 else np.nan
            )
        })

    if len(records) == len(selected_ids):
        break

raw = pd.DataFrame(records)

if raw.empty:
    raise ValueError("No original power readings extracted.")

if raw["job_id"].duplicated().any():
    raise ValueError("Duplicate job IDs in raw power readings.")


# --------------------------------------------------
# MERGE VALIDATION RESULTS
# --------------------------------------------------

validation = selected.merge(
    raw,
    on="job_id",
    how="left",
    validate="one_to_one"
)

validation.to_csv(
    OUTPUT_DIR / "pm100_power_anomaly_raw_validation.csv",
    index=False
)


# --------------------------------------------------
# PRINT RESULTS
# --------------------------------------------------

columns = [
    "job_id",
    "validation_group",
    "num_nodes_alloc",
    "run_time_seconds",
    "raw_sample_count",
    "raw_mean_w",
    "raw_max_w",
    "raw_std_w",
    "raw_peak_to_mean",
    "power_anomaly_score"
]

print("\nRAW POWER MEASUREMENT COMPARISON")

print(
    validation[columns]
    .sort_values(
        ["validation_group", "power_anomaly_score"],
        ascending=[True, False]
    )
    .to_string(index=False)
)


# --------------------------------------------------
# GROUP SUMMARY
# --------------------------------------------------

metrics = [
    "raw_mean_w",
    "raw_max_w",
    "raw_std_w",
    "raw_p95_w",
    "raw_peak_to_mean",
    "raw_coefficient_variation"
]

summary = validation.groupby(
    "validation_group"
)[metrics].agg(["mean", "median"])

print("\nGROUP SUMMARY")
print(summary.to_string())

summary.to_csv(
    OUTPUT_DIR / "pm100_power_anomaly_raw_group_summary.csv"
)


print("\nFILES SAVED")
print("- reports/pm100_power_anomaly_raw_validation.csv")
print("- reports/pm100_power_anomaly_raw_group_summary.csv")

print("\nRAW POWER VALIDATION COMPLETE")
print("=" * 70)
