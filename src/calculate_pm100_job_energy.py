
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path

PARQUET_PATH = "data/pm100/job_table.parquet"

# Documented nominal sampling interval
INTERVAL_SECONDS = 20

# Conservative eligibility threshold
MIN_COVERAGE = 0.99

print("=" * 70)
print("PM100 JOB-LEVEL ENERGY ESTIMATION")
print("=" * 70)

parquet = pq.ParquetFile(PARQUET_PATH)

records = []
processed = 0

columns = [
    "job_id",
    "job_state",
    "run_time",
    "num_nodes_alloc",
    "node_power_consumption"
]

print("\nReading original PM100 power arrays...")

for batch in parquet.iter_batches(
    batch_size=5000,
    columns=columns
):
    df = batch.to_pandas()

    for _, row in df.iterrows():

        values = row["node_power_consumption"]

        if values is None:
            values = []

        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]

        runtime = row["run_time"]
        count = len(values)

        if pd.isna(runtime):
            runtime = 0

        runtime = int(runtime)

        expected_samples = (
            int(np.ceil(runtime / INTERVAL_SECONDS))
            if runtime > 0 else 0
        )

        coverage = (
            count / expected_samples
            if expected_samples > 0 else np.nan
        )

        if count > 0:
            average_power = float(np.mean(values))
            maximum_power = float(np.max(values))
            minimum_power = float(np.min(values))

            # Energy represented by observed samples only.
            energy_wh = (
                np.sum(values) * INTERVAL_SECONDS / 3600
            )

            constant_20 = bool(np.all(values == 20))
        else:
            average_power = np.nan
            maximum_power = np.nan
            minimum_power = np.nan
            energy_wh = np.nan
            constant_20 = False

        completed = row["job_state"] == "COMPLETED"

        eligible = (
            completed
            and count > 0
            and pd.notna(coverage)
            and coverage >= MIN_COVERAGE
            and not constant_20
        )

        records.append({
            "job_id": row["job_id"],
            "job_state": row["job_state"],
            "run_time_seconds": runtime,
            "num_nodes_alloc": row["num_nodes_alloc"],
            "node_power_count": count,
            "expected_samples": expected_samples,
            "sample_coverage": coverage,
            "node_power_mean_w": average_power,
            "node_power_min_w": minimum_power,
            "node_power_max_w": maximum_power,
            "observed_energy_wh": energy_wh,
            "observed_energy_kwh": (
                energy_wh / 1000
                if pd.notna(energy_wh) else np.nan
            ),
            "constant_20_readings": constant_20,
            "eligible_for_primary_analysis": eligible
        })

    processed += len(df)

    if processed % 25000 == 0:
        print(f"Processed {processed:,} jobs...")

result = pd.DataFrame(records)

print("\nTOTAL JOBS:", len(result))

# Separate primary energy-analysis candidates
candidates = result[
    result["eligible_for_primary_analysis"]
].copy()

# Summary by quality and job state
print("\nENERGY DATASET SUMMARY")
print("-" * 70)

print("Completed jobs:",
      int((result["job_state"] == "COMPLETED").sum()))

print("Primary energy candidates:", len(candidates))

print("Excluded completed jobs:",
      int(
          (
              (result["job_state"] == "COMPLETED")
              & (~result["eligible_for_primary_analysis"])
          ).sum()
      ))

print("\nCandidate coverage:")
print(candidates["sample_coverage"].describe().round(4))

print("\nCandidate observed energy (kWh):")
print(
    candidates["observed_energy_kwh"]
    .describe(percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    .round(4)
)

# Resource allocation analysis
print("\nENERGY BY NODE ALLOCATION")
print("-" * 70)

energy_by_nodes = (
    candidates.groupby("num_nodes_alloc")
    ["observed_energy_kwh"]
    .agg(["count", "mean", "median", "max"])
    .sort_values("count", ascending=False)
)

print(energy_by_nodes.head(20).round(4))

# Save outputs
Path("reports").mkdir(exist_ok=True)
Path("data/pm100").mkdir(parents=True, exist_ok=True)

all_path = "data/pm100/pm100_job_energy_all.csv"
candidate_path = "data/pm100/pm100_job_energy_candidates.csv"
summary_path = "reports/pm100_energy_summary.csv"
allocation_path = "reports/pm100_energy_by_node_allocation.csv"

result.to_csv(all_path, index=False)
candidates.to_csv(candidate_path, index=False)

summary = pd.DataFrame([{
    "total_jobs": len(result),
    "completed_jobs": int(
        (result["job_state"] == "COMPLETED").sum()
    ),
    "eligible_jobs": len(candidates),
    "coverage_threshold": MIN_COVERAGE,
    "sampling_interval_seconds": INTERVAL_SECONDS,
    "mean_observed_energy_kwh": candidates[
        "observed_energy_kwh"
    ].mean(),
    "median_observed_energy_kwh": candidates[
        "observed_energy_kwh"
    ].median(),
    "total_observed_energy_kwh": candidates[
        "observed_energy_kwh"
    ].sum()
}])

summary.to_csv(summary_path, index=False)
energy_by_nodes.to_csv(allocation_path)

print("\nFILES SAVED")
print("-" * 70)
print(all_path)
print(candidate_path)
print(summary_path)
print(allocation_path)

print("\nENERGY ESTIMATION COMPLETE")
print("=" * 70)
