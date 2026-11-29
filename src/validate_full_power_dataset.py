
import pandas as pd
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path

PARQUET_PATH = "data/pm100/job_table.parquet"
CSV_PATH = "data/pm100/pm100_job_features.csv"

POWER_COLUMNS = {
    "node_power_consumption": "node_power",
    "cpu_power_consumption": "cpu_power",
    "mem_power_consumption": "mem_power",
}

print("=" * 65)
print("FULL PM100 POWER DATA VALIDATION")
print("=" * 65)

# 1. Load prepared features
print("\n[1/5] Loading prepared CSV...")

features = pd.read_csv(CSV_PATH)

print("Prepared CSV rows:", len(features))
print("Unique job IDs:", features["job_id"].nunique())

if features["job_id"].duplicated().any():
    raise ValueError("Duplicate job IDs found in prepared CSV.")

# 2. Read original Parquet in batches
print("\n[2/5] Reading original Parquet dataset...")

parquet_file = pq.ParquetFile(PARQUET_PATH)

print("Original Parquet rows:", parquet_file.metadata.num_rows)

columns = ["job_id"] + list(POWER_COLUMNS.keys())

records = []
processed_rows = 0

for batch in parquet_file.iter_batches(
    batch_size=5000,
    columns=columns
):
    batch_df = batch.to_pandas()

    for _, row in batch_df.iterrows():
        record = {"job_id": int(row["job_id"])}

        for original_column, prefix in POWER_COLUMNS.items():
            values = row[original_column]

            if values is None:
                values = []

            values = np.asarray(values, dtype=float)
            values = values[np.isfinite(values)]

            record[f"{prefix}_raw_count"] = len(values)
            record[f"{prefix}_raw_mean"] = (
                float(np.mean(values)) if len(values) else np.nan
            )
            record[f"{prefix}_raw_max"] = (
                float(np.max(values)) if len(values) else np.nan
            )

        records.append(record)

    processed_rows += len(batch_df)

    if processed_rows % 25000 == 0:
        print(f"Processed {processed_rows:,} jobs...")

raw = pd.DataFrame(records)

print("\nRaw records processed:", len(raw))
print("Unique raw job IDs:", raw["job_id"].nunique())

if raw["job_id"].duplicated().any():
    raise ValueError("Duplicate job IDs found in original Parquet.")

# 3. Match records by job ID
print("\n[3/5] Matching original and prepared records...")

comparison = features.merge(
    raw,
    on="job_id",
    how="outer",
    indicator=True,
    validate="one_to_one"
)

print("\nRecord matching:")
print(comparison["_merge"].value_counts().to_string())

matched = comparison[comparison["_merge"] == "both"].copy()

# 4. Compare count, mean, and maximum
print("\n[4/5] Comparing measurement values...")

summary = []

for prefix in POWER_COLUMNS.values():
    for metric in ["count", "mean", "max"]:
        csv_column = f"{prefix}_{metric}"
        raw_column = f"{prefix}_raw_{metric}"

        csv_values = matched[csv_column]
        raw_values = matched[raw_column]

        if metric == "count":
            equal = (
                csv_values.fillna(-1).to_numpy()
                == raw_values.fillna(-1).to_numpy()
            )
            differences = np.abs(
                csv_values.fillna(-1).to_numpy(dtype=float)
                - raw_values.fillna(-1).to_numpy(dtype=float)
            )
        else:
            csv_array = csv_values.to_numpy(dtype=float)
            raw_array = raw_values.to_numpy(dtype=float)

            equal = np.isclose(
                csv_array,
                raw_array,
                rtol=1e-10,
                atol=1e-8,
                equal_nan=True
            )

            differences = np.abs(csv_array - raw_array)

        mismatch_count = int((~equal).sum())

        summary.append({
            "measurement": prefix,
            "metric": metric,
            "matched_jobs": len(matched),
            "mismatches": mismatch_count,
            "matches": len(matched) - mismatch_count,
            "maximum_absolute_difference": (
                float(np.nanmax(differences))
                if np.isfinite(differences).any()
                else 0.0
            ),
        })

summary_df = pd.DataFrame(summary)

print("\nVALIDATION SUMMARY")
print(summary_df.to_string(index=False))

# 5. Save reports
print("\n[5/5] Saving validation reports...")

Path("reports").mkdir(exist_ok=True)

comparison_path = "reports/full_power_validation_comparison.csv"
summary_path = "reports/full_power_validation_summary.csv"

comparison.to_csv(comparison_path, index=False)
summary_df.to_csv(summary_path, index=False)

print("\nSaved:")
print(comparison_path)
print(summary_path)

all_records_matched = (comparison["_merge"] == "both").all()
all_values_match = (summary_df["mismatches"] == 0).all()

print("\n" + "=" * 65)
print("FINAL VALIDATION STATUS")
print("=" * 65)

print("All job IDs matched:", all_records_matched)
print("All power measurements matched:", all_values_match)

if all_records_matched and all_values_match:
    print("\nSUCCESS: Full dataset extraction validation passed.")
else:
    print("\nWARNING: Differences detected. Investigate before retraining.")

print("=" * 65)
