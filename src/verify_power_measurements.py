
import pandas as pd
import pyarrow.parquet as pq
import numpy as np
from pathlib import Path

PARQUET_PATH = "data/pm100/job_table.parquet"
CSV_PATH = "data/pm100/pm100_job_features.csv"

JOB_IDS = [
    2279159, 2670837, 810523, 3397670,
    5663940, 4951961, 1407836
]

print("Loading prepared CSV...")
features = pd.read_csv(CSV_PATH)

selected = features[features["job_id"].isin(JOB_IDS)].copy()

print("\nPrepared CSV measurements:")
print(selected[
    ["job_id", "node_power_mean", "node_power_max",
     "node_power_count", "cpu_power_mean", "mem_power_mean"]
].to_string(index=False))

print("\nReading original Parquet arrays...")

parquet_file = pq.ParquetFile(PARQUET_PATH)

raw_records = []

columns = [
    "job_id",
    "node_power_consumption",
    "cpu_power_consumption",
    "mem_power_consumption"
]

for batch in parquet_file.iter_batches(
    batch_size=10000,
    columns=columns
):
    batch_df = batch.to_pandas()

    matched = batch_df[batch_df["job_id"].isin(JOB_IDS)]

    for _, row in matched.iterrows():
        record = {"job_id": int(row["job_id"])}

        for column in columns[1:]:
            values = row[column]

            if values is None:
                values = []

            values = np.asarray(values, dtype=float)
            values = values[np.isfinite(values)]

            prefix = column.replace("_consumption", "")

            record[f"{prefix}_raw_count"] = len(values)
            record[f"{prefix}_raw_mean"] = (
                float(np.mean(values)) if len(values) else np.nan
            )
            record[f"{prefix}_raw_max"] = (
                float(np.max(values)) if len(values) else np.nan
            )

        raw_records.append(record)

raw = pd.DataFrame(raw_records)

comparison = selected.merge(
    raw,
    on="job_id",
    how="left",
    validate="one_to_one"
)

print("\nVERIFICATION COMPARISON")
print("=======================")

for _, row in comparison.iterrows():
    print(f"\nJob ID: {int(row['job_id'])}")

    for metric in ["node_power", "cpu_power", "mem_power"]:
        csv_count = row.get(f"{metric}_count", np.nan)
        raw_count = row.get(f"{metric}_raw_count", np.nan)

        csv_mean = row.get(f"{metric}_mean", np.nan)
        raw_mean = row.get(f"{metric}_raw_mean", np.nan)

        csv_max = row.get(f"{metric}_max", np.nan)
        raw_max = row.get(f"{metric}_raw_max", np.nan)

        print(
            f"{metric}: "
            f"count CSV={csv_count}, raw={raw_count} | "
            f"mean CSV={csv_mean}, raw={raw_mean} | "
            f"max CSV={csv_max}, raw={raw_max}"
        )

Path("reports").mkdir(exist_ok=True)

output_path = "reports/power_measurement_verification.csv"
comparison.to_csv(output_path, index=False)

print(f"\nSaved comparison to: {output_path}")
