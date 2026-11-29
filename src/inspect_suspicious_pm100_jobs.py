
import pandas as pd
import pyarrow.parquet as pq
import numpy as np

PARQUET_PATH = "data/pm100/job_table.parquet"

JOB_IDS = [
    82259,
    267067,
    5470903,
    3330021,
    2205737,
    305392,
    3458695,
    4063063,
    524758
]

parquet = pq.ParquetFile(PARQUET_PATH)

columns = [
    "job_id",
    "job_state",
    "run_time",
    "num_nodes_alloc",
    "node_power_consumption",
    "cpu_power_consumption",
    "mem_power_consumption"
]

print("=" * 70)
print("SUSPICIOUS PM100 JOB INSPECTION")
print("=" * 70)

for batch in parquet.iter_batches(
    batch_size=10000,
    columns=columns
):
    df = batch.to_pandas()

    selected = df[df["job_id"].isin(JOB_IDS)]

    for _, row in selected.iterrows():

        print("\n" + "=" * 70)
        print("JOB ID:", row["job_id"])
        print("STATE:", row["job_state"])
        print("RUNTIME:", row["run_time"])
        print("ALLOCATED NODES:", row["num_nodes_alloc"])

        arrays = {
            "NODE": row["node_power_consumption"],
            "CPU": row["cpu_power_consumption"],
            "MEMORY": row["mem_power_consumption"]
        }

        for name, values in arrays.items():

            print(f"\n{name} POWER")

            if values is None:
                print("Array is NULL")
                continue

            values = np.asarray(values, dtype=float)

            print("Count:", len(values))

            if len(values) == 0:
                print("Empty array")
                continue

            print("First 20 readings:", values[:20].tolist())
            print("Last 10 readings:", values[-10:].tolist())
            print("Minimum:", np.min(values))
            print("Maximum:", np.max(values))
            print("Mean:", np.mean(values))
            print("Median:", np.median(values))

print("\nINSPECTION COMPLETE")
