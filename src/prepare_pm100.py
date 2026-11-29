
from pathlib import Path
import gc
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "data" / "pm100" / "job_table.parquet"
OUTPUT = ROOT / "data" / "pm100" / "pm100_job_features.csv"

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

if not INPUT.exists():
    raise FileNotFoundError(f"File not found: {INPUT}")

# Read only the columns required for this experiment.
COLUMNS = [
    "job_id",
    "job_state",
    "start_time",
    "run_time",
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "node_power_consumption",
    "cpu_power_consumption",
    "mem_power_consumption",
]

POWER_COLUMNS = [
    "node_power_consumption",
    "cpu_power_consumption",
    "mem_power_consumption",
]


def summarize_power(value):
    if value is None:
        return np.nan, np.nan, 0

    try:
        arr = np.asarray(value, dtype=np.float64)
    except (ValueError, TypeError):
        return np.nan, np.nan, 0

    if arr.size == 0:
        return np.nan, np.nan, 0

    arr = arr[np.isfinite(arr)]

    if arr.size == 0:
        return np.nan, np.nan, 0

    return float(arr.mean()), float(arr.max()), int(arr.size)


print("Starting PM100 preprocessing...", flush=True)

parquet = pq.ParquetFile(INPUT)

print("Parquet row groups:", parquet.num_row_groups, flush=True)

total_rows = 0
first_write = True

for group_idx in range(parquet.num_row_groups):
    print(
        f"Processing row group {group_idx + 1}/"
        f"{parquet.num_row_groups}",
        flush=True,
    )

    table = parquet.read_row_group(
        group_idx,
        columns=COLUMNS,
    )

    df = table.to_pandas()
    del table

    for col in POWER_COLUMNS:
        prefix = col.replace("_consumption", "")

        stats = [
            summarize_power(value)
            for value in df[col]
        ]

        stats_df = pd.DataFrame(
            stats,
            columns=[
                f"{prefix}_mean",
                f"{prefix}_max",
                f"{prefix}_count",
            ],
            index=df.index,
        )

        df = pd.concat([df, stats_df], axis=1)
        df.drop(columns=[col], inplace=True)

        del stats, stats_df

    df.to_csv(
        OUTPUT,
        mode="w" if first_write else "a",
        header=first_write,
        index=False,
    )

    first_write = False
    total_rows += len(df)

    print(
        f"Processed {total_rows:,} jobs",
        flush=True,
    )

    del df
    gc.collect()

print("\nPreprocessing complete!", flush=True)
print("Total jobs processed:", total_rows, flush=True)
print("Saved to:", OUTPUT, flush=True)
