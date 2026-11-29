
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "pm100" / "pm100_job_features.csv"

df = pd.read_csv(INPUT)

print("=" * 60)
print("1. DATASET OVERVIEW")
print("=" * 60)

print("Shape:", df.shape)
print("\nMissing values:")
print(df.isnull().sum().to_string())

print("\n" + "=" * 60)
print("2. POWER STATISTICS BY JOB STATUS")
print("=" * 60)

power_cols = [
    "node_power_mean",
    "cpu_power_mean",
    "mem_power_mean",
]

for col in power_cols:
    print(f"\n{col}")
    print(
        df.groupby("job_state")[col]
        .agg(["count", "mean", "median", "min", "max"])
        .round(2)
        .to_string()
    )

print("\n" + "=" * 60)
print("3. COMPLETED JOB ANALYSIS")
print("=" * 60)

completed = df[df["job_state"] == "COMPLETED"].copy()

print("Completed jobs:", len(completed))

print("\nPower summary:")
print(completed[power_cols].describe().round(2).to_string())

print("\n" + "=" * 60)
print("4. POWER AND RESOURCE CORRELATION")
print("=" * 60)

features = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "run_time",
    "node_power_mean",
    "cpu_power_mean",
    "mem_power_mean",
]

corr = completed[features].corr(method="spearman")

print(corr[power_cols].round(3).to_string())

print("\n" + "=" * 60)
print("5. EXTREME NODE POWER RECORDS")
print("=" * 60)

print(
    completed.nlargest(10, "node_power_mean")[
        [
            "job_id",
            "run_time",
            "num_nodes_alloc",
            "num_cores_alloc",
            "num_gpus_alloc",
            "node_power_mean",
            "node_power_max",
            "node_power_count",
        ]
    ].to_string(index=False)
)

print("\n" + "=" * 60)
print("6. POWER QUANTILES")
print("=" * 60)

print(
    completed[power_cols]
    .quantile([0.50, 0.90, 0.95, 0.99, 0.999, 1.0])
    .round(2)
    .to_string()
)

print("\nAnalysis completed successfully.")
