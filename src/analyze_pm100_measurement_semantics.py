
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path

PARQUET_PATH = "data/pm100/job_table.parquet"

print("=" * 65)
print("PM100 MEASUREMENT SEMANTICS ANALYSIS")
print("=" * 65)

parquet = pq.ParquetFile(PARQUET_PATH)

columns = [
    "job_id",
    "run_time",
    "num_nodes_alloc",
    "node_power_consumption",
    "cpu_power_consumption",
    "mem_power_consumption"
]

records = []

print("\nReading PM100 records...")

for batch in parquet.iter_batches(
    batch_size=5000,
    columns=columns
):
    df = batch.to_pandas()

    for _, row in df.iterrows():
        record = {
            "job_id": row["job_id"],
            "run_time": row["run_time"],
            "num_nodes_alloc": row["num_nodes_alloc"]
        }

        for col in [
            "node_power_consumption",
            "cpu_power_consumption",
            "mem_power_consumption"
        ]:
            values = row[col]

            if values is None:
                values = []

            values = np.asarray(values, dtype=float)
            values = values[np.isfinite(values)]

            prefix = col.replace("_consumption", "")

            record[f"{prefix}_count"] = len(values)
            record[f"{prefix}_mean"] = (
                np.mean(values) if len(values) else np.nan
            )

        records.append(record)

data = pd.DataFrame(records)

print("\nTotal jobs:", len(data))

# 1. Sampling interval analysis
print("\n1. SAMPLE COUNT ANALYSIS")
print("-" * 65)

for prefix in ["node_power", "cpu_power", "mem_power"]:
    count_col = f"{prefix}_count"

    print(f"\n{prefix}")
    print(data[count_col].describe().round(2))

# 2. Compare sample counts with runtime
print("\n2. RUNTIME VS SAMPLE COUNT")
print("-" * 65)

valid = data[
    (data["run_time"] > 0) &
    (data["node_power_count"] > 0)
].copy()

valid["expected_samples"] = np.ceil(
    valid["run_time"] / 20
)

valid["sample_ratio"] = (
    valid["node_power_count"] /
    valid["expected_samples"]
)

print("Valid jobs:", len(valid))
print("\nSample ratio statistics:")
print(valid["sample_ratio"].describe().round(4))

print("\nExample records:")
print(
    valid[
        [
            "job_id",
            "run_time",
            "node_power_count",
            "expected_samples",
            "sample_ratio"
        ]
    ].head(15).to_string(index=False)
)

# 3. Power per allocated node
print("\n3. POWER PER ALLOCATED NODE")
print("-" * 65)

valid_nodes = data[
    (data["num_nodes_alloc"] > 0) &
    (data["node_power_mean"].notna())
].copy()

valid_nodes["power_per_node"] = (
    valid_nodes["node_power_mean"] /
    valid_nodes["num_nodes_alloc"]
)

print("\nPower per node statistics:")
print(valid_nodes["power_per_node"].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
).round(2))

print("\nBy allocated node count:")
print(
    valid_nodes.groupby("num_nodes_alloc")[
        "power_per_node"
    ].agg(["count", "median", "mean"]).head(20).round(2)
)

# 4. Compare component power with node power
print("\n4. COMPONENT POWER COMPARISON")
print("-" * 65)

valid_components = data.dropna(
    subset=[
        "node_power_mean",
        "cpu_power_mean",
        "mem_power_mean"
    ]
).copy()

valid_components["cpu_mem_sum"] = (
    valid_components["cpu_power_mean"] +
    valid_components["mem_power_mean"]
)

valid_components["component_ratio"] = (
    valid_components["cpu_mem_sum"] /
    valid_components["node_power_mean"].replace(0, np.nan)
)

print("\nCPU + Memory / Node power ratio:")
print(valid_components["component_ratio"].describe().round(4))

print("\nCorrelation matrix:")
print(
    valid_components[
        [
            "node_power_mean",
            "cpu_power_mean",
            "mem_power_mean"
        ]
    ].corr().round(4)
)

# 5. Save results
Path("reports").mkdir(exist_ok=True)

data.to_csv(
    "reports/pm100_measurement_semantics.csv",
    index=False
)

valid_nodes.to_csv(
    "reports/pm100_power_per_node.csv",
    index=False
)

print("\nReports saved:")
print("reports/pm100_measurement_semantics.csv")
print("reports/pm100_power_per_node.csv")

print("\nANALYSIS COMPLETE")
