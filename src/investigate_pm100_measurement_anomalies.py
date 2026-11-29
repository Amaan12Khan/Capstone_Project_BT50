
import pandas as pd
import numpy as np
from pathlib import Path

PATH = "reports/pm100_measurement_semantics.csv"

df = pd.read_csv(PATH)

print("=" * 65)
print("PM100 MEASUREMENT ANOMALY INVESTIGATION")
print("=" * 65)

# 1. Sample-count mismatch
df["expected_samples"] = np.ceil(df["run_time"] / 20)

df["sample_ratio"] = (
    df["node_power_count"] /
    df["expected_samples"].replace(0, np.nan)
)

df["sample_difference"] = (
    df["expected_samples"] - df["node_power_count"]
)

print("\n1. SAMPLE COUNT COVERAGE")
print("-" * 65)

for threshold in [0.90, 0.95, 0.99, 1.00]:
    count = (df["sample_ratio"] >= threshold).sum()
    print(
        f"Coverage >= {threshold:.0%}: "
        f"{count:,} ({count / len(df):.2%})"
    )

print("\nJobs with lowest sample coverage:")
print(
    df.nsmallest(15, "sample_ratio")[
        [
            "job_id",
            "run_time",
            "node_power_count",
            "expected_samples",
            "sample_ratio"
        ]
    ].to_string(index=False)
)

# 2. Component-to-node ratio
df["component_ratio"] = (
    (df["cpu_power_mean"] + df["mem_power_mean"]) /
    df["node_power_mean"].replace(0, np.nan)
)

print("\n2. EXTREME COMPONENT RATIOS")
print("-" * 65)

extreme = df.nlargest(20, "component_ratio")

print(
    extreme[
        [
            "job_id",
            "run_time",
            "num_nodes_alloc",
            "node_power_mean",
            "cpu_power_mean",
            "mem_power_mean",
            "component_ratio"
        ]
    ].to_string(index=False)
)

# 3. Highest node power jobs
print("\n3. HIGHEST NODE POWER JOBS")
print("-" * 65)

print(
    df.nlargest(20, "node_power_mean")[
        [
            "job_id",
            "run_time",
            "num_nodes_alloc",
            "node_power_mean",
            "node_power_count"
        ]
    ].to_string(index=False)
)

# 4. Zero or missing measurement counts
print("\n4. MISSING MEASUREMENTS")
print("-" * 65)

for col in [
    "node_power_count",
    "cpu_power_count",
    "mem_power_count"
]:
    print(
        col,
        "zero:",
        int((df[col] == 0).sum()),
        "missing:",
        int(df[col].isna().sum())
    )

# 5. Save reports
Path("reports").mkdir(exist_ok=True)

extreme.to_csv(
    "reports/pm100_extreme_component_ratios.csv",
    index=False
)

df.nsmallest(100, "sample_ratio").to_csv(
    "reports/pm100_low_sample_coverage.csv",
    index=False
)

df.nlargest(100, "node_power_mean").to_csv(
    "reports/pm100_high_power_jobs.csv",
    index=False
)

print("\nReports saved successfully.")
print("ANALYSIS COMPLETE")
