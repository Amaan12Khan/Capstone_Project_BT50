
import pandas as pd
import numpy as np
from pathlib import Path

INPUT = "reports/pm100_measurement_semantics.csv"

df = pd.read_csv(INPUT)

print("=" * 65)
print("PM100 POWER QUALITY CLASSIFICATION")
print("=" * 65)

# Expected number of samples based on 20-second interval
df["expected_samples"] = np.ceil(df["run_time"] / 20)

df["sample_coverage"] = (
    df["node_power_count"] /
    df["expected_samples"].replace(0, np.nan)
)

# Basic measurement checks
df["node_power_missing"] = df["node_power_count"] == 0

df["node_power_constant_20"] = (
    (df["node_power_count"] > 0) &
    (df["node_power_mean"] == 20)
)

df["cpu_power_missing"] = df["cpu_power_count"] == 0
df["mem_power_missing"] = df["mem_power_count"] == 0

# Proposed quality classification
conditions = [
    df["node_power_missing"],

    df["node_power_constant_20"],

    df["sample_coverage"] < 0.90,

    df["sample_coverage"] >= 0.90
]

labels = [
    "MISSING",
    "SUSPICIOUS_CONSTANT_20",
    "PARTIAL",
    "RELIABLE_COVERAGE"
]

df["power_quality"] = np.select(
    conditions,
    labels,
    default="REVIEW"
)

print("\nQUALITY CLASSIFICATION")
print("-" * 65)

print(
    df["power_quality"]
    .value_counts()
    .to_string()
)

print("\nQUALITY PERCENTAGES")
print("-" * 65)

print(
    (df["power_quality"].value_counts(normalize=True) * 100)
    .round(2)
    .to_string()
)

# CPU and memory availability
print("\nCOMPONENT MEASUREMENT AVAILABILITY")
print("-" * 65)

print("Jobs with missing CPU arrays:",
      int(df["cpu_power_missing"].sum()))

print("Jobs with missing memory arrays:",
      int(df["mem_power_missing"].sum()))

# Create separate analysis dataset
df["eligible_for_energy_estimation"] = (
    (df["power_quality"] == "RELIABLE_COVERAGE") &
    (df["node_power_count"] > 0)
)

# Save results
Path("reports").mkdir(exist_ok=True)

df.to_csv(
    "reports/pm100_power_quality_classified.csv",
    index=False
)

eligible = df[df["eligible_for_energy_estimation"]].copy()

eligible.to_csv(
    "reports/pm100_energy_candidate_jobs.csv",
    index=False
)

print("\nENERGY CANDIDATE JOBS:",
      len(eligible))

print("\nReports saved:")
print("reports/pm100_power_quality_classified.csv")
print("reports/pm100_energy_candidate_jobs.csv")

print("\nCLASSIFICATION COMPLETE")
