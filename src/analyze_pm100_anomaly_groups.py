
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

INPUT = (
    ROOT / "reports" /
    "pm100_energy_anomaly_results.csv"
)

OUTPUT = ROOT / "reports"
OUTPUT.mkdir(exist_ok=True)

df = pd.read_csv(INPUT)

print("=" * 70)
print("PM100 ANOMALY GROUP ANALYSIS")
print("=" * 70)

# --------------------------------------------------
# 1. GROUP COUNTS
# --------------------------------------------------

print("\n1. GROUP COUNTS")

print(df["anomaly_status"].value_counts())

# --------------------------------------------------
# 2. NUMERIC FEATURE COMPARISON
# --------------------------------------------------

features = [
    "run_time_seconds",
    "num_nodes_alloc",
    "node_power_mean_w",
    "node_power_max_w",
    "observed_energy_kwh",
    "mean_power_per_node_w",
    "energy_per_node_kwh",
    "peak_to_mean_power_ratio"
]

available_features = [
    col for col in features if col in df.columns
]

comparison = df.groupby("anomaly_status")[
    available_features
].agg(["mean", "median", "std"])

print("\n2. NORMAL VS ANOMALY COMPARISON")
print(comparison.to_string())

comparison.to_csv(
    OUTPUT / "pm100_anomaly_group_comparison.csv"
)

# --------------------------------------------------
# 3. ANOMALY SCORE DISTRIBUTION
# --------------------------------------------------

print("\n3. ANOMALY SCORE DISTRIBUTION")

print(
    df.groupby("anomaly_status")[
        "anomaly_score"
    ].describe()
)

# --------------------------------------------------
# 4. RESOURCE ALLOCATION DISTRIBUTION
# --------------------------------------------------

print("\n4. NODE ALLOCATION DISTRIBUTION")

node_distribution = pd.crosstab(
    df["num_nodes_alloc"],
    df["anomaly_status"],
    normalize="columns"
) * 100

print(node_distribution.head(25).round(2))

node_distribution.to_csv(
    OUTPUT / "pm100_anomaly_node_distribution.csv"
)

# --------------------------------------------------
# 5. ENERGY PERCENTILES
# --------------------------------------------------

print("\n5. ENERGY PERCENTILES")

percentiles = (
    df.groupby("anomaly_status")[
        "observed_energy_kwh"
    ]
    .quantile([0.50, 0.75, 0.90, 0.95, 0.99])
    .unstack()
)

print(percentiles)

percentiles.to_csv(
    OUTPUT / "pm100_anomaly_energy_percentiles.csv"
)

# --------------------------------------------------
# 6. TOP ANOMALIES
# --------------------------------------------------

print("\n6. TOP 15 MOST UNUSUAL JOBS")

top = df.nlargest(15, "anomaly_score")

print(
    top[
        [
            "job_id",
            "num_nodes_alloc",
            "run_time_seconds",
            "observed_energy_kwh",
            "energy_per_node_kwh",
            "anomaly_score"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# 7. ANOMALY RATE BY NODE COUNT
# --------------------------------------------------

print("\n7. ANOMALY RATE BY NODE COUNT")

rate = (
    df.groupby("num_nodes_alloc")
    .agg(
        total_jobs=("job_id", "count"),
        anomalies=("anomaly_label",
                   lambda x: (x == -1).sum())
    )
)

rate["anomaly_percentage"] = (
    rate["anomalies"] / rate["total_jobs"] * 100
)

rate = rate.sort_values(
    "total_jobs",
    ascending=False
)

print(rate.head(25).round(2))

rate.to_csv(
    OUTPUT / "pm100_anomaly_rate_by_nodes.csv"
)

print("\nFILES SAVED:")
print("pm100_anomaly_group_comparison.csv")
print("pm100_anomaly_node_distribution.csv")
print("pm100_anomaly_energy_percentiles.csv")
print("pm100_anomaly_rate_by_nodes.csv")

print("\nANALYSIS COMPLETE")
print("=" * 70)
