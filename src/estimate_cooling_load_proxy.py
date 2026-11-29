
from pathlib import Path
import pandas as pd
import numpy as np

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = BASE_DIR / "data" / "pm100"
REPORT_DIR = BASE_DIR / "reports" / "cooling_demand"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

ENERGY_FILE = DATA_DIR / "pm100_job_energy_candidates.csv"
FEATURE_FILE = DATA_DIR / "pm100_job_features.csv"

print("=" * 65)
print("PM100 COOLING / THERMAL LOAD PROXY ESTIMATION")
print("=" * 65)

# 1. Load datasets
energy = pd.read_csv(ENERGY_FILE)
features = pd.read_csv(FEATURE_FILE)

print("\nEnergy dataset:", energy.shape)
print("Feature dataset:", features.shape)

# 2. Validate required columns
energy_required = [
    "job_id",
    "num_nodes_alloc",
    "sample_coverage",
    "node_power_mean_w",
    "observed_energy_kwh"
]

feature_required = [
    "job_id",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "run_time"
]

for col in energy_required:
    if col not in energy.columns:
        raise ValueError(f"Missing energy column: {col}")

for col in feature_required:
    if col not in features.columns:
        raise ValueError(f"Missing feature column: {col}")

# 3. Select relevant columns and merge
energy_selected = energy[energy_required].copy()
feature_selected = features[["job_id"] + feature_required[1:]].copy()

df = energy_selected.merge(
    feature_selected,
    on="job_id",
    how="inner",
    validate="one_to_one"
)

print("\nMerged dataset:", df.shape)

# 4. Convert measurements into interpretable heat-load proxies
# Assumption: IT electrical energy is ultimately dissipated as heat.

df["it_power_kw"] = df["node_power_mean_w"] / 1000.0

# Approximate workload-associated thermal load
df["thermal_load_proxy_kw"] = df["it_power_kw"]

# 1 kWh of IT electrical energy approximately corresponds
# to 1 kWh of heat released by the IT equipment.
df["thermal_energy_proxy_kwh"] = df["observed_energy_kwh"]

# Optional conversion: 1 kWh = 3.6 MJ
df["thermal_energy_proxy_mj"] = (
    df["thermal_energy_proxy_kwh"] * 3.6
)

# Per-node thermal load proxy
df["thermal_load_per_node_kw"] = (
    df["thermal_load_proxy_kw"] /
    df["num_nodes_alloc"].replace(0, np.nan)
)

# 5. Data quality checks
df.replace([np.inf, -np.inf], np.nan, inplace=True)

df = df.dropna(subset=[
    "thermal_load_proxy_kw",
    "thermal_energy_proxy_kwh",
    "num_nodes_alloc"
])

df = df[
    (df["thermal_load_proxy_kw"] >= 0) &
    (df["thermal_energy_proxy_kwh"] >= 0) &
    (df["num_nodes_alloc"] > 0)
].copy()

print("\nValid records:", len(df))
print("Unique jobs:", df["job_id"].nunique())

# 6. Save job-level thermal proxy dataset
output_file = REPORT_DIR / "pm100_thermal_load_proxy.csv"
df.to_csv(output_file, index=False)

# 7. Overall summary
metrics = [
    "thermal_load_proxy_kw",
    "thermal_load_per_node_kw",
    "thermal_energy_proxy_kwh",
    "thermal_energy_proxy_mj",
    "sample_coverage",
    "num_nodes_alloc"
]

summary = df[metrics].describe(
    percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
).T

summary.to_csv(
    REPORT_DIR / "thermal_proxy_summary.csv"
)

# 8. Summary by node allocation
df["node_allocation_group"] = pd.cut(
    df["num_nodes_alloc"],
    bins=[0, 1, 8, 16, 32, 64, 128, 256, np.inf],
    labels=[
        "1 node",
        "2-8 nodes",
        "9-16 nodes",
        "17-32 nodes",
        "33-64 nodes",
        "65-128 nodes",
        "129-256 nodes",
        "Above 256 nodes"
    ]
)

group_summary = df.groupby(
    "node_allocation_group",
    observed=True
).agg(
    job_count=("job_id", "count"),
    mean_thermal_load_kw=("thermal_load_proxy_kw", "mean"),
    median_thermal_load_kw=("thermal_load_proxy_kw", "median"),
    mean_thermal_energy_kwh=("thermal_energy_proxy_kwh", "mean"),
    median_thermal_energy_kwh=("thermal_energy_proxy_kwh", "median"),
    mean_per_node_load_kw=("thermal_load_per_node_kw", "mean")
).reset_index()

group_summary.to_csv(
    REPORT_DIR / "thermal_proxy_by_allocation.csv",
    index=False
)

# 9. Resource relationship analysis
resource_columns = [
    "thermal_load_proxy_kw",
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "run_time"
]

correlation = df[resource_columns].corr(method="spearman")

correlation.to_csv(
    REPORT_DIR / "thermal_resource_correlations.csv"
)

# 10. Print results
print("\nOVERALL THERMAL LOAD PROXY")
print(summary)

print("\nTHERMAL LOAD BY NODE ALLOCATION")
print(group_summary.to_string(index=False))

print("\nSPEARMAN RESOURCE CORRELATIONS")
print(correlation["thermal_load_proxy_kw"].sort_values(
    ascending=False
))

print("\n" + "=" * 65)
print("THERMAL PROXY ESTIMATION COMPLETED")
print("Output folder:", REPORT_DIR)
print("=" * 65)
