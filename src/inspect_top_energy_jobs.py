
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

energy_file = ROOT / "data" / "pm100" / "pm100_job_energy_candidates.csv"
features_file = ROOT / "data" / "pm100" / "pm100_job_features.csv"

output_dir = ROOT / "reports"
output_dir.mkdir(exist_ok=True)

energy = pd.read_csv(energy_file)
features = pd.read_csv(features_file)

# Select top 100 jobs by observed energy
top_energy = energy.nlargest(100, "observed_energy_kwh")

# Select top 100 jobs by energy per allocated node
energy["energy_per_node_kwh"] = (
    energy["observed_energy_kwh"] /
    energy["num_nodes_alloc"].replace(0, pd.NA)
)

top_per_node = energy.nlargest(
    100, "energy_per_node_kwh"
)

# Add job runtime and resource information
feature_columns = [
    "job_id",
    "run_time",
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "node_power_mean",
    "node_power_max",
    "node_power_count"
]

features = features[feature_columns]

top_energy_details = top_energy.merge(
    features,
    on="job_id",
    how="left",
    suffixes=("", "_feature")
)

top_per_node_details = top_per_node.merge(
    features,
    on="job_id",
    how="left",
    suffixes=("", "_feature")
)

top_energy_details.to_csv(
    output_dir / "pm100_top_energy_detailed.csv",
    index=False
)

top_per_node_details.to_csv(
    output_dir / "pm100_top_energy_per_node_detailed.csv",
    index=False
)

print("=" * 65)
print("TOP ENERGY JOB INVESTIGATION")
print("=" * 65)

print("\nTOP 10 BY TOTAL ENERGY")
print(
    top_energy_details[
        [
            "job_id",
            "run_time_seconds",
            "num_nodes_alloc",
            "node_power_mean_w",
            "node_power_max_w",
            "node_power_count",
            "observed_energy_kwh"
        ]
    ].head(10).to_string(index=False)
)

print("\nTOP 10 BY ENERGY PER NODE")
print(
    top_per_node_details[
        [
            "job_id",
            "run_time_seconds",
            "num_nodes_alloc",
            "node_power_mean_w",
            "node_power_max_w",
            "observed_energy_kwh",
            "energy_per_node_kwh"
        ]
    ].head(10).to_string(index=False)
)

print("\nSAVED:")
print("reports/pm100_top_energy_detailed.csv")
print("reports/pm100_top_energy_per_node_detailed.csv")

print("\nINVESTIGATION COMPLETE")
