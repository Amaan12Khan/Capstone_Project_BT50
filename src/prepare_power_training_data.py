
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "pm100" / "pm100_job_features.csv"
OUTPUT = ROOT / "data" / "pm100" / "power_training_data.csv"

df = pd.read_csv(INPUT)

print("Original rows:", len(df))

# Use completed jobs with valid node power measurements.
df = df[df["job_state"] == "COMPLETED"].copy()

df = df.dropna(
    subset=[
        "node_power_mean",
        "num_nodes_alloc",
        "num_cores_alloc",
        "num_gpus_alloc",
        "mem_alloc",
        "run_time",
        "start_time",
    ]
)

# Convert timestamp and extract calendar features.
df["start_time"] = pd.to_datetime(
    df["start_time"], utc=True, errors="coerce"
)

df = df.dropna(subset=["start_time"])

df["start_hour"] = df["start_time"].dt.hour
df["start_dayofweek"] = df["start_time"].dt.day_of_week
df["start_month"] = df["start_time"].dt.month

# Initial data-quality flags. Do not silently remove extreme jobs.
df["power_is_extreme"] = (
    df["node_power_mean"] >
    df["node_power_mean"].quantile(0.99)
)

# Keep only columns needed for initial analysis.
features = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "run_time",
    "start_hour",
    "start_dayofweek",
    "start_month",
]

df = df[
    ["job_id"] + features +
    ["node_power_mean", "node_power_max",
     "node_power_count", "power_is_extreme"]
]

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(OUTPUT, index=False)

print("\nPrepared dataset shape:", df.shape)
print("Saved to:", OUTPUT)

print("\nPower target statistics:")
print(df["node_power_mean"].describe())

print("\nExtreme observations:")
print(df["power_is_extreme"].value_counts())

print("\nPrepared dataset successfully.")
