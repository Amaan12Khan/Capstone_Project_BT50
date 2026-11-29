
import os
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_PATH = os.path.join(
    BASE_DIR, "data", "pm100", "pm100_job_features.csv"
)

OUTPUT_PATH = os.path.join(
    BASE_DIR, "data", "pm100", "power_training_data_v2.csv"
)

print("Loading original PM100 job features...")

df = pd.read_csv(INPUT_PATH)

df["start_time"] = pd.to_datetime(
    df["start_time"], errors="coerce", utc=True
)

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

df = df[df["job_state"] == "COMPLETED"].copy()

df["start_hour"] = df["start_time"].dt.hour
df["start_dayofweek"] = df["start_time"].dt.day_of_week
df["start_month"] = df["start_time"].dt.month

required = features + ["node_power_mean", "start_time"]

df = df.dropna(subset=required)

# Ensure genuine chronological ordering
df = df.sort_values("start_time").reset_index(drop=True)

# Preserve timestamps for chronological evaluation
columns = [
    "job_id",
    "start_time",
] + features + [
    "node_power_mean",
    "node_power_max",
    "node_power_count",
]

df = df[columns]

df.to_csv(OUTPUT_PATH, index=False)

print("\nPrepared dataset:", df.shape)
print("First timestamp:", df["start_time"].min())
print("Last timestamp:", df["start_time"].max())

split = int(len(df) * 0.8)

print("\nTraining period:")
print(df["start_time"].iloc[0], "to", df["start_time"].iloc[split - 1])

print("\nTesting period:")
print(df["start_time"].iloc[split], "to", df["start_time"].iloc[-1])

print("\nSaved:", OUTPUT_PATH)
