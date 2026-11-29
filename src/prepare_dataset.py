
from pathlib import Path
import pandas as pd

# Project paths
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

cpu_file = DATA_DIR / "100 FNvs (CPU utilization).csv"
memory_file = DATA_DIR / "100 FNvs (Memory usage).csv"

# 1. Load the datasets
cpu = pd.read_csv(cpu_file)
memory = pd.read_csv(memory_file)

# 2. Clean column names and remove completely empty columns
cpu.columns = cpu.columns.str.strip()
memory.columns = memory.columns.str.strip()

memory = memory.dropna(axis=1, how="all")

# 3. Convert timestamps and measurements to proper data types
cpu["Timestamp"] = pd.to_datetime(
    cpu["Timestamp"], errors="coerce"
)
memory["Timestamp"] = pd.to_datetime(
    memory["Timestamp"], errors="coerce"
)

cpu["CPU usage [%]"] = pd.to_numeric(
    cpu["CPU usage [%]"], errors="coerce"
)
memory["Memory usage [%]"] = pd.to_numeric(
    memory["Memory usage [%]"], errors="coerce"
)

# 4. Remove invalid rows
cpu = cpu.dropna(
    subset=["Node-ID", "Timestamp", "CPU usage [%]"]
)
memory = memory.dropna(
    subset=["Node-ID", "Timestamp", "Memory usage [%]"]
)

# 5. Check for duplicate VM/timestamp records
cpu = cpu.drop_duplicates(subset=["Node-ID", "Timestamp"])
memory = memory.drop_duplicates(subset=["Node-ID", "Timestamp"])

# 6. Merge CPU and memory using VM ID and timestamp
df = pd.merge(
    cpu,
    memory,
    on=["Node-ID", "Timestamp"],
    how="inner",
    validate="one_to_one"
)

# 7. Sort each VM's observations chronologically
df = df.sort_values(
    ["Node-ID", "Timestamp"]
).reset_index(drop=True)

# 8. Basic data validation
print("Merged dataset shape:", df.shape)
print("Unique VMs:", df["Node-ID"].nunique())
print("\nMissing values:\n", df.isnull().sum())
print("\nCPU utilization statistics:\n", df["CPU usage [%]"].describe())
print("\nMemory utilization statistics:\n", df["Memory usage [%]"].describe())

# Save cleaned dataset
clean_path = DATA_DIR / "cleaned_workload.csv"
df.to_csv(clean_path, index=False)

# 9. Create features for next-15-minute CPU prediction
grouped = df.groupby("Node-ID", sort=False)

df["CPU_lag_1"] = grouped["CPU usage [%]"].shift(1)
df["CPU_lag_2"] = grouped["CPU usage [%]"].shift(2)
df["CPU_lag_4"] = grouped["CPU usage [%]"].shift(4)

df["CPU_rolling_mean_4"] = grouped["CPU usage [%]"].transform(
    lambda s: s.rolling(window=4, min_periods=4).mean()
)

df["Memory_lag_1"] = grouped["Memory usage [%]"].shift(1)

# Calendar features
df["hour"] = df["Timestamp"].dt.hour
df["day_of_week"] = df["Timestamp"].dt.dayofweek

# Target: CPU utilization at the next timestamp for the same VM
df["target_next_CPU"] = grouped["CPU usage [%]"].shift(-1)

# Remove rows without enough history or a future target
feature_columns = [
    "CPU usage [%]",
    "CPU_lag_1",
    "CPU_lag_2",
    "CPU_lag_4",
    "CPU_rolling_mean_4",
    "Memory usage [%]",
    "Memory_lag_1",
    "hour",
    "day_of_week",
]

model_df = df.dropna(
    subset=feature_columns + ["target_next_CPU"]
).copy()

# Save model-ready data
model_path = DATA_DIR / "model_ready_workload.csv"
model_df.to_csv(model_path, index=False)

print("\nCleaned dataset saved to:", clean_path)
print("Model-ready dataset saved to:", model_path)
print("Model-ready shape:", model_df.shape)
print("\nModel-ready preview:")
print(model_df[
    ["Node-ID", "Timestamp", "CPU usage [%]",
     "Memory usage [%]", "target_next_CPU"]
].head())
