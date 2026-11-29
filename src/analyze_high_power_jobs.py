
import os
import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "pm100", "power_training_data_v2.csv"
)

PRED_PATH = os.path.join(
    BASE_DIR, "reports", "power_model_predictions_v2.csv"
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")

df = pd.read_csv(DATA_PATH)
pred = pd.read_csv(PRED_PATH)

split = int(len(df) * 0.80)

train = df.iloc[:split].copy()
test = df.iloc[split:].copy()

test["predicted_power"] = pred["XGBoost"].values
test["absolute_error"] = (
    test["node_power_mean"] - test["predicted_power"]
).abs()

# Use training data to define high-power threshold
high_threshold = train["node_power_mean"].quantile(0.90)

test["power_group"] = np.where(
    test["node_power_mean"] > high_threshold,
    "High",
    "Other"
)

print("TRAINING HIGH-POWER THRESHOLD:", high_threshold)

# --------------------------------------------------
# 1. Compare resource distributions
# --------------------------------------------------

resources = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc"
]

print("\nTRAINING RESOURCE STATISTICS")
print(train[resources].describe().round(2).to_string())

print("\nTEST RESOURCE STATISTICS")
print(test[resources].describe().round(2).to_string())

# --------------------------------------------------
# 2. Compare high-power and other jobs
# --------------------------------------------------

print("\nTEST DATA: HIGH-POWER VS OTHER JOBS")

comparison = test.groupby("power_group")[resources + [
    "node_power_mean", "absolute_error"
]].median().round(2)

print(comparison.to_string())

# --------------------------------------------------
# 3. Find resource configurations not seen in training
# --------------------------------------------------

resource_key = resources

train_configs = set(
    map(tuple, train[resource_key].to_numpy())
)

test["configuration_seen_in_train"] = test[
    resource_key
].apply(tuple, axis=1).isin(train_configs)

print("\nTEST CONFIGURATION COVERAGE")
print(
    test["configuration_seen_in_train"]
    .value_counts()
    .to_string()
)

print("\nHIGH-POWER CONFIGURATION COVERAGE")
print(
    test.groupby("power_group")[
        "configuration_seen_in_train"
    ].value_counts().to_string()
)

# --------------------------------------------------
# 4. Largest errors and their resources
# --------------------------------------------------

largest = test.nlargest(30, "absolute_error")

columns = [
    "start_time",
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "node_power_mean",
    "predicted_power",
    "absolute_error",
    "configuration_seen_in_train"
]

print("\nTOP 30 HIGH-ERROR JOBS")
print(largest[columns].to_string(index=False))

largest[columns].to_csv(
    os.path.join(REPORT_DIR, "high_power_error_jobs.csv"),
    index=False
)

# --------------------------------------------------
# 5. Power by allocated node count
# --------------------------------------------------

print("\nPOWER STATISTICS BY NODE COUNT")

node_summary = test.groupby("num_nodes_alloc").agg(
    job_count=("node_power_mean", "size"),
    actual_median=("node_power_mean", "median"),
    actual_max=("node_power_mean", "max"),
    predicted_median=("predicted_power", "median"),
    mean_absolute_error=("absolute_error", "mean")
).sort_values("actual_median", ascending=False)

print(node_summary.head(25).round(2).to_string())

node_summary.to_csv(
    os.path.join(REPORT_DIR, "power_by_node_count.csv")
)

print("\nDiagnostic files saved.")
