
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

print("Loading datasets...")

df = pd.read_csv(DATA_PATH)
pred = pd.read_csv(PRED_PATH)

# --------------------------------------------------
# 1. Check required columns
# --------------------------------------------------

required_data = [
    "job_id", "start_time", "num_nodes_alloc",
    "num_cores_alloc", "num_gpus_alloc", "mem_alloc",
    "node_power_mean", "node_power_max", "node_power_count"
]

required_pred = ["job_id", "actual_power", "XGBoost"]

missing_data = [c for c in required_data if c not in df.columns]
missing_pred = [c for c in required_pred if c not in pred.columns]

if missing_data or missing_pred:
    raise ValueError(
        f"Missing data columns: {missing_data}; "
        f"Missing prediction columns: {missing_pred}"
    )

# --------------------------------------------------
# 2. Match predictions using job_id
# --------------------------------------------------

if df["job_id"].duplicated().any():
    raise ValueError("Duplicate job IDs in dataset.")

if pred["job_id"].duplicated().any():
    raise ValueError("Duplicate job IDs in prediction file.")

test = df.merge(
    pred[["job_id", "actual_power", "XGBoost"]],
    on="job_id",
    how="inner",
    validate="one_to_one"
)

print("\nPREDICTION ALIGNMENT CHECK")

print("Dataset test rows:", len(pred))
print("Matched jobs:", len(test))

actual_match = np.allclose(
    test["node_power_mean"].to_numpy(),
    test["actual_power"].to_numpy()
)

print("Actual target matches:", actual_match)

if len(test) != len(pred) or not actual_match:
    raise ValueError(
        "Prediction alignment failed. Do not trust anomaly results."
    )

# --------------------------------------------------
# 3. Calculate prediction errors
# --------------------------------------------------

test["predicted_power"] = test["XGBoost"]

test["error"] = (
    test["predicted_power"] - test["node_power_mean"]
)

test["absolute_error"] = test["error"].abs()

# --------------------------------------------------
# 4. Largest prediction errors
# --------------------------------------------------

columns = [
    "job_id", "start_time",
    "num_nodes_alloc", "num_cores_alloc",
    "num_gpus_alloc", "mem_alloc",
    "node_power_mean", "node_power_max",
    "node_power_count", "predicted_power",
    "absolute_error"
]

largest = test.nlargest(30, "absolute_error")

print("\nTOP 30 ANOMALOUS JOBS")
print(largest[columns].to_string(index=False))

largest[columns].to_csv(
    os.path.join(REPORT_DIR, "power_anomalies_with_job_ids.csv"),
    index=False
)

# --------------------------------------------------
# 5. Repeated resource configurations
# --------------------------------------------------

resources = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc"
]

grouped = test.groupby(resources).agg(
    job_count=("job_id", "count"),
    power_min=("node_power_mean", "min"),
    power_median=("node_power_mean", "median"),
    power_max=("node_power_mean", "max"),
    power_std=("node_power_mean", "std")
).reset_index()

grouped = grouped[grouped["job_count"] >= 5].copy()

grouped["power_range"] = (
    grouped["power_max"] - grouped["power_min"]
)

grouped = grouped.sort_values(
    "power_range", ascending=False
)

print("\nPOWER VARIATION BY RESOURCE CONFIGURATION")
print(grouped.head(20).round(2).to_string(index=False))

grouped.to_csv(
    os.path.join(REPORT_DIR, "power_configuration_variation.csv"),
    index=False
)

# --------------------------------------------------
# 6. Large-node job analysis
# --------------------------------------------------

large_jobs = test[test["num_nodes_alloc"] >= 64]

print("\n64+ NODE JOB SUMMARY")

print(
    large_jobs[
        resources + [
            "node_power_mean",
            "node_power_max",
            "node_power_count",
            "predicted_power"
        ]
    ].describe().round(2).to_string()
)

# --------------------------------------------------
# 7. Save full diagnostic data
# --------------------------------------------------

test.to_csv(
    os.path.join(REPORT_DIR, "verified_power_anomaly_analysis.csv"),
    index=False
)

print("\nAll diagnostics saved successfully.")
