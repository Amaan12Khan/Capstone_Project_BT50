
import os
import warnings
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

warnings.filterwarnings("ignore")

# ==========================================================
# 1. PATHS
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "pm100",
    "power_training_data_v2.csv"
)

PRED_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "allocation_aware",
    "allocation_aware_predictions.csv"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "reports",
    "per_node_power_model"
)

os.makedirs(REPORT_DIR, exist_ok=True)

# ==========================================================
# 2. LOAD DATA
# ==========================================================

print("=" * 70)
print("PER-NODE POWER PREDICTION EXPERIMENT")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
baseline_predictions = pd.read_csv(PRED_PATH)

df["start_time"] = pd.to_datetime(
    df["start_time"], utc=True
)

baseline_predictions["start_time"] = pd.to_datetime(
    baseline_predictions["start_time"], utc=True
)

df = df.sort_values(
    "start_time",
    kind="mergesort"
).reset_index(drop=True)

print("\nDataset shape:", df.shape)

# ==========================================================
# 3. CHRONOLOGICAL TRAIN-TEST SPLIT
# ==========================================================

unique_times = np.sort(
    df["start_time"].dropna().unique()
)

cutoff_index = int(len(unique_times) * 0.80)

cutoff_time = pd.Timestamp(
    unique_times[cutoff_index]
)

train = df[
    df["start_time"] < cutoff_time
].copy()

test = df[
    df["start_time"] >= cutoff_time
].copy()

print("\nTRAINING JOBS:", len(train))
print("TEST JOBS:", len(test))
print("CUTOFF TIME:", cutoff_time)

# ==========================================================
# 4. PREPARE PER-NODE TARGET
# ==========================================================

train = train[
    train["num_nodes_alloc"] > 0
].copy()

test = test[
    test["num_nodes_alloc"] > 0
].copy()

train["power_per_node"] = (
    train["node_power_mean"] /
    train["num_nodes_alloc"]
)

test["power_per_node"] = (
    test["node_power_mean"] /
    test["num_nodes_alloc"]
)

print("\nPER-NODE POWER TARGET STATISTICS")

print(
    train["power_per_node"]
    .describe()
    .round(3)
    .to_string()
)

# ==========================================================
# 5. FEATURES
# ==========================================================

# run_time is intentionally excluded because it is known
# only after job completion.

features = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "start_hour",
    "start_dayofweek",
    "start_month"
]

X_train = train[features].copy()
X_test = test[features].copy()

y_train = train["power_per_node"].copy()
y_test = test["power_per_node"].copy()

# ==========================================================
# 6. TRAIN PER-NODE XGBOOST
# ==========================================================

print("\nTraining per-node XGBoost model...")

model = XGBRegressor(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    reg_alpha=0.1,
    reg_lambda=1.5,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

model.fit(
    X_train,
    y_train,
    verbose=False
)

print("Per-node model training completed.")

# ==========================================================
# 7. PREDICT PER-NODE AND TOTAL POWER
# ==========================================================

predicted_per_node = model.predict(X_test)

# Power cannot be negative.
predicted_per_node = np.maximum(
    predicted_per_node,
    0
)

predicted_total_power = (
    predicted_per_node *
    test["num_nodes_alloc"].to_numpy()
)

actual_total_power = (
    test["node_power_mean"].to_numpy()
)

# ==========================================================
# 8. LOAD EXISTING GLOBAL XGBOOST BASELINE
# ==========================================================

baseline = baseline_predictions[
    baseline_predictions["model"].str.strip()
    == "Global XGBoost"
][
    ["job_id", "predicted_power_w", "actual_power_w"]
].copy()

if baseline["job_id"].duplicated().any():
    raise ValueError(
        "Duplicate job IDs in global XGBoost predictions."
    )

comparison_data = test[
    ["job_id", "start_time", "num_nodes_alloc", "node_power_mean"]
].copy()

comparison_data = comparison_data.merge(
    baseline,
    on="job_id",
    how="left",
    validate="one_to_one"
)

if comparison_data["predicted_power_w"].isna().any():
    raise ValueError(
        "Some test jobs do not have baseline predictions."
    )

if not np.allclose(
    comparison_data["node_power_mean"],
    comparison_data["actual_power_w"],
    atol=0.01
):
    raise ValueError(
        "Actual power mismatch between baseline and dataset."
    )

baseline_predicted_power = (
    comparison_data["predicted_power_w"].to_numpy()
)

# ==========================================================
# 9. EVALUATION FUNCTION
# ==========================================================

def calculate_metrics(actual, predicted):

    return {
        "MAE_W": mean_absolute_error(actual, predicted),
        "RMSE_W": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }


# ==========================================================
# 10. OVERALL MODEL COMPARISON
# ==========================================================

baseline_metrics = calculate_metrics(
    actual_total_power,
    baseline_predicted_power
)

per_node_metrics = calculate_metrics(
    actual_total_power,
    predicted_total_power
)

results = pd.DataFrame([
    {
        "Model": "Global XGBoost Baseline",
        **baseline_metrics
    },
    {
        "Model": "Per-Node XGBoost",
        **per_node_metrics
    }
])

print("\n" + "=" * 70)
print("OVERALL MODEL COMPARISON")
print("=" * 70)

print(results.round(4).to_string(index=False))

results.to_csv(
    os.path.join(
        REPORT_DIR,
        "overall_model_comparison.csv"
    ),
    index=False
)

# ==========================================================
# 11. NODE ALLOCATION GROUP COMPARISON
# ==========================================================

allocation_groups = [
    (1, 1, "1 node"),
    (2, 8, "2-8 nodes"),
    (9, 16, "9-16 nodes"),
    (17, 32, "17-32 nodes"),
    (33, 64, "33-64 nodes"),
    (65, 128, "65-128 nodes"),
    (129, 256, "129-256 nodes")
]

group_results = []

for lower, upper, label in allocation_groups:

    mask = (
        (test["num_nodes_alloc"] >= lower) &
        (test["num_nodes_alloc"] <= upper)
    )

    if mask.sum() == 0:
        continue

    actual = actual_total_power[mask.to_numpy()]

    baseline_group_pred = (
        baseline_predicted_power[mask.to_numpy()]
    )

    per_node_group_pred = (
        predicted_total_power[mask.to_numpy()]
    )

    baseline_group_metrics = calculate_metrics(
        actual,
        baseline_group_pred
    )

    per_node_group_metrics = calculate_metrics(
        actual,
        per_node_group_pred
    )

    group_results.append({
        "Allocation_Group": label,
        "Jobs": int(mask.sum()),
        "Baseline_MAE_W": baseline_group_metrics["MAE_W"],
        "PerNode_MAE_W": per_node_group_metrics["MAE_W"],
        "Baseline_RMSE_W": baseline_group_metrics["RMSE_W"],
        "PerNode_RMSE_W": per_node_group_metrics["RMSE_W"],
        "Baseline_R2": baseline_group_metrics["R2"],
        "PerNode_R2": per_node_group_metrics["R2"]
    })

group_results = pd.DataFrame(group_results)

print("\n" + "=" * 70)
print("ALLOCATION GROUP MODEL COMPARISON")
print("=" * 70)

print(group_results.round(4).to_string(index=False))

group_results.to_csv(
    os.path.join(
        REPORT_DIR,
        "allocation_group_comparison.csv"
    ),
    index=False
)

# ==========================================================
# 12. POWER RANGE COMPARISON
# ==========================================================

power_ranges = [
    (0, 1000, "0-1 kW"),
    (1000, 5000, "1-5 kW"),
    (5000, 10000, "5-10 kW"),
    (10000, 25000, "10-25 kW"),
    (25000, 50000, "25-50 kW"),
    (50000, 100000, "50-100 kW"),
    (100000, np.inf, "Above 100 kW")
]

range_results = []

for lower, upper, label in power_ranges:

    mask = (
        (actual_total_power >= lower) &
        (actual_total_power < upper)
    )

    if mask.sum() == 0:
        continue

    actual = actual_total_power[mask]

    baseline_group = baseline_predicted_power[mask]
    per_node_group = predicted_total_power[mask]

    range_results.append({
        "Power_Range": label,
        "Jobs": int(mask.sum()),
        "Baseline_MAE_W": mean_absolute_error(
            actual, baseline_group
        ),
        "PerNode_MAE_W": mean_absolute_error(
            actual, per_node_group
        ),
        "Baseline_Bias_W": np.mean(
            baseline_group - actual
        ),
        "PerNode_Bias_W": np.mean(
            per_node_group - actual
        )
    })

range_results = pd.DataFrame(range_results)

print("\n" + "=" * 70)
print("POWER RANGE COMPARISON")
print("=" * 70)

print(range_results.round(3).to_string(index=False))

range_results.to_csv(
    os.path.join(
        REPORT_DIR,
        "power_range_comparison.csv"
    ),
    index=False
)

# ==========================================================
# 13. SAVE ALL TEST PREDICTIONS
# ==========================================================

predictions = pd.DataFrame({
    "job_id": test["job_id"].to_numpy(),
    "start_time": test["start_time"].to_numpy(),
    "num_nodes_alloc": test["num_nodes_alloc"].to_numpy(),
    "actual_total_power_w": actual_total_power,
    "actual_power_per_node_w": test[
        "power_per_node"
    ].to_numpy(),
    "predicted_power_per_node_w": predicted_per_node,
    "per_node_predicted_total_power_w": predicted_total_power,
    "global_xgboost_predicted_power_w": baseline_predicted_power
})

predictions["per_node_absolute_error_w"] = (
    predictions["actual_total_power_w"] -
    predictions["per_node_predicted_total_power_w"]
).abs()

predictions["baseline_absolute_error_w"] = (
    predictions["actual_total_power_w"] -
    predictions["global_xgboost_predicted_power_w"]
).abs()

predictions.to_csv(
    os.path.join(
        REPORT_DIR,
        "per_node_power_predictions.csv"
    ),
    index=False
)

# ==========================================================
# 14. FEATURE IMPORTANCE
# ==========================================================

importance = pd.DataFrame({
    "Feature": features,
    "Importance": model.feature_importances_
}).sort_values(
    "Importance",
    ascending=False
)

print("\nFEATURE IMPORTANCE")
print(importance.round(5).to_string(index=False))

importance.to_csv(
    os.path.join(
        REPORT_DIR,
        "per_node_feature_importance.csv"
    ),
    index=False
)

# ==========================================================
# 15. SAVE MODEL
# ==========================================================

import joblib

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "per_node_power_xgboost.pkl"
)

joblib.dump(model, MODEL_PATH)

# ==========================================================
# 16. FINAL SUMMARY
# ==========================================================

baseline_mae = baseline_metrics["MAE_W"]
per_node_mae = per_node_metrics["MAE_W"]

improvement = (
    (baseline_mae - per_node_mae) /
    baseline_mae
) * 100

print("\n" + "=" * 70)
print("FINAL EXPERIMENT SUMMARY")
print("=" * 70)

print(f"Baseline MAE: {baseline_mae:.2f} W")
print(f"Per-Node MAE: {per_node_mae:.2f} W")
print(f"MAE improvement: {improvement:.2f}%")

if improvement > 0:
    print("Per-node model improved overall MAE.")
else:
    print("Per-node model did not improve overall MAE.")

print("\nMODEL SAVED:")
print(MODEL_PATH)

print("\nREPORT DIRECTORY:")
print(REPORT_DIR)

print("\nGENERATED FILES:")

for filename in sorted(os.listdir(REPORT_DIR)):
    print("-", filename)

print("\nEXPERIMENT COMPLETED SUCCESSFULLY.")
