
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "pm100" / "power_training_data_v2.csv"
OUT = BASE / "reports" / "allocation_aware"
OUT.mkdir(parents=True, exist_ok=True)

TARGET = "node_power_mean"
FEATURES = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "start_hour",
    "start_dayofweek",
    "start_month"
]

print("=" * 70)
print("ALLOCATION-AWARE POWER MODEL EXPERIMENT")
print("=" * 70)

df = pd.read_csv(DATA)
df["start_time"] = pd.to_datetime(df["start_time"], utc=True)

for col in FEATURES + [TARGET]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=["start_time"] + FEATURES + [TARGET])
df = df[df[TARGET] > 0].copy()
df = df.sort_values("start_time", kind="mergesort").reset_index(drop=True)

# Allocation groups
df["allocation_group"] = pd.cut(
    df["num_nodes_alloc"],
    bins=[0, 1, 8, 16, 32, 64, 128, 256, np.inf],
    labels=[
        "1 node", "2-8 nodes", "9-16 nodes", "17-32 nodes",
        "33-64 nodes", "65-128 nodes", "129-256 nodes",
        "Above 256 nodes"
    ]
)

# Split by unique timestamps to prevent identical timestamps
# from appearing on both sides of the split.
unique_times = np.sort(df["start_time"].unique())
cutoff_index = int(len(unique_times) * 0.80)
cutoff_time = pd.Timestamp(unique_times[cutoff_index])

train = df[df["start_time"] < cutoff_time].copy()
test = df[df["start_time"] >= cutoff_time].copy()

print("\nSplit cutoff:", cutoff_time)
print("Train rows:", len(train))
print("Test rows:", len(test))
print("Train max time:", train["start_time"].max())
print("Test min time:", test["start_time"].min())

X_train = train[FEATURES]
y_train = train[TARGET]

X_test = test[FEATURES]
y_test = test[TARGET]

def make_model():
    return XGBRegressor(
        n_estimators=450,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        reg_lambda=3,
        objective="reg:squarederror",
        tree_method="hist",
        random_state=42,
        n_jobs=2
    )

def metrics(name, actual, predicted):
    predicted = np.maximum(np.asarray(predicted), 0)
    return {
        "Model": name,
        "Jobs": len(actual),
        "MAE_kW": mean_absolute_error(actual, predicted) / 1000,
        "RMSE_kW": np.sqrt(
            mean_squared_error(actual, predicted)
        ) / 1000,
        "R2": r2_score(actual, predicted)
        if len(actual) > 1 else np.nan
    }

results = []
prediction_parts = []

# 1. Global model
global_model = make_model()
global_model.fit(X_train, y_train)
global_pred = global_model.predict(X_test)

results.append(metrics("Global XGBoost", y_test, global_pred))

prediction_parts.append(pd.DataFrame({
    "job_id": test["job_id"].values,
    "start_time": test["start_time"].values,
    "allocation_group": test["allocation_group"].astype(str).values,
    "actual_power_w": y_test.values,
    "model": "Global XGBoost",
    "predicted_power_w": global_pred
}))

# 2. Group median baseline
group_medians = train.groupby(
    "allocation_group",
    observed=True
)[TARGET].median()

fallback_median = train[TARGET].median()

group_median_pred = test["allocation_group"].map(
    group_medians
).fillna(fallback_median).values

results.append(
    metrics("Allocation-group median", y_test, group_median_pred)
)

prediction_parts.append(pd.DataFrame({
    "job_id": test["job_id"].values,
    "start_time": test["start_time"].values,
    "allocation_group": test["allocation_group"].astype(str).values,
    "actual_power_w": y_test.values,
    "model": "Allocation-group median",
    "predicted_power_w": group_median_pred
}))

# 3. Separate model for one-node vs multi-node jobs
train["model_group"] = np.where(
    train["num_nodes_alloc"] == 1, "one_node", "multi_node"
)
test["model_group"] = np.where(
    test["num_nodes_alloc"] == 1, "one_node", "multi_node"
)

separate_predictions = np.full(len(test), np.nan)

for group in ["one_node", "multi_node"]:
    train_mask = train["model_group"] == group
    test_mask = test["model_group"] == group

    group_train = train.loc[train_mask]
    group_test = test.loc[test_mask]

    print(f"\n{group}: train={len(group_train)}, test={len(group_test)}")

    if len(group_train) < 100 or len(group_test) == 0:
        print("Insufficient data; using global model for this group.")
        separate_predictions[test_mask.values] = global_pred[test_mask.values]
        continue

    model = make_model()
    model.fit(
        group_train[FEATURES],
        group_train[TARGET]
    )

    group_pred = model.predict(group_test[FEATURES])
    separate_predictions[test_mask.values] = group_pred

results.append(
    metrics("Separate one/multi-node XGBoost", y_test, separate_predictions)
)

prediction_parts.append(pd.DataFrame({
    "job_id": test["job_id"].values,
    "start_time": test["start_time"].values,
    "allocation_group": test["allocation_group"].astype(str).values,
    "actual_power_w": y_test.values,
    "model": "Separate one/multi-node XGBoost",
    "predicted_power_w": separate_predictions
}))

# 4. Detailed metrics by allocation group
predictions = pd.concat(prediction_parts, ignore_index=True)
group_results = []

for (group, model_name), part in predictions.groupby(
    ["allocation_group", "model"]
):
    if len(part) < 2:
        continue

    group_results.append(
        metrics(model_name, part["actual_power_w"], part["predicted_power_w"])
        | {"Allocation_Group": group}
    )

results_df = pd.DataFrame(results).sort_values("RMSE_kW")
group_df = pd.DataFrame(group_results)

results_df.to_csv(OUT / "overall_model_comparison.csv", index=False)
group_df.to_csv(OUT / "allocation_group_model_comparison.csv", index=False)
predictions.to_csv(OUT / "allocation_aware_predictions.csv", index=False)

joblib.dump(global_model, BASE / "models" / "allocation_aware_global_xgb.pkl")

print("\nOVERALL MODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nALLOCATION GROUP COMPARISON")
print(
    group_df.sort_values(
        ["Allocation_Group", "RMSE_kW"]
    ).to_string(index=False)
)

print("\nReports saved to:", OUT)
print("=" * 70)
print("EXPERIMENT COMPLETED")
print("=" * 70)
