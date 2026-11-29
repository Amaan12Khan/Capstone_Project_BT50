
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

MODELS.mkdir(exist_ok=True)
REPORTS.mkdir(exist_ok=True)

# 1. Load the original cleaned data
df = pd.read_csv(
    DATA / "cleaned_workload.csv",
    parse_dates=["Timestamp"]
)
df = df.sort_values(["Node-ID", "Timestamp"]).reset_index(drop=True)

cpu = "CPU usage [%]"
memory = "Memory usage [%]"

# 2. Report suspicious memory values
invalid_memory = ~df[memory].between(0, 100)
print("Memory values outside 0-100:", int(invalid_memory.sum()))

# Keep original values for this experiment; do not silently clip.
# 3. Build features independently for each VM
g = df.groupby("Node-ID", sort=False)

for lag in (1, 2, 4, 8):
    df[f"cpu_lag_{lag}"] = g[cpu].shift(lag)

df["memory_lag_1"] = g[memory].shift(1)

df["cpu_mean_4"] = g[cpu].transform(
    lambda s: s.rolling(4, min_periods=4).mean()
)
df["cpu_std_4"] = g[cpu].transform(
    lambda s: s.rolling(4, min_periods=4).std()
)
df["cpu_mean_8"] = g[cpu].transform(
    lambda s: s.rolling(8, min_periods=8).mean()
)

df["hour"] = df["Timestamp"].dt.hour
df["day_of_week"] = df["Timestamp"].dt.day_of_week

# Future target and its timestamp
df["target"] = g[cpu].shift(-1)
df["target_timestamp"] = g["Timestamp"].shift(-1)

# Require consecutive 15-minute observations.
previous_times = [
    g["Timestamp"].shift(k) for k in (1, 2, 4, 8)
]

valid_history = (
    previous_times[0].eq(df["Timestamp"] - pd.Timedelta(minutes=15))
    & previous_times[1].eq(df["Timestamp"] - pd.Timedelta(minutes=30))
    & previous_times[2].eq(df["Timestamp"] - pd.Timedelta(minutes=60))
    & previous_times[3].eq(df["Timestamp"] - pd.Timedelta(minutes=120))
)

valid_target = df["target_timestamp"].eq(
    df["Timestamp"] + pd.Timedelta(minutes=15)
)

# Rename columns to XGBoost-compatible feature names
df = df.rename(columns={
    "CPU usage [%]": "cpu_usage",
    "Memory usage [%]": "memory_usage",
})

cpu = "cpu_usage"
memory = "memory_usage"

features = [
    cpu,
    "cpu_lag_1",
    "cpu_lag_2",
    "cpu_lag_4",
    "cpu_lag_8",
    "cpu_mean_4",
    "cpu_std_4",
    "cpu_mean_8",
    memory,
    "memory_lag_1",
    "hour",
    "day_of_week",
]

df = df.loc[valid_history & valid_target].dropna(
    subset=features + ["target"]
).copy()

# 4. Chronological split
unique_times = np.sort(df["Timestamp"].unique())
cutoff = unique_times[int(len(unique_times) * 0.80)]

# Crucially, training labels must also occur before the cutoff.
train = df[
    (df["Timestamp"] < cutoff)
    & (df["target_timestamp"] < cutoff)
].copy()

test = df[df["Timestamp"] >= cutoff].copy()

X_train, y_train = train[features], train["target"]
X_test, y_test = test[features], test["target"]

print("\nTraining rows:", len(train))
print("Testing rows:", len(test))
print("Test begins:", test["Timestamp"].min())

# 5. Models
models = {
    "Random Forest": RandomForestRegressor(
        n_estimators=200,
        max_depth=18,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),
    "HistGradientBoosting": HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.08,
        max_leaf_nodes=31,
        l2_regularization=1.0,
        random_state=42
    ),
    "XGBoost": XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=2.0,
        objective="reg:squarederror",
        eval_metric="rmse",
        random_state=42,
        n_jobs=-1
    )
}

predictions = {
    "Persistence": X_test[cpu].to_numpy()
}

# 6. Train and predict
for name, model in models.items():
    print(f"\nTraining {name}...")
    model.fit(X_train, y_train)
    predictions[name] = model.predict(X_test)

    joblib.dump(model, MODELS / f"{name.lower().replace(' ', '_')}.joblib")

# 7. Evaluate overall and high-workload performance
actual = y_test.to_numpy()
high_mask = actual >= 10

rows = []

for name, pred in predictions.items():
    row = {
        "Model": name,
        "MAE": mean_absolute_error(actual, pred),
        "RMSE": np.sqrt(mean_squared_error(actual, pred)),
        "R2": r2_score(actual, pred),
        "High_load_samples": int(high_mask.sum()),
    }

    if high_mask.any():
        row["High_load_MAE"] = mean_absolute_error(
            actual[high_mask], pred[high_mask]
        )
        row["High_load_RMSE"] = np.sqrt(
            mean_squared_error(actual[high_mask], pred[high_mask])
        )
    else:
        row["High_load_MAE"] = np.nan
        row["High_load_RMSE"] = np.nan

    # Workload-spike detection metrics at the 10% threshold.
    predicted_high = pred >= 10
    tp = int(np.sum(predicted_high & high_mask))
    fp = int(np.sum(predicted_high & ~high_mask))
    fn = int(np.sum(~predicted_high & high_mask))

    row["High_load_precision"] = tp / (tp + fp) if tp + fp else 0.0
    row["High_load_recall"] = tp / (tp + fn) if tp + fn else 0.0

    rows.append(row)

results = pd.DataFrame(rows).set_index("Model")
results.to_csv(REPORTS / "benchmark_results.csv")

# Save individual test predictions for error analysis
prediction_output = test[
    ["Node-ID", "Timestamp", "target"]
].copy()

prediction_output = prediction_output.rename(
    columns={"target": "actual_CPU"}
)

prediction_output["persistence_prediction"] = (
    predictions["Persistence"]
)
prediction_output["random_forest_prediction"] = (
    predictions["Random Forest"]
)
prediction_output["hist_gradient_boosting_prediction"] = (
    predictions["HistGradientBoosting"]
)
prediction_output["xgboost_prediction"] = (
    predictions["XGBoost"]
)

prediction_output.to_csv(
    REPORTS / "test_predictions.csv",
    index=False
)

# Evaluate errors by actual workload category
prediction_output["workload_category"] = pd.cut(
    prediction_output["actual_CPU"],
    bins=[-0.001, 1, 10, 30, float("inf")],
    labels=["Low", "Normal", "High", "Extreme"],
    right=False
)

segment_rows = []

model_columns = {
    "Persistence": "persistence_prediction",
    "Random Forest": "random_forest_prediction",
    "HistGradientBoosting": "hist_gradient_boosting_prediction",
    "XGBoost": "xgboost_prediction",
}

for category, group in prediction_output.groupby(
    "workload_category", observed=True
):
    for model_name, prediction_column in model_columns.items():
        actual = group["actual_CPU"]
        predicted = group[prediction_column]

        segment_rows.append({
            "Workload": str(category),
            "Model": model_name,
            "Samples": len(group),
            "MAE": mean_absolute_error(actual, predicted),
            "RMSE": np.sqrt(
                mean_squared_error(actual, predicted)
            ),
        })

segment_results = pd.DataFrame(segment_rows)
segment_results.to_csv(
    REPORTS / "workload_segment_results.csv",
    index=False
)

print("\n=== Error by workload category ===")
print(segment_results.round(4).to_string(index=False))

print("\nSaved test predictions:", REPORTS / "test_predictions.csv")
print(
    "Saved workload analysis:",
    REPORTS / "workload_segment_results.csv"
)


print("\n=== Benchmark results ===")
print(results.round(4).to_string())
print("\nSaved results:", REPORTS / "benchmark_results.csv")
print("Saved models in:", MODELS)
