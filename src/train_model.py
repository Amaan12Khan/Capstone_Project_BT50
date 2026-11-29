
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------
PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

data_path = DATA_DIR / "cleaned_workload.csv"

# --------------------------------------------------
# 2. Load and inspect the cleaned data
# --------------------------------------------------
df = pd.read_csv(data_path, parse_dates=["Timestamp"])
df = df.sort_values(["Node-ID", "Timestamp"]).reset_index(drop=True)

cpu_col = "CPU usage [%]"
memory_col = "Memory usage [%]"

print("Initial rows:", len(df))
print("Unique VMs:", df["Node-ID"].nunique())

# Report suspicious values; do not silently modify them.
print("\nCPU values outside 0-100:",
      int((~df[cpu_col].between(0, 100)).sum()))

print("Memory values outside 0-100:",
      int((~df[memory_col].between(0, 100)).sum()))

# --------------------------------------------------
# 3. Create time-series features separately per VM
# --------------------------------------------------
grouped = df.groupby("Node-ID", sort=False)

df["CPU_lag_1"] = grouped[cpu_col].shift(1)
df["CPU_lag_2"] = grouped[cpu_col].shift(2)
df["CPU_lag_4"] = grouped[cpu_col].shift(4)
df["Memory_lag_1"] = grouped[memory_col].shift(1)

df["CPU_rolling_mean_4"] = grouped[cpu_col].transform(
    lambda s: s.rolling(4, min_periods=4).mean()
)

df["hour"] = df["Timestamp"].dt.hour
df["day_of_week"] = df["Timestamp"].dt.day_of_week

# Target is the next CPU measurement for the same VM.
df["target_next_CPU"] = grouped[cpu_col].shift(-1)

# Validate that the target really is 15 minutes ahead.
next_timestamp = grouped["Timestamp"].shift(-1)
valid_next = next_timestamp.eq(
    df["Timestamp"] + pd.Timedelta(minutes=15)
)

# Validate the temporal spacing used by the lag features.
previous_1 = grouped["Timestamp"].shift(1)
previous_2 = grouped["Timestamp"].shift(2)
previous_4 = grouped["Timestamp"].shift(4)

valid_history = (
    previous_1.eq(df["Timestamp"] - pd.Timedelta(minutes=15))
    & previous_2.eq(df["Timestamp"] - pd.Timedelta(minutes=30))
    & previous_4.eq(df["Timestamp"] - pd.Timedelta(minutes=60))
)

feature_columns = [
    cpu_col,
    "CPU_lag_1",
    "CPU_lag_2",
    "CPU_lag_4",
    "CPU_rolling_mean_4",
    memory_col,
    "Memory_lag_1",
    "hour",
    "day_of_week",
]

df = df.loc[valid_next & valid_history].copy()
df = df.dropna(subset=feature_columns + ["target_next_CPU"])

print("\nRows with valid 15-minute history and target:", len(df))

if len(df) < 100:
    raise ValueError("Too few valid rows. Check timestamps and dataset format.")

# --------------------------------------------------
# 4. Chronological train/test split
# --------------------------------------------------
timestamps = np.sort(df["Timestamp"].unique())
cutoff_index = int(len(timestamps) * 0.80)
cutoff_index = min(max(cutoff_index, 1), len(timestamps) - 1)
cutoff_time = timestamps[cutoff_index]

train = df[df["Timestamp"] < cutoff_time].copy()
test = df[df["Timestamp"] >= cutoff_time].copy()

X_train = train[feature_columns]
y_train = train["target_next_CPU"]

X_test = test[feature_columns]
y_test = test["target_next_CPU"]

print("Training rows:", len(train))
print("Testing rows:", len(test))
print("Test period starts:", test["Timestamp"].min())

# --------------------------------------------------
# 5. Baseline: next CPU equals current CPU
# --------------------------------------------------
baseline_predictions = X_test[cpu_col].to_numpy()

# --------------------------------------------------
# 6. Train Random Forest
# --------------------------------------------------
model = RandomForestRegressor(
    n_estimators=100,
    max_depth=18,
    min_samples_leaf=2,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest...")
model.fit(X_train, y_train)

predictions = model.predict(X_test)

# --------------------------------------------------
# 7. Evaluate both approaches
# --------------------------------------------------
def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }

results = pd.DataFrame(
    [
        calculate_metrics(y_test, baseline_predictions),
        calculate_metrics(y_test, predictions),
    ],
    index=["Persistence Baseline", "Random Forest"]
)

print("\nEvaluation results (CPU utilization percentage points):")
print(results.round(4))

# Save results and trained model.
results.to_csv(REPORT_DIR / "cpu_prediction_results.csv")

joblib.dump(
    {
        "model": model,
        "feature_columns": feature_columns,
        "target": "target_next_CPU",
        "prediction_horizon_minutes": 15,
    },
    MODEL_DIR / "cpu_random_forest.joblib"
)

# Save a sample of predictions for later analysis.
prediction_output = test[
    ["Node-ID", "Timestamp", "target_next_CPU"]
].copy()

prediction_output["baseline_prediction"] = baseline_predictions
prediction_output["random_forest_prediction"] = predictions

prediction_output.to_csv(
    REPORT_DIR / "cpu_prediction_sample.csv",
    index=False
)

print("\nSaved model: models/cpu_random_forest.joblib")
print("Saved metrics: reports/cpu_prediction_results.csv")
print("Saved sample: reports/cpu_prediction_sample.csv")
print("\nTraining and evaluation completed.")
