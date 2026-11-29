
import os
import warnings
import joblib
import numpy as np
import pandas as pd

from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore", category=FutureWarning)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "pm100", "power_training_data_v2.csv"
)
REPORT_DIR = os.path.join(BASE_DIR, "reports")
MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# 1. Load data
print("Loading verified chronological dataset...")

df = pd.read_csv(DATA_PATH, parse_dates=["start_time"])
df = df.sort_values(
    "start_time",
    kind="mergesort"
).reset_index(drop=True)

# 2. Features available at job start
# Actual run_time is deliberately excluded.
features = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "start_hour",
    "start_dayofweek",
    "start_month"
]

target = "node_power_mean"

df = df.dropna(subset=features + [target, "start_time"])

X = df[features]
y = df[target]

# 3. Chronological split
split = int(len(df) * 0.80)

X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

print("Dataset:", df.shape)
print("Training samples:", len(X_train))
print("Testing samples:", len(X_test))
print("Training period:", df.start_time.iloc[0], "to", df.start_time.iloc[split - 1])
print("Testing period:", df.start_time.iloc[split], "to", df.start_time.iloc[-1])
print("Features:", features)

# 4. Models
models = {
    "Median Baseline": DummyRegressor(strategy="median"),

    "Random Forest": RandomForestRegressor(
        n_estimators=150,
        max_depth=15,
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
    )
}

try:
    from xgboost import XGBRegressor

    models["XGBoost"] = XGBRegressor(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1
    )
except ImportError:
    print("XGBoost unavailable; skipping.")

# 5. Train and evaluate
results = []
predictions_df = pd.DataFrame({
    "job_id": df["job_id"].iloc[split:].values,
    "start_time": df["start_time"].iloc[split:].values,
    "actual_power": y_test.values
})

best_model = None
best_name = None
best_rmse = float("inf")

for name, model in models.items():
    print("\nTraining:", name)

    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, pred)
    rmse = np.sqrt(mean_squared_error(y_test, pred))
    r2 = r2_score(y_test, pred)

    results.append({
        "Model": name,
        "MAE": mae,
        "RMSE": rmse,
        "R2": r2
    })

    predictions_df[name.replace(" ", "_")] = pred

    print(f"MAE: {mae:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2: {r2:.4f}")

    if name != "Median Baseline" and rmse < best_rmse:
        best_rmse = rmse
        best_model = model
        best_name = name

# 6. Save outputs
results_df = pd.DataFrame(results).sort_values("RMSE")

results_df.to_csv(
    os.path.join(REPORT_DIR, "power_model_results_v2.csv"),
    index=False
)

predictions_df.to_csv(
    os.path.join(REPORT_DIR, "power_model_predictions_v2.csv"),
    index=False
)

if best_model is not None:
    joblib.dump(
        best_model,
        os.path.join(MODEL_DIR, "best_power_model_v2.pkl")
    )

print("\nFINAL MODEL COMPARISON")
print(results_df.to_string(index=False))
print("\nBest model:", best_name)
print("\nVerified chronological experiment completed.")
