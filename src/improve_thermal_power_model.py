
from pathlib import Path
import warnings
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_FILE = BASE_DIR / "data" / "pm100" / "power_training_data_v2.csv"
OUTPUT_DIR = BASE_DIR / "reports" / "model_improvement"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "node_power_mean"

print("=" * 70)
print("THERMAL / POWER MODEL IMPROVEMENT EXPERIMENT")
print("=" * 70)

# ---------------------------------------------------------
# 1. Load and chronologically sort data
# ---------------------------------------------------------
df = pd.read_csv(DATA_FILE)

required = [
    "start_time",
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "start_hour",
    "start_dayofweek",
    "start_month",
    TARGET
]

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing columns: {missing}")

df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")

for col in required:
    if col != "start_time":
        df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=required).copy()
df = df.sort_values("start_time", kind="mergesort").reset_index(drop=True)

# Keep physically meaningful target values
df = df[df[TARGET] > 0].copy()

print("\nValid rows:", len(df))

# ---------------------------------------------------------
# 2. Chronological train/test split
# ---------------------------------------------------------
split_index = int(len(df) * 0.80)

train_df = df.iloc[:split_index].copy()
test_df = df.iloc[split_index:].copy()

print("Training rows:", len(train_df))
print("Testing rows:", len(test_df))
print("Training ends:", train_df["start_time"].max())
print("Testing starts:", test_df["start_time"].min())

# ---------------------------------------------------------
# 3. Feature engineering
# ---------------------------------------------------------
def create_features(data):
    X = data[
        [
            "num_nodes_alloc",
            "num_cores_alloc",
            "num_gpus_alloc",
            "mem_alloc",
            "start_hour",
            "start_dayofweek",
            "start_month"
        ]
    ].copy()

    nodes = data["num_nodes_alloc"].clip(lower=1)
    cores = data["num_cores_alloc"]
    gpus = data["num_gpus_alloc"]

    X["cores_per_node"] = cores / nodes
    X["gpus_per_node"] = gpus / nodes
    X["memory_per_node"] = data["mem_alloc"] / nodes

    X["cores_per_gpu"] = (
        cores / gpus.replace(0, np.nan)
    ).replace([np.inf, -np.inf], np.nan).fillna(0)

    X["is_weekend"] = (
        data["start_dayofweek"] >= 5
    ).astype(int)

    X["hour_sin"] = np.sin(
        2 * np.pi * data["start_hour"] / 24
    )
    X["hour_cos"] = np.cos(
        2 * np.pi * data["start_hour"] / 24
    )

    X["day_sin"] = np.sin(
        2 * np.pi * data["start_dayofweek"] / 7
    )
    X["day_cos"] = np.cos(
        2 * np.pi * data["start_dayofweek"] / 7
    )

    return X.replace([np.inf, -np.inf], np.nan).fillna(0)


X_train = create_features(train_df)
X_test = create_features(test_df)

y_train = train_df[TARGET].values
y_test = test_df[TARGET].values

# ---------------------------------------------------------
# 4. Hyperparameter search
# ---------------------------------------------------------
parameter_space = {
    "n_estimators": [250, 350, 450, 550],
    "max_depth": [3, 4, 5, 6],
    "learning_rate": [0.02, 0.03, 0.05, 0.07],
    "subsample": [0.75, 0.85, 0.95, 1.0],
    "colsample_bytree": [0.75, 0.85, 0.95, 1.0],
    "min_child_weight": [1, 3, 5, 7],
    "reg_lambda": [1, 3, 5, 10],
    "reg_alpha": [0, 0.01, 0.1, 0.5]
}

cv = TimeSeriesSplit(n_splits=3)

def tune_model(X, y, label):
    print(f"\nStarting tuning: {label}")

    base_model = XGBRegressor(
        objective="reg:squarederror",
        eval_metric="rmse",
        tree_method="hist",
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbosity=0
    )

    search = RandomizedSearchCV(
        estimator=base_model,
        param_distributions=parameter_space,
        n_iter=8,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=1,
        verbose=1,
        refit=True
    )

    search.fit(X, y)

    print("Best CV RMSE:", -search.best_score_)
    print("Best parameters:", search.best_params_)

    return search.best_estimator_, search.best_params_, -search.best_score_


# Experiment A: Raw power target
raw_model, raw_params, raw_cv_rmse = tune_model(
    X_train,
    y_train,
    "Feature engineered - raw target"
)

# Experiment B: Log-transformed power target
log_y_train = np.log1p(y_train)

log_model, log_params, log_cv_rmse = tune_model(
    X_train,
    log_y_train,
    "Feature engineered - log target"
)

# ---------------------------------------------------------
# 5. Test-set evaluation
# ---------------------------------------------------------
def evaluate(name, actual, predicted):
    predicted = np.asarray(predicted)
    predicted = np.maximum(predicted, 0)

    return {
        "Model": name,
        "MAE_kW": mean_absolute_error(actual, predicted) / 1000,
        "RMSE_kW": np.sqrt(
            mean_squared_error(actual, predicted)
        ) / 1000,
        "R2": r2_score(actual, predicted),
        "Test_jobs": len(actual)
    }


raw_predictions = raw_model.predict(X_test)

log_predictions = np.expm1(
    log_model.predict(X_test)
)

log_predictions = np.maximum(log_predictions, 0)

results = [
    evaluate("XGBoost_Feature_Engineered_Raw", y_test, raw_predictions),
    evaluate("XGBoost_Feature_Engineered_Log", y_test, log_predictions)
]

results_df = pd.DataFrame(results).sort_values("RMSE_kW")

print("\n" + "=" * 70)
print("TEST SET RESULTS")
print("=" * 70)
print(results_df.to_string(index=False))

# ---------------------------------------------------------
# 6. Save models and experiment results
# ---------------------------------------------------------
joblib.dump(
    raw_model,
    MODEL_DIR / "thermal_xgboost_engineered_raw.pkl"
)

joblib.dump(
    log_model,
    MODEL_DIR / "thermal_xgboost_engineered_log.pkl"
)

results_df.to_csv(
    OUTPUT_DIR / "improved_model_comparison.csv",
    index=False
)

# ---------------------------------------------------------
# 7. Save test predictions
# ---------------------------------------------------------
predictions = pd.DataFrame({
    "job_id": test_df["job_id"].values,
    "start_time": test_df["start_time"].values,
    "actual_power_w": y_test,
    "actual_thermal_load_kw": y_test / 1000,
    "raw_xgboost_power_w": raw_predictions,
    "raw_xgboost_thermal_kw": raw_predictions / 1000,
    "log_xgboost_power_w": log_predictions,
    "log_xgboost_thermal_kw": log_predictions / 1000
})

predictions.to_csv(
    OUTPUT_DIR / "improved_model_predictions.csv",
    index=False
)

# ---------------------------------------------------------
# 8. Evaluate by resource allocation group
# ---------------------------------------------------------
allocation_groups = pd.cut(
    test_df["num_nodes_alloc"],
    bins=[0, 1, 8, 16, 32, 64, 128, 256, np.inf],
    labels=[
        "1 node",
        "2-8 nodes",
        "9-16 nodes",
        "17-32 nodes",
        "33-64 nodes",
        "65-128 nodes",
        "129-256 nodes",
        "Above 256 nodes"
    ]
)

group_data = []

for group in allocation_groups.dropna().unique():
    mask = allocation_groups == group

    if mask.sum() == 0:
        continue

    actual_group = y_test[mask]

    for model_name, pred in [
        ("Raw XGBoost", raw_predictions),
        ("Log XGBoost", log_predictions)
    ]:
        pred_group = pred[mask]

        group_data.append({
            "Allocation_Group": str(group),
            "Model": model_name,
            "Jobs": int(mask.sum()),
            "MAE_kW": mean_absolute_error(
                actual_group, pred_group
            ) / 1000,
            "RMSE_kW": np.sqrt(
                mean_squared_error(actual_group, pred_group)
            ) / 1000,
            "R2": r2_score(actual_group, pred_group)
            if mask.sum() > 1 else np.nan
        })

group_results = pd.DataFrame(group_data)

group_results.to_csv(
    OUTPUT_DIR / "allocation_group_evaluation.csv",
    index=False
)

# ---------------------------------------------------------
# 9. Feature importance
# ---------------------------------------------------------
importance = pd.DataFrame({
    "Feature": X_train.columns,
    "Importance_Raw": raw_model.feature_importances_,
    "Importance_Log": log_model.feature_importances_
})

importance = importance.sort_values(
    "Importance_Raw",
    ascending=False
)

importance.to_csv(
    OUTPUT_DIR / "improved_feature_importance.csv",
    index=False
)

print("\nALLOCATION GROUP EVALUATION")
print(group_results.to_string(index=False))

print("\nTOP FEATURES")
print(importance.head(15).to_string(index=False))

print("\nSaved all outputs to:", OUTPUT_DIR)
print("=" * 70)
print("MODEL IMPROVEMENT EXPERIMENT COMPLETED")
print("=" * 70)
