
import os
import warnings
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

# ==========================================================
# 1. PATHS AND CONFIGURATION
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "pm100", "power_training_data_v2.csv"
)

REPORT_DIR = os.path.join(
    BASE_DIR, "reports", "high_power_feature_engineering_v1"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

RANDOM_STATE = 42

BASE_FEATURES = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "start_hour",
    "start_dayofweek",
    "start_month"
]

# ==========================================================
# 2. MODEL CONFIGURATION
# ==========================================================

def build_model():

    return XGBRegressor(
        n_estimators=500,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.1,
        reg_lambda=1.5,
        objective="reg:squarederror",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist"
    )


# ==========================================================
# 3. FEATURE ENGINEERING
# ==========================================================

def engineer_features(data):

    data = data.copy()

    # Resource allocation ratios
    data["cores_per_node"] = (
        data["num_cores_alloc"] /
        data["num_nodes_alloc"].clip(lower=1)
    )

    data["gpus_per_node"] = (
        data["num_gpus_alloc"] /
        data["num_nodes_alloc"].clip(lower=1)
    )

    data["memory_per_node"] = (
        data["mem_alloc"] /
        data["num_nodes_alloc"].clip(lower=1)
    )

    data["cores_per_gpu"] = (
        data["num_cores_alloc"] /
        data["num_gpus_alloc"].replace(0, np.nan)
    ).fillna(0)

    data["memory_per_core"] = (
        data["mem_alloc"] /
        data["num_cores_alloc"].replace(0, np.nan)
    ).fillna(0)

    # Resource interaction features
    data["nodes_x_cores"] = (
        data["num_nodes_alloc"] *
        data["num_cores_alloc"]
    )

    data["nodes_x_gpus"] = (
        data["num_nodes_alloc"] *
        data["num_gpus_alloc"]
    )

    data["nodes_x_memory"] = (
        data["num_nodes_alloc"] *
        data["mem_alloc"]
    )

    data["cores_x_gpus"] = (
        data["num_cores_alloc"] *
        data["num_gpus_alloc"]
    )

    # Logarithmic resource features
    for col in [
        "num_nodes_alloc",
        "num_cores_alloc",
        "num_gpus_alloc",
        "mem_alloc"
    ]:
        data["log_" + col] = np.log1p(
            data[col].clip(lower=0)
        )

    # Cyclical time features
    data["hour_sin"] = np.sin(
        2 * np.pi * data["start_hour"] / 24
    )

    data["hour_cos"] = np.cos(
        2 * np.pi * data["start_hour"] / 24
    )

    data["day_sin"] = np.sin(
        2 * np.pi * data["start_dayofweek"] / 7
    )

    data["day_cos"] = np.cos(
        2 * np.pi * data["start_dayofweek"] / 7
    )

    data["month_sin"] = np.sin(
        2 * np.pi * (data["start_month"] - 1) / 12
    )

    data["month_cos"] = np.cos(
        2 * np.pi * (data["start_month"] - 1) / 12
    )

    return data


ENGINEERED_FEATURES = BASE_FEATURES + [
    "cores_per_node",
    "gpus_per_node",
    "memory_per_node",
    "cores_per_gpu",
    "memory_per_core",
    "nodes_x_cores",
    "nodes_x_gpus",
    "nodes_x_memory",
    "cores_x_gpus",
    "log_num_nodes_alloc",
    "log_num_cores_alloc",
    "log_num_gpus_alloc",
    "log_mem_alloc",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "month_sin",
    "month_cos"
]

# ==========================================================
# 4. METRICS
# ==========================================================

def calculate_metrics(actual, predicted):

    return {
        "MAE_W": mean_absolute_error(actual, predicted),
        "RMSE_W": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }


def safe_prediction(values):

    return np.maximum(
        np.asarray(values, dtype=float),
        0
    )


# ==========================================================
# 5. MODEL TRAINING
# ==========================================================

def train_candidate(train_data, candidate):

    model = build_model()

    if candidate == "Global Baseline":

        features = BASE_FEATURES

        model.fit(
            train_data[features],
            train_data["node_power_mean"],
            verbose=False
        )

    elif candidate == "Engineered Raw Target":

        features = ENGINEERED_FEATURES

        model.fit(
            train_data[features],
            train_data["node_power_mean"],
            verbose=False
        )

    elif candidate == "Engineered Log Target":

        features = ENGINEERED_FEATURES

        target = np.log1p(
            train_data["node_power_mean"].clip(lower=0)
        )

        model.fit(
            train_data[features],
            target,
            verbose=False
        )

    elif candidate == "Engineered Per-Node":

        features = ENGINEERED_FEATURES

        target = (
            train_data["node_power_mean"] /
            train_data["num_nodes_alloc"].clip(lower=1)
        )

        model.fit(
            train_data[features],
            target,
            verbose=False
        )

    else:
        raise ValueError("Unknown candidate: " + candidate)

    return model


def predict_candidate(model, data, candidate):

    if candidate == "Global Baseline":

        features = BASE_FEATURES

    else:

        features = ENGINEERED_FEATURES

    prediction = model.predict(data[features])

    if candidate == "Engineered Log Target":

        prediction = np.expm1(
            np.clip(prediction, 0, 20)
        )

    elif candidate == "Engineered Per-Node":

        prediction = (
            prediction *
            data["num_nodes_alloc"].to_numpy()
        )

    return safe_prediction(prediction)


# ==========================================================
# 6. LOAD DATA
# ==========================================================

print("=" * 75)
print("HIGH-POWER FEATURE ENGINEERING V1")
print("=" * 75)

df = pd.read_csv(DATA_PATH)

df["start_time"] = pd.to_datetime(
    df["start_time"],
    utc=True
)

df = df.sort_values(
    "start_time",
    kind="mergesort"
).reset_index(drop=True)

if (df["num_nodes_alloc"] <= 0).any():
    raise ValueError("Invalid node allocation found.")

if df[BASE_FEATURES].isna().any().any():
    raise ValueError("Missing baseline feature values found.")

if df["node_power_mean"].isna().any():
    raise ValueError("Missing power targets found.")

df = engineer_features(df)

if df[ENGINEERED_FEATURES].isna().any().any():
    raise ValueError("Missing engineered feature values found.")

print("\nDATASET SHAPE:", df.shape)
print("BASE FEATURES:", len(BASE_FEATURES))
print("ENGINEERED FEATURES:", len(ENGINEERED_FEATURES))

# ==========================================================
# 7. CHRONOLOGICAL TRAIN / TEST SPLIT
# ==========================================================

unique_times = np.sort(
    df["start_time"].unique()
)

test_index = int(len(unique_times) * 0.80)

test_cutoff = pd.Timestamp(
    unique_times[test_index]
)

train = df[
    df["start_time"] < test_cutoff
].copy()

test = df[
    df["start_time"] >= test_cutoff
].copy()

print("\nTRAINING JOBS:", len(train))
print("TEST JOBS:", len(test))
print("TEST CUTOFF:", test_cutoff)

# ==========================================================
# 8. DEVELOPMENT TRAIN / VALIDATION SPLIT
# ==========================================================

train_times = np.sort(
    train["start_time"].unique()
)

validation_index = int(len(train_times) * 0.80)

validation_cutoff = pd.Timestamp(
    train_times[validation_index]
)

development_train = train[
    train["start_time"] < validation_cutoff
].copy()

validation = train[
    train["start_time"] >= validation_cutoff
].copy()

print("\nDEVELOPMENT TRAINING JOBS:", len(development_train))
print("VALIDATION JOBS:", len(validation))
print("VALIDATION CUTOFF:", validation_cutoff)

# ==========================================================
# 9. DEFINE HIGH-POWER GROUP
# ==========================================================

HIGH_POWER_THRESHOLD = development_train[
    "node_power_mean"
].quantile(0.90)

validation_high_mask = (
    validation["node_power_mean"] >
    HIGH_POWER_THRESHOLD
).to_numpy()

test_high_mask = (
    test["node_power_mean"] >
    HIGH_POWER_THRESHOLD
).to_numpy()

print("\nHIGH-POWER THRESHOLD:")
print(
    f"{HIGH_POWER_THRESHOLD:.2f} W "
    f"({HIGH_POWER_THRESHOLD / 1000:.2f} kW)"
)

print(
    "\nVALIDATION HIGH-POWER JOBS:",
    int(validation_high_mask.sum())
)

print(
    "TEST HIGH-POWER JOBS:",
    int(test_high_mask.sum())
)

# ==========================================================
# 10. VALIDATION EXPERIMENTS
# ==========================================================

CANDIDATES = [
    "Global Baseline",
    "Engineered Raw Target",
    "Engineered Log Target",
    "Engineered Per-Node"
]

validation_models = {}
validation_predictions = {}
validation_results = []

actual_validation = validation[
    "node_power_mean"
].to_numpy()

for candidate in CANDIDATES:

    print("\nTraining:", candidate)

    model = train_candidate(
        development_train,
        candidate
    )

    prediction = predict_candidate(
        model,
        validation,
        candidate
    )

    validation_models[candidate] = model
    validation_predictions[candidate] = prediction

    overall = calculate_metrics(
        actual_validation,
        prediction
    )

    high_mae = mean_absolute_error(
        actual_validation[validation_high_mask],
        prediction[validation_high_mask]
    )

    validation_results.append({
        "Model": candidate,
        "Validation_MAE_W": overall["MAE_W"],
        "Validation_RMSE_W": overall["RMSE_W"],
        "Validation_R2": overall["R2"],
        "High_Power_MAE_W": high_mae
    })

validation_results = pd.DataFrame(
    validation_results
)

print("\n" + "=" * 75)
print("VALIDATION MODEL COMPARISON")
print("=" * 75)

print(
    validation_results.round(4).to_string(index=False)
)

validation_results.to_csv(
    os.path.join(
        REPORT_DIR,
        "validation_model_comparison.csv"
    ),
    index=False
)

# ==========================================================
# 11. SELECT MODEL
# ==========================================================

baseline_row = validation_results[
    validation_results["Model"] == "Global Baseline"
].iloc[0]

baseline_validation_mae = baseline_row[
    "Validation_MAE_W"
]

MAX_ALLOWED_DEGRADATION = 1.05

eligible = validation_results[
    validation_results["Validation_MAE_W"]
    <= baseline_validation_mae * MAX_ALLOWED_DEGRADATION
].copy()

# Among candidates within the overall MAE guardrail,
# choose the model with the lowest high-power MAE.
selected_row = eligible.sort_values(
    ["High_Power_MAE_W", "Validation_MAE_W"]
).iloc[0]

SELECTED_MODEL = selected_row["Model"]

print("\n" + "=" * 75)
print("MODEL SELECTION")
print("=" * 75)

print(
    f"Baseline validation MAE: "
    f"{baseline_validation_mae:.2f} W"
)

print(
    f"Maximum allowed MAE: "
    f"{baseline_validation_mae * MAX_ALLOWED_DEGRADATION:.2f} W"
)

print("SELECTED MODEL:", SELECTED_MODEL)

# ==========================================================
# 12. RETRAIN SELECTED MODEL ON FULL TRAINING DATA
# ==========================================================

print("\nRetraining selected model on complete training data...")

final_model = train_candidate(
    train,
    SELECTED_MODEL
)

print("Final model trained.")

# ==========================================================
# 13. FINAL TEST PREDICTIONS
# ==========================================================

model_predictions = {}

actual_test = test[
    "node_power_mean"
].to_numpy()

# Fit and evaluate every candidate on full training data
# for a transparent final comparison.
for candidate in CANDIDATES:

    print("\nFinal evaluation:", candidate)

    if candidate == SELECTED_MODEL:

        model = final_model

    else:

        model = train_candidate(
            train,
            candidate
        )

    prediction = predict_candidate(
        model,
        test,
        candidate
    )

    model_predictions[candidate] = prediction

# ==========================================================
# 14. OVERALL TEST COMPARISON
# ==========================================================

overall_results = []

for candidate, prediction in model_predictions.items():

    overall_results.append({
        "Model": candidate,
        **calculate_metrics(
            actual_test,
            prediction
        )
    })

overall_results = pd.DataFrame(overall_results)

print("\n" + "=" * 75)
print("FINAL TEST MODEL COMPARISON")
print("=" * 75)

print(
    overall_results.round(4).to_string(index=False)
)

overall_results.to_csv(
    os.path.join(
        REPORT_DIR,
        "overall_model_comparison.csv"
    ),
    index=False
)

# ==========================================================
# 15. HIGH-POWER TEST COMPARISON
# ==========================================================

high_results = []

actual_high = actual_test[test_high_mask]

for candidate, prediction in model_predictions.items():

    high_prediction = prediction[test_high_mask]

    high_results.append({
        "Model": candidate,
        "High_Power_Jobs": len(actual_high),
        "High_Power_MAE_W": mean_absolute_error(
            actual_high,
            high_prediction
        ),
        "High_Power_RMSE_W": np.sqrt(
            mean_squared_error(
                actual_high,
                high_prediction
            )
        )
    })

high_results = pd.DataFrame(high_results)

print("\n" + "=" * 75)
print("HIGH-POWER TEST COMPARISON")
print("=" * 75)

print(
    high_results.round(4).to_string(index=False)
)

high_results.to_csv(
    os.path.join(
        REPORT_DIR,
        "high_power_test_comparison.csv"
    ),
    index=False
)

# ==========================================================
# 16. POWER RANGE COMPARISON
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
        (actual_test >= lower) &
        (actual_test < upper)
    )

    if mask.sum() == 0:
        continue

    row = {
        "Power_Range": label,
        "Jobs": int(mask.sum())
    }

    for candidate, prediction in model_predictions.items():

        row[candidate + "_MAE_W"] = mean_absolute_error(
            actual_test[mask],
            prediction[mask]
        )

    range_results.append(row)

range_results = pd.DataFrame(range_results)

print("\n" + "=" * 75)
print("POWER RANGE COMPARISON")
print("=" * 75)

print(
    range_results.round(3).to_string(index=False)
)

range_results.to_csv(
    os.path.join(
        REPORT_DIR,
        "power_range_comparison.csv"
    ),
    index=False
)

# ==========================================================
# 17. FEATURE IMPORTANCE
# ==========================================================

importance = pd.DataFrame({
    "Feature": (
        BASE_FEATURES
        if SELECTED_MODEL == "Global Baseline"
        else ENGINEERED_FEATURES
    ),
    "Importance": final_model.feature_importances_
})

importance = importance.sort_values(
    "Importance",
    ascending=False
).reset_index(drop=True)

print("\n" + "=" * 75)
print("SELECTED MODEL FEATURE IMPORTANCE")
print("=" * 75)

print(
    importance.head(20).round(5).to_string(index=False)
)

importance.to_csv(
    os.path.join(
        REPORT_DIR,
        "selected_model_feature_importance.csv"
    ),
    index=False
)

# ==========================================================
# 18. SAVE TEST PREDICTIONS
# ==========================================================

output = test[
    [
        "job_id",
        "start_time",
        "num_nodes_alloc",
        "num_cores_alloc",
        "num_gpus_alloc",
        "mem_alloc",
        "node_power_mean"
    ]
].copy()

output = output.rename(
    columns={
        "node_power_mean": "actual_power_w"
    }
)

for candidate, prediction in model_predictions.items():

    column_name = (
        candidate.lower()
        .replace(" ", "_")
        .replace("-", "_")
        + "_prediction_w"
    )

    output[column_name] = prediction

output.to_csv(
    os.path.join(
        REPORT_DIR,
        "feature_engineering_predictions.csv"
    ),
    index=False
)

# ==========================================================
# 19. SAVE SELECTED MODEL
# ==========================================================

joblib.dump(
    final_model,
    os.path.join(
        MODEL_DIR,
        "high_power_feature_engineering_v1.pkl"
    )
)

# ==========================================================
# 20. SAVE SUMMARY
# ==========================================================

selected_test_row = overall_results[
    overall_results["Model"] == SELECTED_MODEL
].iloc[0]

selected_high_row = high_results[
    high_results["Model"] == SELECTED_MODEL
].iloc[0]

baseline_test_row = overall_results[
    overall_results["Model"] == "Global Baseline"
].iloc[0]

summary = pd.DataFrame({
    "Metric": [
        "Training_Jobs",
        "Validation_Jobs",
        "Test_Jobs",
        "Validation_Cutoff",
        "Test_Cutoff",
        "High_Power_Threshold_W",
        "Selected_Model",
        "Baseline_Test_MAE_W",
        "Selected_Test_MAE_W",
        "Selected_Test_RMSE_W",
        "Selected_Test_R2",
        "Selected_High_Power_MAE_W",
        "MAE_Change_Percent"
    ],
    "Value": [
        len(train),
        len(validation),
        len(test),
        str(validation_cutoff),
        str(test_cutoff),
        HIGH_POWER_THRESHOLD,
        SELECTED_MODEL,
        baseline_test_row["MAE_W"],
        selected_test_row["MAE_W"],
        selected_test_row["RMSE_W"],
        selected_test_row["R2"],
        selected_high_row["High_Power_MAE_W"],
        (
            (selected_test_row["MAE_W"] -
             baseline_test_row["MAE_W"]) /
            baseline_test_row["MAE_W"]
        ) * 100
    ]
})

summary.to_csv(
    os.path.join(
        REPORT_DIR,
        "experiment_summary.csv"
    ),
    index=False
)

# ==========================================================
# 21. COMPLETION
# ==========================================================

print("\n" + "=" * 75)
print("HIGH-POWER FEATURE ENGINEERING V1 COMPLETED")
print("=" * 75)

print("\nSELECTED MODEL:", SELECTED_MODEL)

print("\nSELECTED TEST MAE:")
print(f"{selected_test_row['MAE_W']:.2f} W")

print("\nSELECTED HIGH-POWER TEST MAE:")
print(
    f"{selected_high_row['High_Power_MAE_W']:.2f} W"
)

print("\nREPORT DIRECTORY:")
print(REPORT_DIR)

print("\nSAVED MODEL:")
print("high_power_feature_engineering_v1.pkl")

print("\nGENERATED REPORTS:")

for filename in sorted(os.listdir(REPORT_DIR)):
    print("-", filename)
