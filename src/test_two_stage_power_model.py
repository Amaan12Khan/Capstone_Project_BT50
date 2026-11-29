
import os
import warnings
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier, XGBRegressor
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix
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

PER_NODE_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "per_node_power_model",
    "per_node_power_predictions.csv"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "reports",
    "two_stage_power_model"
)

MODEL_DIR = os.path.join(
    BASE_DIR,
    "models"
)

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ==========================================================
# 2. LOAD DATA
# ==========================================================

print("=" * 70)
print("TWO-STAGE POWER PREDICTION EXPERIMENT")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

df["start_time"] = pd.to_datetime(
    df["start_time"],
    utc=True
)

df = df.sort_values(
    "start_time",
    kind="mergesort"
).reset_index(drop=True)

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
# 4. FEATURES AND TARGET
# ==========================================================

# Actual runtime is excluded because it is only known
# after job completion.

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

y_train = train["node_power_mean"].copy()
y_test = test["node_power_mean"].copy()

# ==========================================================
# 5. DEFINE HIGH-POWER THRESHOLD
# ==========================================================

# Threshold is calculated using training data only.
# Test labels are never used to define the threshold.

HIGH_POWER_THRESHOLD = y_train.quantile(0.90)

y_train_class = (
    y_train > HIGH_POWER_THRESHOLD
).astype(int)

y_test_class = (
    y_test > HIGH_POWER_THRESHOLD
).astype(int)

print("\nHIGH-POWER THRESHOLD:")
print(
    f"{HIGH_POWER_THRESHOLD:.2f} W "
    f"({HIGH_POWER_THRESHOLD / 1000:.2f} kW)"
)

print("\nTRAINING CLASS DISTRIBUTION:")
print(y_train_class.value_counts().to_string())

print("\nTEST CLASS DISTRIBUTION:")
print(y_test_class.value_counts().to_string())

# ==========================================================
# 6. STAGE 1: HIGH-POWER CLASSIFIER
# ==========================================================

print("\nTraining Stage 1: High-Power Classifier...")

classifier = XGBClassifier(
    n_estimators=400,
    max_depth=5,
    learning_rate=0.05,
    subsample=0.85,
    colsample_bytree=0.85,
    min_child_weight=3,
    reg_lambda=1.5,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

classifier.fit(
    X_train,
    y_train_class,
    verbose=False
)

print("Classifier training completed.")

# Predicted probability of high-power job
high_probability = classifier.predict_proba(
    X_test
)[:, 1]

# ==========================================================
# 7. CLASSIFICATION THRESHOLD
# ==========================================================

# This is a predefined operating threshold.
# We will evaluate its effect on the test set without
# changing it based on test performance.

CLASSIFICATION_THRESHOLD = 0.50

predicted_high_class = (
    high_probability >= CLASSIFICATION_THRESHOLD
).astype(int)

# ==========================================================
# 8. STAGE 2: NORMAL-JOB REGRESSOR
# ==========================================================

normal_train_mask = (
    y_train <= HIGH_POWER_THRESHOLD
)

high_train_mask = (
    y_train > HIGH_POWER_THRESHOLD
)

normal_X_train = X_train.loc[normal_train_mask]
normal_y_train = y_train.loc[normal_train_mask]

print("\nNORMAL-JOB TRAINING SAMPLES:", len(normal_X_train))
print("HIGH-POWER TRAINING SAMPLES:", high_train_mask.sum())

print("\nTraining Normal-Job Regressor...")

normal_model = XGBRegressor(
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

normal_model.fit(
    normal_X_train,
    normal_y_train,
    verbose=False
)

print("Normal-job model training completed.")

# ==========================================================
# 9. STAGE 2: HIGH-POWER SPECIALIST REGRESSOR
# ==========================================================

high_X_train = X_train.loc[high_train_mask]
high_y_train = y_train.loc[high_train_mask]

print("\nTraining High-Power Specialist Regressor...")

high_model = XGBRegressor(
    n_estimators=500,
    max_depth=5,
    learning_rate=0.04,
    subsample=0.85,
    colsample_bytree=0.85,
    min_child_weight=2,
    reg_alpha=0.1,
    reg_lambda=2.0,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=-1,
    tree_method="hist"
)

high_model.fit(
    high_X_train,
    high_y_train,
    verbose=False
)

print("High-power specialist training completed.")

# ==========================================================
# 10. GENERATE REGRESSION PREDICTIONS
# ==========================================================

normal_predictions = normal_model.predict(X_test)

high_predictions = high_model.predict(X_test)

# Two-stage selection
two_stage_predictions = np.where(
    predicted_high_class == 1,
    high_predictions,
    normal_predictions
)

# Avoid negative predicted power
two_stage_predictions = np.maximum(
    two_stage_predictions,
    0
)

# ==========================================================
# 11. EVALUATION FUNCTION
# ==========================================================

def calculate_metrics(actual, predicted):

    return {
        "MAE_W": mean_absolute_error(
            actual,
            predicted
        ),
        "RMSE_W": np.sqrt(
            mean_squared_error(
                actual,
                predicted
            )
        ),
        "R2": r2_score(
            actual,
            predicted
        )
    }

# ==========================================================
# 12. LOAD GLOBAL XGBOOST BASELINE
# ==========================================================

baseline_df = pd.read_csv(PRED_PATH)

baseline_df = baseline_df[
    baseline_df["model"].str.strip()
    == "Global XGBoost"
][
    ["job_id", "actual_power_w", "predicted_power_w"]
].copy()

if baseline_df["job_id"].duplicated().any():
    raise ValueError(
        "Duplicate IDs in Global XGBoost predictions."
    )

test_predictions = test[
    ["job_id", "start_time", "node_power_mean"]
].copy()

test_predictions = test_predictions.merge(
    baseline_df,
    on="job_id",
    how="left",
    validate="one_to_one"
)

if test_predictions["predicted_power_w"].isna().any():
    raise ValueError(
        "Missing Global XGBoost predictions."
    )

if not np.allclose(
    test_predictions["node_power_mean"],
    test_predictions["actual_power_w"],
    atol=0.01
):
    raise ValueError(
        "Global XGBoost actual power does not match dataset."
    )

global_predictions = (
    test_predictions["predicted_power_w"].to_numpy()
)

# ==========================================================
# 13. LOAD PER-NODE MODEL PREDICTIONS
# ==========================================================

per_node_df = pd.read_csv(PER_NODE_PATH)

if per_node_df["job_id"].duplicated().any():
    raise ValueError(
        "Duplicate IDs in per-node predictions."
    )

per_node_df = per_node_df[
    ["job_id", "per_node_predicted_total_power_w"]
]

test_predictions = test_predictions.merge(
    per_node_df,
    on="job_id",
    how="left",
    validate="one_to_one"
)

if test_predictions[
    "per_node_predicted_total_power_w"
].isna().any():
    raise ValueError(
        "Missing per-node predictions."
    )

per_node_predictions = (
    test_predictions[
        "per_node_predicted_total_power_w"
    ].to_numpy()
)

actual_power = y_test.to_numpy()

# ==========================================================
# 14. OVERALL MODEL COMPARISON
# ==========================================================

model_results = []

model_predictions = {
    "Global XGBoost": global_predictions,
    "Per-Node XGBoost": per_node_predictions,
    "Two-Stage XGBoost": two_stage_predictions
}

for model_name, predictions in model_predictions.items():

    metrics = calculate_metrics(
        actual_power,
        predictions
    )

    model_results.append({
        "Model": model_name,
        **metrics
    })

overall_results = pd.DataFrame(model_results)

print("\n" + "=" * 70)
print("OVERALL MODEL COMPARISON")
print("=" * 70)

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
# 15. CLASSIFICATION PERFORMANCE
# ==========================================================

precision = precision_score(
    y_test_class,
    predicted_high_class,
    zero_division=0
)

recall = recall_score(
    y_test_class,
    predicted_high_class,
    zero_division=0
)

f1 = f1_score(
    y_test_class,
    predicted_high_class,
    zero_division=0
)

average_precision = average_precision_score(
    y_test_class,
    high_probability
)

cm = confusion_matrix(
    y_test_class,
    predicted_high_class
)

classification_summary = pd.DataFrame({
    "Metric": [
        "Precision",
        "Recall",
        "F1 Score",
        "Average Precision",
        "True Negatives",
        "False Positives",
        "False Negatives",
        "True Positives"
    ],
    "Value": [
        precision,
        recall,
        f1,
        average_precision,
        cm[0, 0],
        cm[0, 1],
        cm[1, 0],
        cm[1, 1]
    ]
})

print("\n" + "=" * 70)
print("HIGH-POWER CLASSIFICATION PERFORMANCE")
print("=" * 70)

print(classification_summary.round(4).to_string(index=False))

classification_summary.to_csv(
    os.path.join(
        REPORT_DIR,
        "classification_performance.csv"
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
        (actual_power >= lower) &
        (actual_power < upper)
    )

    if mask.sum() == 0:
        continue

    actual = actual_power[mask]

    row = {
        "Power_Range": label,
        "Jobs": int(mask.sum())
    }

    for model_name, predictions in model_predictions.items():

        row[model_name + "_MAE_W"] = (
            mean_absolute_error(
                actual,
                predictions[mask]
            )
        )

    range_results.append(row)

range_results = pd.DataFrame(range_results)

print("\n" + "=" * 70)
print("POWER RANGE MODEL COMPARISON")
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
# 17. ALLOCATION GROUP COMPARISON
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

allocation_results = []

for lower, upper, label in allocation_groups:

    mask = (
        (test["num_nodes_alloc"].to_numpy() >= lower) &
        (test["num_nodes_alloc"].to_numpy() <= upper)
    )

    if mask.sum() == 0:
        continue

    actual = actual_power[mask]

    row = {
        "Allocation_Group": label,
        "Jobs": int(mask.sum())
    }

    for model_name, predictions in model_predictions.items():

        row[model_name + "_MAE_W"] = (
            mean_absolute_error(
                actual,
                predictions[mask]
            )
        )

    allocation_results.append(row)

allocation_results = pd.DataFrame(allocation_results)

print("\n" + "=" * 70)
print("ALLOCATION GROUP COMPARISON")
print("=" * 70)

print(
    allocation_results.round(3).to_string(index=False)
)

allocation_results.to_csv(
    os.path.join(
        REPORT_DIR,
        "allocation_group_comparison.csv"
    ),
    index=False
)

# ==========================================================
# 18. SAVE INDIVIDUAL PREDICTIONS
# ==========================================================

prediction_output = pd.DataFrame({
    "job_id": test["job_id"].to_numpy(),
    "start_time": test["start_time"].to_numpy(),
    "num_nodes_alloc": test["num_nodes_alloc"].to_numpy(),
    "actual_power_w": actual_power,
    "actual_high_power_class": y_test_class.to_numpy(),
    "predicted_high_power_probability": high_probability,
    "predicted_high_power_class": predicted_high_class,
    "normal_model_prediction_w": normal_predictions,
    "high_power_model_prediction_w": high_predictions,
    "global_xgboost_prediction_w": global_predictions,
    "per_node_prediction_w": per_node_predictions,
    "two_stage_prediction_w": two_stage_predictions
})

prediction_output.to_csv(
    os.path.join(
        REPORT_DIR,
        "two_stage_predictions.csv"
    ),
    index=False
)

# ==========================================================
# 19. FEATURE IMPORTANCE
# ==========================================================

importance = pd.DataFrame({
    "Feature": features,
    "Classifier_Importance": classifier.feature_importances_,
    "Normal_Model_Importance": normal_model.feature_importances_,
    "High_Model_Importance": high_model.feature_importances_
})

importance.to_csv(
    os.path.join(
        REPORT_DIR,
        "feature_importance.csv"
    ),
    index=False
)

# ==========================================================
# 20. SAVE MODELS
# ==========================================================

joblib.dump(
    classifier,
    os.path.join(
        MODEL_DIR,
        "two_stage_power_classifier.pkl"
    )
)

joblib.dump(
    normal_model,
    os.path.join(
        MODEL_DIR,
        "two_stage_normal_regressor.pkl"
    )
)

joblib.dump(
    high_model,
    os.path.join(
        MODEL_DIR,
        "two_stage_high_power_regressor.pkl"
    )
)

# ==========================================================
# 21. FINAL SUMMARY
# ==========================================================

print("\n" + "=" * 70)
print("FINAL EXPERIMENT SUMMARY")
print("=" * 70)

print("High-power threshold:", HIGH_POWER_THRESHOLD)
print("Classifier threshold:", CLASSIFICATION_THRESHOLD)

print("\nGlobal XGBoost MAE:",
      round(model_results[0]["MAE_W"], 2), "W")

print("Per-Node XGBoost MAE:",
      round(model_results[1]["MAE_W"], 2), "W")

print("Two-Stage XGBoost MAE:",
      round(model_results[2]["MAE_W"], 2), "W")

print("\nClassifier Precision:", round(precision, 4))
print("Classifier Recall:", round(recall, 4))
print("Classifier F1:", round(f1, 4))
print("Classifier Average Precision:", round(average_precision, 4))

print("\nREPORT DIRECTORY:")
print(REPORT_DIR)

print("\nGENERATED FILES:")

for filename in sorted(os.listdir(REPORT_DIR)):
    print("-", filename)

print("\nTWO-STAGE EXPERIMENT COMPLETED SUCCESSFULLY.")
