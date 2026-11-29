
import os
import warnings
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBClassifier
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

GLOBAL_PRED_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "allocation_aware",
    "allocation_aware_predictions.csv"
)

PER_NODE_PRED_PATH = os.path.join(
    BASE_DIR,
    "reports",
    "per_node_power_model",
    "per_node_power_predictions.csv"
)

REPORT_DIR = os.path.join(
    BASE_DIR,
    "reports",
    "hybrid_power_prediction"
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

print("=" * 75)
print("HYBRID POWER PREDICTION EXPERIMENT")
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
# 4. DEFINE HIGH-POWER THRESHOLD
# ==========================================================

# Defined exclusively from training data.
HIGH_POWER_THRESHOLD = train[
    "node_power_mean"
].quantile(0.90)

train["high_power_class"] = (
    train["node_power_mean"] > HIGH_POWER_THRESHOLD
).astype(int)

test["high_power_class"] = (
    test["node_power_mean"] > HIGH_POWER_THRESHOLD
).astype(int)

print("\nHIGH-POWER THRESHOLD:")
print(
    f"{HIGH_POWER_THRESHOLD:.2f} W "
    f"({HIGH_POWER_THRESHOLD / 1000:.2f} kW)"
)

print("\nTRAINING CLASS DISTRIBUTION:")
print(
    train["high_power_class"].value_counts().to_string()
)

print("\nTEST CLASS DISTRIBUTION:")
print(
    test["high_power_class"].value_counts().to_string()
)

# ==========================================================
# 5. LOAD EXISTING MODEL PREDICTIONS
# ==========================================================

global_df = pd.read_csv(GLOBAL_PRED_PATH)

global_df = global_df[
    global_df["model"].str.strip() == "Global XGBoost"
][
    ["job_id", "actual_power_w", "predicted_power_w"]
].copy()

per_node_df = pd.read_csv(PER_NODE_PRED_PATH)

per_node_df = per_node_df[
    ["job_id", "actual_total_power_w",
     "per_node_predicted_total_power_w"]
].copy()

if global_df["job_id"].duplicated().any():
    raise ValueError("Duplicate Global XGBoost job IDs.")

if per_node_df["job_id"].duplicated().any():
    raise ValueError("Duplicate per-node job IDs.")

# Merge baseline predictions
predictions = test[
    [
        "job_id",
        "start_time",
        "num_nodes_alloc",
        "node_power_mean",
        "high_power_class"
    ]
].copy()

predictions = predictions.merge(
    global_df,
    on="job_id",
    how="left",
    validate="one_to_one"
)

predictions = predictions.merge(
    per_node_df,
    on="job_id",
    how="left",
    validate="one_to_one"
)

if predictions[
    ["predicted_power_w",
     "per_node_predicted_total_power_w"]
].isna().any().any():
    raise ValueError(
        "Missing predictions found. Check the previous model outputs."
    )

# Validate actual power consistency
if not np.allclose(
    predictions["node_power_mean"],
    predictions["actual_power_w"],
    atol=0.01
):
    raise ValueError(
        "Global prediction actual power does not match dataset."
    )

if not np.allclose(
    predictions["node_power_mean"],
    predictions["actual_total_power_w"],
    atol=0.01
):
    raise ValueError(
        "Per-node prediction actual power does not match dataset."
    )

global_predictions = predictions[
    "predicted_power_w"
].to_numpy()

per_node_predictions = predictions[
    "per_node_predicted_total_power_w"
].to_numpy()

actual_power = predictions[
    "node_power_mean"
].to_numpy()

# ==========================================================
# 6. FEATURES FOR CLASSIFIER
# ==========================================================

# Runtime is deliberately excluded because it is only known
# after the job finishes.

features = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "start_hour",
    "start_dayofweek",
    "start_month"
]

# ==========================================================
# 7. CHRONOLOGICAL TRAINING-VALIDATION SPLIT
# ==========================================================

# The latest 20% of the training period is used for
# classifier validation and threshold selection.
# The final test period is not used here.

train_unique_times = np.sort(
    train["start_time"].dropna().unique()
)

validation_cutoff_index = int(
    len(train_unique_times) * 0.80
)

validation_cutoff = pd.Timestamp(
    train_unique_times[validation_cutoff_index]
)

classifier_train = train[
    train["start_time"] < validation_cutoff
].copy()

classifier_validation = train[
    train["start_time"] >= validation_cutoff
].copy()

print("\nCLASSIFIER TRAINING JOBS:", len(classifier_train))
print("CLASSIFIER VALIDATION JOBS:", len(classifier_validation))
print("VALIDATION CUTOFF:", validation_cutoff)

# ==========================================================
# 8. TRAIN HIGH-POWER CLASSIFIER
# ==========================================================

X_classifier_train = classifier_train[features]

y_classifier_train = classifier_train[
    "high_power_class"
]

X_classifier_validation = classifier_validation[features]

y_classifier_validation = classifier_validation[
    "high_power_class"
]

print("\nTraining high-power classifier...")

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
    X_classifier_train,
    y_classifier_train,
    verbose=False
)

print("Classifier training completed.")

# ==========================================================
# 9. VALIDATION THRESHOLD SELECTION
# ==========================================================

validation_probabilities = classifier.predict_proba(
    X_classifier_validation
)[:, 1]

validation_actual = classifier_validation[
    "node_power_mean"
].to_numpy()

# Validation predictions use the two existing regressors.
# This isolates threshold selection from the final test set.

global_validation = global_df[
    global_df["job_id"].isin(
        classifier_validation["job_id"]
    )
].copy()

per_node_validation = per_node_df[
    per_node_df["job_id"].isin(
        classifier_validation["job_id"]
    )
].copy()

validation_base = classifier_validation[
    ["job_id", "node_power_mean"]
].copy()

validation_base = validation_base.merge(
    global_validation[
        ["job_id", "predicted_power_w"]
    ],
    on="job_id",
    how="left",
    validate="one_to_one"
)

validation_base = validation_base.merge(
    per_node_validation[
        ["job_id", "per_node_predicted_total_power_w"]
    ],
    on="job_id",
    how="left",
    validate="one_to_one"
)

if validation_base.isna().any().any():
    raise ValueError(
        "Missing validation predictions. "
        "Check the existing prediction files."
    )

if not np.allclose(
    validation_base["node_power_mean"],
    validation_base["node_power_mean"],
    atol=0.01
):
    raise ValueError("Validation target consistency check failed.")

validation_global = validation_base[
    "predicted_power_w"
].to_numpy()

validation_per_node = validation_base[
    "per_node_predicted_total_power_w"
].to_numpy()

threshold_candidates = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    0.95
]

threshold_results = []

for threshold in threshold_candidates:

    validation_hybrid = np.where(
        validation_probabilities >= threshold,
        validation_per_node,
        validation_global
    )

    validation_mae = mean_absolute_error(
        validation_actual,
        validation_hybrid
    )

    validation_rmse = np.sqrt(
        mean_squared_error(
            validation_actual,
            validation_hybrid
        )
    )

    predicted_class = (
        validation_probabilities >= threshold
    ).astype(int)

    validation_recall = recall_score(
        y_classifier_validation,
        predicted_class,
        zero_division=0
    )

    validation_precision = precision_score(
        y_classifier_validation,
        predicted_class,
        zero_division=0
    )

    threshold_results.append({
        "Threshold": threshold,
        "Validation_MAE_W": validation_mae,
        "Validation_RMSE_W": validation_rmse,
        "Classifier_Precision": validation_precision,
        "Classifier_Recall": validation_recall
    })

threshold_results = pd.DataFrame(
    threshold_results
)

# Choose threshold using validation MAE only.
best_row = threshold_results.loc[
    threshold_results["Validation_MAE_W"].idxmin()
]

BEST_THRESHOLD = float(best_row["Threshold"])

print("\n" + "=" * 75)
print("VALIDATION THRESHOLD COMPARISON")
print("=" * 75)

print(
    threshold_results.round(4).to_string(index=False)
)

print("\nSELECTED THRESHOLD:", BEST_THRESHOLD)

threshold_results.to_csv(
    os.path.join(
        REPORT_DIR,
        "threshold_validation_results.csv"
    ),
    index=False
)

# ==========================================================
# 10. TRAINING CLASSIFIER ON FULL TRAINING PERIOD
# ==========================================================

# After threshold selection, retrain the classifier
# on the entire training period.

X_train = train[features]
y_train = train["high_power_class"]

X_test = test[features]

print("\nRetraining classifier on full training period...")

final_classifier = XGBClassifier(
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

final_classifier.fit(
    X_train,
    y_train,
    verbose=False
)

print("Final classifier training completed.")

# ==========================================================
# 11. FINAL HYBRID PREDICTION
# ==========================================================

test_probabilities = final_classifier.predict_proba(
    X_test
)[:, 1]

predicted_high_class = (
    test_probabilities >= BEST_THRESHOLD
).astype(int)

hybrid_predictions = np.where(
    predicted_high_class == 1,
    per_node_predictions,
    global_predictions
)

hybrid_predictions = np.maximum(
    hybrid_predictions,
    0
)

# ==========================================================
# 12. EVALUATION FUNCTION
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
# 13. OVERALL MODEL COMPARISON
# ==========================================================

model_predictions = {
    "Global XGBoost": global_predictions,
    "Per-Node XGBoost": per_node_predictions,
    "Hybrid XGBoost": hybrid_predictions
}

overall_results = []

for name, prediction in model_predictions.items():

    overall_results.append({
        "Model": name,
        **calculate_metrics(
            actual_power,
            prediction
        )
    })

overall_results = pd.DataFrame(overall_results)

print("\n" + "=" * 75)
print("OVERALL MODEL COMPARISON")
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
# 14. CLASSIFICATION PERFORMANCE
# ==========================================================

actual_class = test["high_power_class"].to_numpy()

precision = precision_score(
    actual_class,
    predicted_high_class,
    zero_division=0
)

recall = recall_score(
    actual_class,
    predicted_high_class,
    zero_division=0
)

f1 = f1_score(
    actual_class,
    predicted_high_class,
    zero_division=0
)

average_precision = average_precision_score(
    actual_class,
    test_probabilities
)

cm = confusion_matrix(
    actual_class,
    predicted_high_class
)

classification_results = pd.DataFrame({
    "Metric": [
        "Selected_Threshold",
        "Precision",
        "Recall",
        "F1_Score",
        "Average_Precision",
        "True_Negatives",
        "False_Positives",
        "False_Negatives",
        "True_Positives"
    ],
    "Value": [
        BEST_THRESHOLD,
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

print("\n" + "=" * 75)
print("FINAL CLASSIFIER PERFORMANCE")
print("=" * 75)

print(
    classification_results.round(4).to_string(index=False)
)

classification_results.to_csv(
    os.path.join(
        REPORT_DIR,
        "classification_performance.csv"
    ),
    index=False
)

# ==========================================================
# 15. POWER RANGE COMPARISON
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

    row = {
        "Power_Range": label,
        "Jobs": int(mask.sum())
    }

    for name, prediction in model_predictions.items():

        row[name + "_MAE_W"] = mean_absolute_error(
            actual_power[mask],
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
# 16. ALLOCATION GROUP COMPARISON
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

node_counts = test[
    "num_nodes_alloc"
].to_numpy()

for lower, upper, label in allocation_groups:

    mask = (
        (node_counts >= lower) &
        (node_counts <= upper)
    )

    if mask.sum() == 0:
        continue

    row = {
        "Allocation_Group": label,
        "Jobs": int(mask.sum())
    }

    for name, prediction in model_predictions.items():

        row[name + "_MAE_W"] = mean_absolute_error(
            actual_power[mask],
            prediction[mask]
        )

    allocation_results.append(row)

allocation_results = pd.DataFrame(
    allocation_results
)

print("\n" + "=" * 75)
print("ALLOCATION GROUP COMPARISON")
print("=" * 75)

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
# 17. SAVE PREDICTIONS
# ==========================================================

output = predictions.copy()

output["predicted_high_power_probability"] = (
    test_probabilities
)

output["predicted_high_power_class"] = (
    predicted_high_class
)

output["global_xgboost_prediction_w"] = (
    global_predictions
)

output["per_node_prediction_w"] = (
    per_node_predictions
)

output["hybrid_prediction_w"] = (
    hybrid_predictions
)

output["global_absolute_error_w"] = (
    actual_power - global_predictions
).abs()

output["per_node_absolute_error_w"] = (
    actual_power - per_node_predictions
).abs()

output["hybrid_absolute_error_w"] = (
    actual_power - hybrid_predictions
).abs()

output.to_csv(
    os.path.join(
        REPORT_DIR,
        "hybrid_power_predictions.csv"
    ),
    index=False
)

# ==========================================================
# 18. SAVE CLASSIFIER
# ==========================================================

joblib.dump(
    final_classifier,
    os.path.join(
        MODEL_DIR,
        "hybrid_power_classifier.pkl"
    )
)

# ==========================================================
# 19. SAVE EXPERIMENT SUMMARY
# ==========================================================

summary = pd.DataFrame({
    "Metric": [
        "Training_Jobs",
        "Test_Jobs",
        "High_Power_Threshold_W",
        "Selected_Classifier_Threshold",
        "Global_XGBoost_MAE_W",
        "Per_Node_XGBoost_MAE_W",
        "Hybrid_XGBoost_MAE_W",
        "Classifier_Precision",
        "Classifier_Recall",
        "Classifier_F1",
        "Classifier_Average_Precision"
    ],
    "Value": [
        len(train),
        len(test),
        HIGH_POWER_THRESHOLD,
        BEST_THRESHOLD,
        overall_results.loc[
            overall_results["Model"] == "Global XGBoost",
            "MAE_W"
        ].iloc[0],
        overall_results.loc[
            overall_results["Model"] == "Per-Node XGBoost",
            "MAE_W"
        ].iloc[0],
        overall_results.loc[
            overall_results["Model"] == "Hybrid XGBoost",
            "MAE_W"
        ].iloc[0],
        precision,
        recall,
        f1,
        average_precision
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
# 20. FINAL OUTPUT
# ==========================================================

print("\n" + "=" * 75)
print("FINAL EXPERIMENT SUMMARY")
print("=" * 75)

print("Selected threshold:", BEST_THRESHOLD)

for _, row in overall_results.iterrows():

    print(
        f"{row['Model']}: "
        f"MAE={row['MAE_W']:.2f} W, "
        f"RMSE={row['RMSE_W']:.2f} W, "
        f"R2={row['R2']:.4f}"
    )

print("\nREPORT DIRECTORY:")
print(REPORT_DIR)

print("\nGENERATED FILES:")

for filename in sorted(os.listdir(REPORT_DIR)):
    print("-", filename)

print("\nHYBRID POWER PREDICTION EXPERIMENT COMPLETED.")
