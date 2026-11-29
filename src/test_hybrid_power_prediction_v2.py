
import os
import warnings
import joblib
import numpy as np
import pandas as pd

from xgboost import XGBRegressor, XGBClassifier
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
    BASE_DIR, "data", "pm100", "power_training_data_v2.csv"
)

REPORT_DIR = os.path.join(
    BASE_DIR, "reports", "hybrid_power_prediction_v2"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ==========================================================
# 2. CONFIGURATION
# ==========================================================

RANDOM_STATE = 42

HIGH_POWER_QUANTILE = 0.90

THRESHOLD_CANDIDATES = [
    0.30, 0.40, 0.50, 0.60,
    0.70, 0.80, 0.90, 0.95
]

FEATURES = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "start_hour",
    "start_dayofweek",
    "start_month"
]

# ==========================================================
# 3. MODEL BUILDERS
# ==========================================================

def build_global_model():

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


def build_per_node_model():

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


def build_classifier():

    return XGBClassifier(
        n_estimators=400,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_weight=3,
        reg_lambda=1.5,
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
        tree_method="hist"
    )


# ==========================================================
# 4. EVALUATION FUNCTIONS
# ==========================================================

def calculate_metrics(actual, predicted):

    return {
        "MAE_W": mean_absolute_error(actual, predicted),
        "RMSE_W": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }


def train_regressors(train_data, global_model=None, per_node_model=None):

    if global_model is None:
        global_model = build_global_model()

    if per_node_model is None:
        per_node_model = build_per_node_model()

    X = train_data[FEATURES]

    y_total = train_data["node_power_mean"]

    # Global model predicts total power.
    global_model.fit(X, y_total, verbose=False)

    # Per-node model predicts power divided by allocated nodes.
    y_per_node = (
        train_data["node_power_mean"] /
        train_data["num_nodes_alloc"]
    )

    per_node_model.fit(X, y_per_node, verbose=False)

    return global_model, per_node_model


def predict_regressors(global_model, per_node_model, data):

    X = data[FEATURES]

    global_prediction = np.maximum(
        global_model.predict(X), 0
    )

    per_node_prediction = np.maximum(
        per_node_model.predict(X), 0
    )

    total_per_node_prediction = (
        per_node_prediction *
        data["num_nodes_alloc"].to_numpy()
    )

    return global_prediction, total_per_node_prediction


# ==========================================================
# 5. LOAD AND SORT DATA
# ==========================================================

print("=" * 75)
print("HYBRID POWER PREDICTION V2")
print("=" * 75)

df = pd.read_csv(DATA_PATH)

df["start_time"] = pd.to_datetime(
    df["start_time"], utc=True
)

df = df.sort_values(
    "start_time", kind="mergesort"
).reset_index(drop=True)

if (df["num_nodes_alloc"] <= 0).any():
    raise ValueError("Non-positive node allocation found.")

if df[FEATURES].isna().any().any():
    raise ValueError("Missing feature values found.")

if df["node_power_mean"].isna().any():
    raise ValueError("Missing target values found.")

print("\nDATASET SHAPE:", df.shape)

# ==========================================================
# 6. CREATE FINAL TEST SPLIT
# ==========================================================

unique_times = np.sort(
    df["start_time"].dropna().unique()
)

test_cutoff_index = int(len(unique_times) * 0.80)

test_cutoff = pd.Timestamp(
    unique_times[test_cutoff_index]
)

train = df[
    df["start_time"] < test_cutoff
].copy()

test = df[
    df["start_time"] >= test_cutoff
].copy()

print("\nFULL TRAINING PERIOD:", len(train))
print("FINAL TEST PERIOD:", len(test))
print("TEST CUTOFF:", test_cutoff)

# ==========================================================
# 7. CREATE TRAINING AND VALIDATION SPLIT
# ==========================================================

train_unique_times = np.sort(
    train["start_time"].dropna().unique()
)

validation_cutoff_index = int(
    len(train_unique_times) * 0.80
)

validation_cutoff = pd.Timestamp(
    train_unique_times[validation_cutoff_index]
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
# 8. DEFINE HIGH-POWER THRESHOLD
# ==========================================================

# Threshold uses development training data only.
HIGH_POWER_THRESHOLD = development_train[
    "node_power_mean"
].quantile(HIGH_POWER_QUANTILE)

development_train["high_power_class"] = (
    development_train["node_power_mean"] >
    HIGH_POWER_THRESHOLD
).astype(int)

validation["high_power_class"] = (
    validation["node_power_mean"] >
    HIGH_POWER_THRESHOLD
).astype(int)

print("\nHIGH-POWER THRESHOLD:")
print(
    f"{HIGH_POWER_THRESHOLD:.2f} W "
    f"({HIGH_POWER_THRESHOLD / 1000:.2f} kW)"
)

print("\nDEVELOPMENT TRAINING CLASS DISTRIBUTION:")
print(
    development_train["high_power_class"]
    .value_counts().to_string()
)

print("\nVALIDATION CLASS DISTRIBUTION:")
print(
    validation["high_power_class"]
    .value_counts().to_string()
)

# ==========================================================
# 9. TRAIN VALIDATION REGRESSION MODELS
# ==========================================================

print("\nTraining validation Global XGBoost...")

validation_global_model, validation_per_node_model = (
    train_regressors(development_train)
)

print("Validation Global and Per-Node models trained.")

validation_global, validation_per_node = predict_regressors(
    validation_global_model,
    validation_per_node_model,
    validation
)

# ==========================================================
# 10. TRAIN VALIDATION CLASSIFIER
# ==========================================================

print("\nTraining validation high-power classifier...")

validation_classifier = build_classifier()

validation_classifier.fit(
    development_train[FEATURES],
    development_train["high_power_class"],
    verbose=False
)

validation_probability = validation_classifier.predict_proba(
    validation[FEATURES]
)[:, 1]

print("Validation classifier trained.")

# ==========================================================
# 11. SELECT THRESHOLD USING VALIDATION MAE
# ==========================================================

validation_actual = validation[
    "node_power_mean"
].to_numpy()

threshold_results = []

for threshold in THRESHOLD_CANDIDATES:

    validation_class_prediction = (
        validation_probability >= threshold
    ).astype(int)

    hybrid_validation = np.where(
        validation_class_prediction == 1,
        validation_per_node,
        validation_global
    )

    metrics = calculate_metrics(
        validation_actual,
        hybrid_validation
    )

    threshold_results.append({
        "Threshold": threshold,
        "Validation_MAE_W": metrics["MAE_W"],
        "Validation_RMSE_W": metrics["RMSE_W"],
        "Classifier_Precision": precision_score(
            validation["high_power_class"],
            validation_class_prediction,
            zero_division=0
        ),
        "Classifier_Recall": recall_score(
            validation["high_power_class"],
            validation_class_prediction,
            zero_division=0
        ),
        "Classifier_F1": f1_score(
            validation["high_power_class"],
            validation_class_prediction,
            zero_division=0
        )
    })

threshold_results = pd.DataFrame(threshold_results)

# Select using validation MAE only.
best_row = threshold_results.loc[
    threshold_results["Validation_MAE_W"].idxmin()
]

BEST_THRESHOLD = float(best_row["Threshold"])

print("\n" + "=" * 75)
print("VALIDATION THRESHOLD RESULTS")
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
# 12. TRAIN FINAL REGRESSION MODELS ON FULL TRAINING DATA
# ==========================================================

print("\nTraining final Global XGBoost...")

final_global_model, final_per_node_model = train_regressors(
    train
)

print("Final regression models trained.")

# ==========================================================
# 13. TRAIN FINAL CLASSIFIER ON FULL TRAINING DATA
# ==========================================================

train["high_power_class"] = (
    train["node_power_mean"] >
    HIGH_POWER_THRESHOLD
).astype(int)

test["high_power_class"] = (
    test["node_power_mean"] >
    HIGH_POWER_THRESHOLD
).astype(int)

print("\nTraining final high-power classifier...")

final_classifier = build_classifier()

final_classifier.fit(
    train[FEATURES],
    train["high_power_class"],
    verbose=False
)

print("Final classifier trained.")

# ==========================================================
# 14. FINAL TEST PREDICTIONS
# ==========================================================

global_test_prediction, per_node_test_prediction = (
    predict_regressors(
        final_global_model,
        final_per_node_model,
        test
    )
)

test_probability = final_classifier.predict_proba(
    test[FEATURES]
)[:, 1]

test_class_prediction = (
    test_probability >= BEST_THRESHOLD
).astype(int)

hybrid_test_prediction = np.where(
    test_class_prediction == 1,
    per_node_test_prediction,
    global_test_prediction
)

actual_test_power = test[
    "node_power_mean"
].to_numpy()

# ==========================================================
# 15. OVERALL MODEL COMPARISON
# ==========================================================

model_predictions = {
    "Global XGBoost": global_test_prediction,
    "Per-Node XGBoost": per_node_test_prediction,
    "Hybrid XGBoost V2": hybrid_test_prediction
}

overall_results = []

for model_name, prediction in model_predictions.items():

    overall_results.append({
        "Model": model_name,
        **calculate_metrics(
            actual_test_power,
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
# 16. CLASSIFIER PERFORMANCE
# ==========================================================

actual_class = test[
    "high_power_class"
].to_numpy()

precision = precision_score(
    actual_class,
    test_class_prediction,
    zero_division=0
)

recall = recall_score(
    actual_class,
    test_class_prediction,
    zero_division=0
)

f1 = f1_score(
    actual_class,
    test_class_prediction,
    zero_division=0
)

average_precision = average_precision_score(
    actual_class,
    test_probability
)

cm = confusion_matrix(
    actual_class,
    test_class_prediction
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
# 17. POWER RANGE COMPARISON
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
        (actual_test_power >= lower) &
        (actual_test_power < upper)
    )

    if mask.sum() == 0:
        continue

    row = {
        "Power_Range": label,
        "Jobs": int(mask.sum())
    }

    for model_name, prediction in model_predictions.items():

        row[model_name + "_MAE_W"] = mean_absolute_error(
            actual_test_power[mask],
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
# 18. ALLOCATION GROUP COMPARISON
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

node_counts = test[
    "num_nodes_alloc"
].to_numpy()

allocation_results = []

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

    for model_name, prediction in model_predictions.items():

        row[model_name + "_MAE_W"] = mean_absolute_error(
            actual_test_power[mask],
            prediction[mask]
        )

    allocation_results.append(row)

allocation_results = pd.DataFrame(allocation_results)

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
# 19. SAVE TEST PREDICTIONS
# ==========================================================

output = test[
    [
        "job_id",
        "start_time",
        "num_nodes_alloc",
        "node_power_mean",
        "high_power_class"
    ]
].copy()

output = output.rename(
    columns={
        "node_power_mean": "actual_power_w",
        "high_power_class": "actual_high_power_class"
    }
)

output["high_power_probability"] = test_probability

output["predicted_high_power_class"] = (
    test_class_prediction
)

output["global_prediction_w"] = global_test_prediction

output["per_node_prediction_w"] = per_node_test_prediction

output["hybrid_prediction_w"] = hybrid_test_prediction

output["global_absolute_error_w"] = (
    actual_test_power - global_test_prediction
).__abs__()

output["per_node_absolute_error_w"] = (
    actual_test_power - per_node_test_prediction
).__abs__()

output["hybrid_absolute_error_w"] = (
    actual_test_power - hybrid_test_prediction
).__abs__()

output.to_csv(
    os.path.join(
        REPORT_DIR,
        "hybrid_power_predictions.csv"
    ),
    index=False
)

# ==========================================================
# 20. SAVE MODELS
# ==========================================================

joblib.dump(
    final_global_model,
    os.path.join(
        MODEL_DIR,
        "hybrid_v2_global_regressor.pkl"
    )
)

joblib.dump(
    final_per_node_model,
    os.path.join(
        MODEL_DIR,
        "hybrid_v2_per_node_regressor.pkl"
    )
)

joblib.dump(
    final_classifier,
    os.path.join(
        MODEL_DIR,
        "hybrid_v2_classifier.pkl"
    )
)

# ==========================================================
# 21. SAVE SUMMARY
# ==========================================================

summary = pd.DataFrame({
    "Metric": [
        "Training_Jobs",
        "Validation_Jobs",
        "Test_Jobs",
        "Validation_Cutoff",
        "Test_Cutoff",
        "High_Power_Threshold_W",
        "Selected_Classifier_Threshold",
        "Global_MAE_W",
        "Per_Node_MAE_W",
        "Hybrid_MAE_W",
        "Classifier_Precision",
        "Classifier_Recall",
        "Classifier_F1",
        "Classifier_Average_Precision"
    ],
    "Value": [
        len(train),
        len(validation),
        len(test),
        str(validation_cutoff),
        str(test_cutoff),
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
            overall_results["Model"] == "Hybrid XGBoost V2",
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
# 22. FINAL OUTPUT
# ==========================================================

print("\n" + "=" * 75)
print("HYBRID POWER PREDICTION V2 COMPLETED")
print("=" * 75)

print("\nSELECTED CLASSIFIER THRESHOLD:", BEST_THRESHOLD)

print("\nFINAL MODEL MAE:")

for _, row in overall_results.iterrows():

    print(
        f"{row['Model']}: {row['MAE_W']:.2f} W"
    )

print("\nREPORT DIRECTORY:")
print(REPORT_DIR)

print("\nGENERATED REPORTS:")

for filename in sorted(os.listdir(REPORT_DIR)):
    print("-", filename)

print("\nSAVED MODELS:")

print("hybrid_v2_global_regressor.pkl")
print("hybrid_v2_per_node_regressor.pkl")
print("hybrid_v2_classifier.pkl")
