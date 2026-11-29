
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
# 1. PATHS AND CONFIGURATION
# ==========================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "pm100", "power_training_data_v2.csv"
)

REPORT_DIR = os.path.join(
    BASE_DIR, "reports", "hybrid_power_prediction_v3"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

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
# 2. MODEL BUILDERS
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


def build_specialist_model():

    return XGBRegressor(
        n_estimators=600,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        reg_alpha=0.2,
        reg_lambda=2.0,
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
# 3. METRICS
# ==========================================================

def calculate_metrics(actual, predicted):

    return {
        "MAE_W": mean_absolute_error(actual, predicted),
        "RMSE_W": np.sqrt(
            mean_squared_error(actual, predicted)
        ),
        "R2": r2_score(actual, predicted)
    }


def train_models(training_data):

    X = training_data[FEATURES]
    y = training_data["node_power_mean"]

    # Global baseline
    global_model = build_global_model()

    global_model.fit(
        X,
        y,
        verbose=False
    )

    # High-power specialist
    high_data = training_data[
        training_data["high_power_class"] == 1
    ].copy()

    if len(high_data) < 100:
        raise ValueError(
            "Insufficient high-power jobs to train specialist."
        )

    specialist_model = build_specialist_model()

    # Log transformation helps model the skewed high-power target.
    specialist_target = np.log1p(
        high_data["node_power_mean"].to_numpy()
    )

    specialist_model.fit(
        high_data[FEATURES],
        specialist_target,
        verbose=False
    )

    return global_model, specialist_model


def predict_models(global_model, specialist_model, data):

    X = data[FEATURES]

    global_prediction = np.maximum(
        global_model.predict(X),
        0
    )

    specialist_log_prediction = specialist_model.predict(X)

    specialist_prediction = np.expm1(
        np.clip(specialist_log_prediction, 0, 20)
    )

    specialist_prediction = np.maximum(
        specialist_prediction,
        0
    )

    return global_prediction, specialist_prediction


# ==========================================================
# 4. LOAD DATA
# ==========================================================

print("=" * 75)
print("HYBRID POWER PREDICTION V3")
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

if df[FEATURES].isna().any().any():
    raise ValueError("Missing feature values found.")

if df["node_power_mean"].isna().any():
    raise ValueError("Missing target values found.")

print("\nDATASET SHAPE:", df.shape)

# ==========================================================
# 5. CHRONOLOGICAL TRAIN / TEST SPLIT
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
# 6. DEVELOPMENT TRAIN / VALIDATION SPLIT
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
# 7. DEFINE HIGH-POWER CLASS
# ==========================================================

# Define the threshold using development training only.
HIGH_POWER_THRESHOLD = development_train[
    "node_power_mean"
].quantile(HIGH_POWER_QUANTILE)

for dataset in [development_train, validation, train, test]:

    dataset["high_power_class"] = (
        dataset["node_power_mean"] >
        HIGH_POWER_THRESHOLD
    ).astype(int)

print("\nHIGH-POWER THRESHOLD:")
print(
    f"{HIGH_POWER_THRESHOLD:.2f} W "
    f"({HIGH_POWER_THRESHOLD / 1000:.2f} kW)"
)

print("\nDEVELOPMENT TRAIN CLASS COUNTS:")
print(
    development_train["high_power_class"]
    .value_counts().to_string()
)

print("\nVALIDATION CLASS COUNTS:")
print(
    validation["high_power_class"]
    .value_counts().to_string()
)

# ==========================================================
# 8. TRAIN VALIDATION REGRESSION MODELS
# ==========================================================

print("\nTraining validation Global XGBoost...")
print("Training validation high-power specialist...")

validation_global_model, validation_specialist_model = (
    train_models(development_train)
)

print("Validation regression models trained.")

validation_global, validation_specialist = predict_models(
    validation_global_model,
    validation_specialist_model,
    validation
)

# ==========================================================
# 9. TRAIN VALIDATION CLASSIFIER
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
# 10. VALIDATION BASELINE
# ==========================================================

validation_actual = validation[
    "node_power_mean"
].to_numpy()

baseline_validation_mae = mean_absolute_error(
    validation_actual,
    validation_global
)

print("\nGLOBAL VALIDATION BASELINE MAE:")
print(f"{baseline_validation_mae:.4f} W")

# ==========================================================
# 11. SELECT SPECIALIST ROUTING THRESHOLD
# ==========================================================

threshold_results = []

# First record the no-specialist baseline.
threshold_results.append({
    "Threshold": "NO_SPECIALIST",
    "Validation_MAE_W": baseline_validation_mae,
    "Validation_RMSE_W": np.sqrt(
        mean_squared_error(
            validation_actual,
            validation_global
        )
    ),
    "Jobs_Routed_To_Specialist": 0,
    "Classifier_Precision": np.nan,
    "Classifier_Recall": np.nan,
    "Classifier_F1": np.nan
})

for threshold in THRESHOLD_CANDIDATES:

    routed = (
        validation_probability >= threshold
    )

    hybrid_prediction = np.where(
        routed,
        validation_specialist,
        validation_global
    )

    predicted_class = routed.astype(int)

    threshold_results.append({
        "Threshold": threshold,
        "Validation_MAE_W": mean_absolute_error(
            validation_actual,
            hybrid_prediction
        ),
        "Validation_RMSE_W": np.sqrt(
            mean_squared_error(
                validation_actual,
                hybrid_prediction
            )
        ),
        "Jobs_Routed_To_Specialist": int(routed.sum()),
        "Classifier_Precision": precision_score(
            validation["high_power_class"],
            predicted_class,
            zero_division=0
        ),
        "Classifier_Recall": recall_score(
            validation["high_power_class"],
            predicted_class,
            zero_division=0
        ),
        "Classifier_F1": f1_score(
            validation["high_power_class"],
            predicted_class,
            zero_division=0
        )
    })

threshold_results = pd.DataFrame(threshold_results)

# Select the best validation MAE.
best_index = threshold_results[
    "Validation_MAE_W"
].idxmin()

best_row = threshold_results.loc[best_index]

# If specialist routing does not improve on baseline,
# disable specialist routing entirely.
if (
    best_row["Threshold"] == "NO_SPECIALIST"
    or best_row["Validation_MAE_W"] >= baseline_validation_mae
):
    USE_SPECIALIST = False
    BEST_THRESHOLD = None
    print("\nSPECIALIST DID NOT IMPROVE VALIDATION MAE.")
    print("V3 WILL USE GLOBAL XGBOOST ONLY.")
else:
    USE_SPECIALIST = True
    BEST_THRESHOLD = float(best_row["Threshold"])
    print("\nSPECIALIST IMPROVED VALIDATION MAE.")
    print("SELECTED ROUTING THRESHOLD:", BEST_THRESHOLD)

print("\nVALIDATION THRESHOLD COMPARISON:")

print(
    threshold_results.round(4).to_string(index=False)
)

threshold_results.to_csv(
    os.path.join(
        REPORT_DIR,
        "validation_threshold_results.csv"
    ),
    index=False
)

# ==========================================================
# 12. RETRAIN FINAL REGRESSION MODELS
# ==========================================================

print("\nTraining final Global XGBoost...")
print("Training final high-power specialist...")

final_global_model, final_specialist_model = train_models(
    train
)

print("Final regression models trained.")

# ==========================================================
# 13. RETRAIN FINAL CLASSIFIER
# ==========================================================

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

global_test, specialist_test = predict_models(
    final_global_model,
    final_specialist_model,
    test
)

test_probability = final_classifier.predict_proba(
    test[FEATURES]
)[:, 1]

if USE_SPECIALIST:

    test_routed = (
        test_probability >= BEST_THRESHOLD
    )

    hybrid_test = np.where(
        test_routed,
        specialist_test,
        global_test
    )

else:

    test_routed = np.zeros(
        len(test),
        dtype=bool
    )

    hybrid_test = global_test.copy()

actual_test = test[
    "node_power_mean"
].to_numpy()

# ==========================================================
# 15. OVERALL MODEL COMPARISON
# ==========================================================

model_predictions = {
    "Global XGBoost": global_test,
    "High-Power Specialist": specialist_test,
    "Hybrid Power V3": hybrid_test
}

overall_results = []

for model_name, prediction in model_predictions.items():

    overall_results.append({
        "Model": model_name,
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
# 16. CLASSIFIER PERFORMANCE
# ==========================================================

actual_class = test[
    "high_power_class"
].to_numpy()

predicted_class = (
    test_probability >= BEST_THRESHOLD
).astype(int) if USE_SPECIALIST else np.zeros(
    len(test),
    dtype=int
)

precision = precision_score(
    actual_class,
    predicted_class,
    zero_division=0
)

recall = recall_score(
    actual_class,
    predicted_class,
    zero_division=0
)

f1 = f1_score(
    actual_class,
    predicted_class,
    zero_division=0
)

average_precision = average_precision_score(
    actual_class,
    test_probability
)

cm = confusion_matrix(
    actual_class,
    predicted_class,
    labels=[0, 1]
)

classification_results = pd.DataFrame({
    "Metric": [
        "Specialist_Enabled",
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
        USE_SPECIALIST,
        BEST_THRESHOLD if USE_SPECIALIST else "Disabled",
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
    classification_results.to_string(index=False)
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
        (actual_test >= lower) &
        (actual_test < upper)
    )

    if mask.sum() == 0:
        continue

    row = {
        "Power_Range": label,
        "Jobs": int(mask.sum())
    }

    for model_name, prediction in model_predictions.items():

        row[model_name + "_MAE_W"] = mean_absolute_error(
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
            actual_test[mask],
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
# 19. ROUTING ANALYSIS
# ==========================================================

routing_results = pd.DataFrame({
    "job_id": test["job_id"].to_numpy(),
    "actual_power_w": actual_test,
    "high_power_probability": test_probability,
    "routed_to_specialist": test_routed,
    "global_prediction_w": global_test,
    "specialist_prediction_w": specialist_test,
    "hybrid_prediction_w": hybrid_test
})

routing_results["global_absolute_error_w"] = np.abs(
    actual_test - global_test
)

routing_results["specialist_absolute_error_w"] = np.abs(
    actual_test - specialist_test
)

routing_results["hybrid_absolute_error_w"] = np.abs(
    actual_test - hybrid_test
)

routing_results.to_csv(
    os.path.join(
        REPORT_DIR,
        "routing_analysis.csv"
    ),
    index=False
)

print("\nSPECIALIST ROUTING:")
print("Jobs routed to specialist:", int(test_routed.sum()))
print("Total test jobs:", len(test))
print(
    "Routing percentage:",
    round(test_routed.mean() * 100, 3),
    "%"
)

# ==========================================================
# 20. SAVE PREDICTIONS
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
output["routed_to_specialist"] = test_routed

output["global_prediction_w"] = global_test
output["specialist_prediction_w"] = specialist_test
output["hybrid_prediction_w"] = hybrid_test

output["global_absolute_error_w"] = np.abs(
    actual_test - global_test
)

output["specialist_absolute_error_w"] = np.abs(
    actual_test - specialist_test
)

output["hybrid_absolute_error_w"] = np.abs(
    actual_test - hybrid_test
)

output.to_csv(
    os.path.join(
        REPORT_DIR,
        "hybrid_power_predictions.csv"
    ),
    index=False
)

# ==========================================================
# 21. SAVE MODELS
# ==========================================================

joblib.dump(
    final_global_model,
    os.path.join(
        MODEL_DIR,
        "hybrid_v3_global_regressor.pkl"
    )
)

joblib.dump(
    final_specialist_model,
    os.path.join(
        MODEL_DIR,
        "hybrid_v3_high_power_specialist.pkl"
    )
)

joblib.dump(
    final_classifier,
    os.path.join(
        MODEL_DIR,
        "hybrid_v3_classifier.pkl"
    )
)

# ==========================================================
# 22. SAVE EXPERIMENT SUMMARY
# ==========================================================

global_mae = overall_results.loc[
    overall_results["Model"] == "Global XGBoost",
    "MAE_W"
].iloc[0]

hybrid_mae = overall_results.loc[
    overall_results["Model"] == "Hybrid Power V3",
    "MAE_W"
].iloc[0]

summary = pd.DataFrame({
    "Metric": [
        "Training_Jobs",
        "Validation_Jobs",
        "Test_Jobs",
        "Validation_Cutoff",
        "Test_Cutoff",
        "High_Power_Threshold_W",
        "Specialist_Enabled",
        "Selected_Routing_Threshold",
        "Jobs_Routed_To_Specialist",
        "Global_MAE_W",
        "Hybrid_MAE_W",
        "MAE_Change_Percent"
    ],
    "Value": [
        len(train),
        len(validation),
        len(test),
        str(validation_cutoff),
        str(test_cutoff),
        HIGH_POWER_THRESHOLD,
        USE_SPECIALIST,
        BEST_THRESHOLD if USE_SPECIALIST else "Disabled",
        int(test_routed.sum()),
        global_mae,
        hybrid_mae,
        ((hybrid_mae - global_mae) / global_mae) * 100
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
# 23. FINAL OUTPUT
# ==========================================================

print("\n" + "=" * 75)
print("HYBRID POWER PREDICTION V3 COMPLETED")
print("=" * 75)

print("\nSPECIALIST ENABLED:", USE_SPECIALIST)

print("\nFINAL MODEL MAE:")

for _, row in overall_results.iterrows():

    print(
        f"{row['Model']}: {row['MAE_W']:.2f} W"
    )

print("\nHYBRID MAE CHANGE VS GLOBAL:")

print(
    f"{((hybrid_mae - global_mae) / global_mae) * 100:.2f}%"
)

print("\nREPORT DIRECTORY:")
print(REPORT_DIR)

print("\nGENERATED REPORTS:")

for filename in sorted(os.listdir(REPORT_DIR)):
    print("-", filename)

print("\nSAVED MODELS:")
print("hybrid_v3_global_regressor.pkl")
print("hybrid_v3_high_power_specialist.pkl")
print("hybrid_v3_classifier.pkl")
