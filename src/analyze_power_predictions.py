
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PRED_PATH = os.path.join(
    BASE_DIR, "reports", "power_model_predictions_v2.csv"
)

MODEL_PATH = os.path.join(
    BASE_DIR, "models", "best_power_model_v2.pkl"
)

DATA_PATH = os.path.join(
    BASE_DIR, "data", "pm100", "power_training_data_v2.csv"
)

REPORT_DIR = os.path.join(BASE_DIR, "reports")

print("Loading predictions, model and dataset...")

pred = pd.read_csv(PRED_PATH)
df = pd.read_csv(DATA_PATH)

model = joblib.load(MODEL_PATH)

actual = pred["actual_power"]
predicted = pred["XGBoost"]

# --------------------------------------------------
# 1. Overall prediction errors
# --------------------------------------------------

errors = predicted - actual
absolute_errors = errors.abs()

print("\nOVERALL ERROR ANALYSIS")

print("MAE:", mean_absolute_error(actual, predicted))
print("RMSE:", np.sqrt(mean_squared_error(actual, predicted)))
print("R2:", r2_score(actual, predicted))

print("Mean error (prediction - actual):", errors.mean())
print("Median absolute error:", absolute_errors.median())
print("90th percentile absolute error:", absolute_errors.quantile(0.90))
print("95th percentile absolute error:", absolute_errors.quantile(0.95))

# --------------------------------------------------
# 2. Prediction performance by actual power range
# --------------------------------------------------

# Use training-set thresholds to avoid using test
# target values to define the evaluation bands.

split = int(len(df) * 0.80)
train_targets = df["node_power_mean"].iloc[:split]

q1 = train_targets.quantile(0.50)
q2 = train_targets.quantile(0.90)

def power_band(value):
    if value <= q1:
        return "Low"
    elif value <= q2:
        return "Medium"
    return "High"

analysis = pd.DataFrame({
    "actual": actual,
    "predicted": predicted,
    "absolute_error": absolute_errors,
    "error": errors
})

analysis["power_band"] = analysis["actual"].apply(power_band)

band_results = []

for band, group in analysis.groupby("power_band", observed=True):

    band_results.append({
        "Power Band": band,
        "Samples": len(group),
        "MAE": mean_absolute_error(group["actual"], group["predicted"]),
        "RMSE": np.sqrt(mean_squared_error(
            group["actual"], group["predicted"]
        )),
        "Mean Error": group["error"].mean()
    })

band_df = pd.DataFrame(band_results)

print("\nPERFORMANCE BY POWER BAND")
print(band_df.to_string(index=False))

band_df.to_csv(
    os.path.join(REPORT_DIR, "power_error_by_band.csv"),
    index=False
)

# --------------------------------------------------
# 3. Largest prediction errors
# --------------------------------------------------

analysis["start_time"] = pred["start_time"]

largest_errors = analysis.nlargest(20, "absolute_error")

print("\nTOP 20 LARGEST PREDICTION ERRORS")
print(largest_errors.to_string(index=False))

largest_errors.to_csv(
    os.path.join(REPORT_DIR, "largest_power_prediction_errors.csv"),
    index=False
)

# --------------------------------------------------
# 4. Feature importance
# --------------------------------------------------

feature_names = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "start_hour",
    "start_dayofweek",
    "start_month"
]

importance = pd.DataFrame({
    "Feature": feature_names,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

print("\nXGBOOST FEATURE IMPORTANCE")
print(importance.to_string(index=False))

importance.to_csv(
    os.path.join(REPORT_DIR, "power_feature_importance.csv"),
    index=False
)

# --------------------------------------------------
# 5. Save detailed error analysis
# --------------------------------------------------

analysis.to_csv(
    os.path.join(REPORT_DIR, "power_prediction_error_analysis.csv"),
    index=False
)

print("\nAnalysis files saved successfully.")
print("Power prediction error analysis completed.")
