
from pathlib import Path
import pandas as pd
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE_DIR = Path(__file__).resolve().parents[1]
INPUT_FILE = BASE_DIR / "reports" / "power_model_predictions_v2.csv"
OUTPUT_DIR = BASE_DIR / "reports" / "cooling_demand"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 65)
print("THERMAL LOAD PROXY PREDICTION EVALUATION")
print("=" * 65)

# 1. Load predictions
df = pd.read_csv(INPUT_FILE)

target_col = "actual_power"

model_columns = [
    "Median_Baseline",
    "Random_Forest",
    "HistGradientBoosting",
    "XGBoost"
]

required = ["job_id", "start_time", target_col] + model_columns

missing = [col for col in required if col not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

# 2. Validate numeric values
for col in [target_col] + model_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df = df.dropna(subset=[target_col] + model_columns).copy()

if df.empty:
    raise ValueError("No valid prediction records found.")

# 3. Convert power in watts to thermal-load proxy in kW
df["actual_thermal_load_kw"] = df[target_col] / 1000.0

for model in model_columns:
    df[f"{model}_thermal_load_kw"] = df[model] / 1000.0

# 4. Calculate evaluation metrics
results = []

for model in model_columns:
    prediction_col = f"{model}_thermal_load_kw"

    actual = df["actual_thermal_load_kw"]
    predicted = df[prediction_col]

    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)

    results.append({
        "Model": model,
        "MAE_kW": mae,
        "RMSE_kW": rmse,
        "R2": r2,
        "Test_jobs": len(df)
    })

results_df = pd.DataFrame(results)
results_df = results_df.sort_values("RMSE_kW")

# 5. Save detailed predictions
output_columns = [
    "job_id",
    "start_time",
    "actual_thermal_load_kw"
] + [
    f"{model}_thermal_load_kw" for model in model_columns
]

prediction_output = df[output_columns].copy()

prediction_output.to_csv(
    OUTPUT_DIR / "thermal_load_predictions.csv",
    index=False
)

# 6. Save metrics
results_df.to_csv(
    OUTPUT_DIR / "thermal_load_model_comparison.csv",
    index=False
)

# 7. Calculate error columns for further analysis
for model in model_columns:
    prediction_col = f"{model}_thermal_load_kw"
    df[f"{model}_absolute_error_kw"] = (
        df["actual_thermal_load_kw"] - df[prediction_col]
    ).abs()

error_summary = df[
    [f"{model}_absolute_error_kw" for model in model_columns]
].describe().T

error_summary.to_csv(
    OUTPUT_DIR / "thermal_prediction_error_summary.csv"
)

# 8. Print results
print("\nNumber of evaluated jobs:", len(df))

print("\nTHERMAL LOAD MODEL COMPARISON")
print(results_df.to_string(index=False))

print("\nBEST MODEL BY RMSE:")
best_model = results_df.iloc[0]["Model"]
print(best_model)

print("\nFiles saved:")
print(OUTPUT_DIR / "thermal_load_predictions.csv")
print(OUTPUT_DIR / "thermal_load_model_comparison.csv")
print(OUTPUT_DIR / "thermal_prediction_error_summary.csv")

print("\n" + "=" * 65)
print("EVALUATION COMPLETED")
print("=" * 65)
