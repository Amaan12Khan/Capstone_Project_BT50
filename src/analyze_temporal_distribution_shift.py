
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

BASE = Path(__file__).resolve().parents[1]

DATA = BASE / "data" / "pm100" / "power_training_data_v2.csv"
PRED = BASE / "reports" / "allocation_aware" / "allocation_aware_predictions.csv"

OUT = BASE / "reports" / "distribution_shift"
OUT.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "start_hour",
    "start_dayofweek",
    "start_month"
]

TARGET = "node_power_mean"

print("=" * 70)
print("TEMPORAL DISTRIBUTION SHIFT ANALYSIS")
print("=" * 70)

# --------------------------------------------------
# 1. Load and reproduce chronological split
# --------------------------------------------------
df = pd.read_csv(DATA)
df["start_time"] = pd.to_datetime(df["start_time"], utc=True)

df = df.sort_values(
    "start_time", kind="mergesort"
).reset_index(drop=True)

unique_times = np.sort(df["start_time"].unique())
cutoff = pd.Timestamp(unique_times[int(len(unique_times) * 0.80)])

train = df[df["start_time"] < cutoff].copy()
test = df[df["start_time"] >= cutoff].copy()

print("\nTrain:", len(train))
print("Test:", len(test))
print("Cutoff:", cutoff)

# --------------------------------------------------
# 2. Feature distribution comparison
# --------------------------------------------------
rows = []

for feature in FEATURES + [TARGET]:
    tr = train[feature].dropna()
    te = test[feature].dropna()

    train_min = tr.min()
    train_max = tr.max()

    rows.append({
        "feature": feature,
        "train_median": tr.median(),
        "test_median": te.median(),
        "train_mean": tr.mean(),
        "test_mean": te.mean(),
        "train_std": tr.std(),
        "test_std": te.std(),
        "train_p95": tr.quantile(0.95),
        "test_p95": te.quantile(0.95),
        "test_below_train_min_pct": (te < train_min).mean() * 100,
        "test_above_train_max_pct": (te > train_max).mean() * 100
    })

feature_shift = pd.DataFrame(rows)
feature_shift.to_csv(
    OUT / "feature_distribution_shift.csv", index=False
)

# --------------------------------------------------
# 3. Compare resource allocation combinations
# --------------------------------------------------
combination_cols = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc"
]

train_combinations = train.groupby(
    combination_cols, dropna=False
).size().reset_index(name="train_count")

test_combinations = test.groupby(
    combination_cols, dropna=False
).size().reset_index(name="test_count")

combos = test_combinations.merge(
    train_combinations,
    on=combination_cols,
    how="left"
)

combos["train_count"] = combos["train_count"].fillna(0)
combos["unseen_in_train"] = combos["train_count"] == 0

total_test_jobs = len(test)
unseen_test_jobs = int(
    test.merge(
        train_combinations[combination_cols],
        on=combination_cols,
        how="left",
        indicator=True
    )["_merge"].eq("left_only").sum()
)

print("\nRESOURCE COMBINATION COVERAGE")
print("Unique test combinations:", len(combos))
print("Test jobs with unseen resource combinations:", unseen_test_jobs)
print("Percentage of test jobs unseen:",
      round(100 * unseen_test_jobs / total_test_jobs, 2))

combos.to_csv(
    OUT / "resource_combination_coverage.csv", index=False
)

# --------------------------------------------------
# 4. Test-period performance by month
# --------------------------------------------------
pred = pd.read_csv(PRED)
pred = pred[pred["model"] == "Global XGBoost"].copy()

pred["start_time"] = pd.to_datetime(
    pred["start_time"], utc=True
)

pred["month"] = pred["start_time"].dt.strftime("%Y-%m")

pred["error_w"] = (
    pred["predicted_power_w"] - pred["actual_power_w"]
)

pred["absolute_error_w"] = pred["error_w"].abs()

monthly = []

for month, part in pred.groupby("month"):
    actual = part["actual_power_w"]
    predicted = part["predicted_power_w"]

    monthly.append({
        "month": month,
        "jobs": len(part),
        "actual_median_w": actual.median(),
        "predicted_median_w": predicted.median(),
        "actual_mean_w": actual.mean(),
        "predicted_mean_w": predicted.mean(),
        "MAE_kW": mean_absolute_error(actual, predicted) / 1000,
        "RMSE_kW": np.sqrt(
            mean_squared_error(actual, predicted)
        ) / 1000,
        "R2": r2_score(actual, predicted)
        if len(part) > 1 else np.nan
    })

monthly_df = pd.DataFrame(monthly)

monthly_df.to_csv(
    OUT / "monthly_test_performance.csv", index=False
)

# --------------------------------------------------
# 5. Error by actual power range
# --------------------------------------------------
pred["power_range"] = pd.cut(
    pred["actual_power_w"],
    bins=[0, 1000, 5000, 10000, 25000, 50000,
          100000, np.inf],
    labels=[
        "0-1 kW",
        "1-5 kW",
        "5-10 kW",
        "10-25 kW",
        "25-50 kW",
        "50-100 kW",
        "Above 100 kW"
    ]
)

power_range = pred.groupby(
    "power_range",
    observed=True
).agg(
    jobs=("job_id", "count"),
    actual_median_w=("actual_power_w", "median"),
    predicted_median_w=("predicted_power_w", "median"),
    MAE_w=("absolute_error_w", "mean"),
    bias_w=("error_w", "mean")
).reset_index()

power_range["MAE_kW"] = power_range["MAE_w"] / 1000
power_range["bias_kW"] = power_range["bias_w"] / 1000

power_range.to_csv(
    OUT / "error_by_actual_power_range.csv", index=False
)

# --------------------------------------------------
# 6. Save concise summary
# --------------------------------------------------
print("\nFEATURE DISTRIBUTION SHIFT")
print(feature_shift.to_string(index=False))

print("\nMONTHLY TEST PERFORMANCE")
print(monthly_df.to_string(index=False))

print("\nERROR BY ACTUAL POWER RANGE")
print(power_range.to_string(index=False))

print("\nSaved reports to:", OUT)
print("=" * 70)
print("DISTRIBUTION SHIFT ANALYSIS COMPLETED")
print("=" * 70)
