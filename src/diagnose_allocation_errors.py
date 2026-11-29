
from pathlib import Path
import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parents[1]
DATA = BASE / "data" / "pm100" / "power_training_data_v2.csv"
PRED = BASE / "reports" / "allocation_aware" / "allocation_aware_predictions.csv"
OUT = BASE / "reports" / "allocation_diagnostics"
OUT.mkdir(parents=True, exist_ok=True)

print("=" * 70)
print("ALLOCATION ERROR AND DISTRIBUTION DIAGNOSTICS")
print("=" * 70)

df = pd.read_csv(DATA)
df["start_time"] = pd.to_datetime(df["start_time"], utc=True)
df = df.sort_values("start_time", kind="mergesort").reset_index(drop=True)

# Recreate the unique-timestamp chronological split
unique_times = np.sort(df["start_time"].unique())
cutoff = pd.Timestamp(unique_times[int(len(unique_times) * 0.80)])

train = df[df["start_time"] < cutoff].copy()
test = df[df["start_time"] >= cutoff].copy()

bins = [0, 1, 8, 16, 32, 64, 128, 256, np.inf]
labels = [
    "1 node", "2-8 nodes", "9-16 nodes", "17-32 nodes",
    "33-64 nodes", "65-128 nodes", "129-256 nodes",
    "Above 256 nodes"
]

for part in [train, test]:
    part["allocation_group"] = pd.cut(
        part["num_nodes_alloc"],
        bins=bins,
        labels=labels
    )

# 1. Distribution comparison
features = [
    "num_nodes_alloc",
    "num_cores_alloc",
    "num_gpus_alloc",
    "mem_alloc",
    "run_time",
    "node_power_mean"
]

distribution_rows = []

for group in labels:
    tr = train[train["allocation_group"] == group]
    te = test[test["allocation_group"] == group]

    row = {
        "allocation_group": group,
        "train_jobs": len(tr),
        "test_jobs": len(te)
    }

    for feature in features:
        row[f"train_{feature}_median"] = (
            tr[feature].median() if len(tr) else np.nan
        )
        row[f"test_{feature}_median"] = (
            te[feature].median() if len(te) else np.nan
        )

    distribution_rows.append(row)

distribution = pd.DataFrame(distribution_rows)
distribution.to_csv(
    OUT / "train_test_distribution_by_group.csv", index=False
)

# 2. Global model prediction errors
pred = pd.read_csv(PRED)

global_pred = pred[
    pred["model"] == "Global XGBoost"
].copy()

global_pred["absolute_error_w"] = (
    global_pred["actual_power_w"] -
    global_pred["predicted_power_w"]
).abs()

global_pred["signed_error_w"] = (
    global_pred["predicted_power_w"] -
    global_pred["actual_power_w"]
)

global_pred["absolute_percentage_error"] = (
    global_pred["absolute_error_w"] /
    global_pred["actual_power_w"].clip(lower=1)
) * 100

error_summary = global_pred.groupby(
    "allocation_group",
    observed=True
).agg(
    jobs=("job_id", "count"),
    actual_median_w=("actual_power_w", "median"),
    predicted_median_w=("predicted_power_w", "median"),
    actual_mean_w=("actual_power_w", "mean"),
    predicted_mean_w=("predicted_power_w", "mean"),
    mae_w=("absolute_error_w", "mean"),
    median_absolute_error_w=("absolute_error_w", "median"),
    rmse_w=("signed_error_w", lambda x: np.sqrt(np.mean(x ** 2))),
    mean_signed_error_w=("signed_error_w", "mean"),
    median_percentage_error=("absolute_percentage_error", "median")
).reset_index()

error_summary.to_csv(
    OUT / "global_xgboost_error_by_group.csv", index=False
)

# 3. Inspect the largest prediction errors
largest_errors = global_pred.sort_values(
    "absolute_error_w", ascending=False
).head(100)

largest_errors.to_csv(
    OUT / "top_100_prediction_errors.csv", index=False
)

# 4. Check target distribution in train and test
target_rows = []

for name, part in [("Train", train), ("Test", test)]:
    target_rows.append({
        "dataset": name,
        "count": len(part),
        "mean_power_w": part["node_power_mean"].mean(),
        "median_power_w": part["node_power_mean"].median(),
        "p90_power_w": part["node_power_mean"].quantile(0.90),
        "p95_power_w": part["node_power_mean"].quantile(0.95),
        "p99_power_w": part["node_power_mean"].quantile(0.99),
        "max_power_w": part["node_power_mean"].max()
    })

pd.DataFrame(target_rows).to_csv(
    OUT / "overall_train_test_target_distribution.csv",
    index=False
)

print("\nTRAIN/TEST DISTRIBUTION BY ALLOCATION")
print(distribution.to_string(index=False))

print("\nGLOBAL XGBOOST ERROR BY GROUP")
print(error_summary.to_string(index=False))

print("\nOVERALL TARGET DISTRIBUTION")
print(pd.DataFrame(target_rows).to_string(index=False))

print("\nSaved reports to:", OUT)
print("=" * 70)
print("DIAGNOSTICS COMPLETED")
print("=" * 70)
